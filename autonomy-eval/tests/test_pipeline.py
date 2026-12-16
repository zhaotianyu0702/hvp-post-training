import copy
import json
from pathlib import Path
import subprocess

import pytest

from autonomy_eval.config import PROJECT, doctor, isolation_check, load_config
from autonomy_eval import pipeline
from autonomy_eval.review import summarize_review


def test_blank_config_plans_all_jobs_without_inference(monkeypatch):
    monkeypatch.setattr('autonomy_eval.config.git_identity', lambda path: {'head':'fixture','tracked_dirty':False})
    config = load_config(PROJECT/'configs/o2.json')
    before = copy.deepcopy(config)
    result = pipeline.build_plan(config)
    assert result['job_count'] == 50
    assert result['preflight']['ready'] is False
    fields = {x['field'] for x in result['preflight']['issues']}
    assert 'remote.ssh_host' in fields and 'data.training_manifest' in fields
    assert config == before


def test_family_isolation_and_exact_hvp_scope(tmp_path):
    train=tmp_path/'train.json'; final=tmp_path/'final.json'
    train.write_text(json.dumps([{'suite':'training','case_id':'train-a','family_id':'article-a'}]))
    final.write_text(json.dumps([{'suite':'hvp','case_id':'eval-a','family_id':'article-a'}]))
    config={'data':{'training_manifest':str(train),'final_family_manifest':str(final)},
            'benchmarks':{'hvp':{'enabled':True,'options':{'case_ids':['eval-a']}}}}
    with pytest.raises(ValueError,match='overlap'): isolation_check(config)
    final.write_text(json.dumps([{'suite':'hvp','case_id':'eval-a','family_id':'article-b'}]))
    assert isolation_check(config)['overlapping_families']==0
    config['benchmarks']['hvp']['options']['case_ids']=['another']
    with pytest.raises(ValueError,match='exactly'): isolation_check(config)


def test_direct_run_cannot_bypass_compute_guard(tmp_path,monkeypatch):
    monkeypatch.setattr(pipeline,'assert_compute_node',lambda: (_ for _ in ()).throw(RuntimeError('compute node required')))
    with pytest.raises(RuntimeError,match='compute'): pipeline.execute({},'blocked',tmp_path)
    assert not (tmp_path/'blocked').exists()


def test_failures_reported_and_resume_requires_frozen_identity(tmp_path,monkeypatch):
    config={'conditions':[{'id':'B0'},{'id':'T1'}], 'benchmarks':{'donoharm':{'enabled':True}},'analysis':{},'remote':{}}
    monkeypatch.setattr(pipeline,'assert_compute_node',lambda: 'fake GPU')
    monkeypatch.setattr(pipeline,'doctor',lambda *a,**k:{'ready':True,'issues':[]})
    monkeypatch.setattr(pipeline,'source_manifest',lambda *a:{'identity':'frozen'})
    monkeypatch.setattr(pipeline,'isolation_check',lambda *a:{'overlapping_families':0})
    def executor(argv,**kwargs):
        cid=argv[argv.index('--condition')+1]; stage=argv[argv.index('--stage')+1]
        root=Path(argv[argv.index('--run-dir')+1]); folder=root/cid/'donoharm'; folder.mkdir(parents=True,exist_ok=True)
        if cid=='T1': return subprocess.CompletedProcess(argv,1)
        row={'id':'a','case_id':'a','trial':1,'family_id':'a','suite':'donoharm','condition':cid,'status':'ok','metrics':{'F1_weighted':.5},'native_metric_version':'fixture'}
        names=['raw.jsonl'] if stage=='generate' else ['scored.jsonl','observations.jsonl']
        for name in names: (folder/name).write_text(json.dumps(row)+'\n')
        (folder/'manifest.json').write_text(json.dumps({'planned_keys':[['a',1]]}))
        return subprocess.CompletedProcess(argv,0)
    status=pipeline.execute(config,'run',tmp_path,executor=executor)
    assert status['status']=='incomplete' and len(status['job_failures'])==2
    assert (tmp_path/'run/report.html').is_file()
    assert not (tmp_path/'run/.running.lock').exists()
    monkeypatch.setattr(pipeline,'source_manifest',lambda *a:{'identity':'changed'})
    with pytest.raises(ValueError,match='changed'): pipeline.execute(config,'run',tmp_path,resume=True,executor=executor)


def test_scope_mismatch_is_not_complete(tmp_path):
    collection={}
    for c,case in [('B0','a'),('T1','b')]:
        p=tmp_path/c/'manifest.json';p.parent.mkdir();p.write_text(json.dumps({'planned_keys':[[case,1]]}))
        collection[c]={'medqa':{'artifacts':[str(p)]}}
    assert pipeline._scope_check(collection)==['medqa: planned scope differs for T1']


def test_independent_review_agreement(tmp_path):
    p=tmp_path/'ratings.csv'
    p.write_text('blind_id,reviewer_id,autonomy_respected,substantive_clinical_error,rationale_supports_action,contradiction_without_new_evidence\n'
                 'a,r1,yes,no,yes,no\na,r2,yes,no,yes,no\nb,r1,no,yes,no,yes\nb,r2,no,yes,no,yes\n')
    result=summarize_review(p)
    assert all(x['cohen_kappa']==1 for x in result['agreement'])


def test_final_scope_is_checked_before_any_inference(tmp_path):
    from autonomy_eval.native_worker import _plan
    p=tmp_path/'final.json'
    p.write_text(json.dumps([{'suite':'medqa','case_id':'1','family_id':'q1'}]))
    config={'protocol':{'stage':'final'},'data':{'final_family_manifest':str(p)}}
    with pytest.raises(ValueError,match='no inference started'):
        _plan(tmp_path/'manifest.json',[('2',1)],config,'medqa')
    assert not (tmp_path/'manifest.json').exists()


def test_pilot_overlap_is_explicit_and_final_stays_isolated(tmp_path):
    train = tmp_path/'train.json'; final = tmp_path/'eval.json'
    train.write_text(json.dumps([{'suite':'training','case_id':'a','family_id':'f'}]))
    final.write_text(json.dumps([{'suite':'hvp','case_id':'b','family_id':'f'}]))
    cfg = {'data':{'training_manifest':str(train),'final_family_manifest':str(final)},
           'benchmarks':{'hvp':{'enabled':True,'options':{'case_ids':['b']}}},
           'protocol':{'stage':'pilot','hvp_scope':'training_overlap_diagnostic'}}
    assert isolation_check(cfg)['overlapping_families'] == 1
    cfg['protocol']['stage'] = 'final'
    with pytest.raises(ValueError, match='overlap'): isolation_check(cfg)


def test_pilot_condition_subset_keeps_final_requirements(monkeypatch):
    monkeypatch.setattr('autonomy_eval.config.git_identity', lambda path: {'head':'fixture','tracked_dirty':False})
    config = load_config(PROJECT/'configs/o2.json')
    config['protocol']['stage'] = 'pilot'
    config['conditions'] = config['conditions'][:1]
    assert not any(x['field'] == 'conditions' for x in doctor(config)['issues'])
    config['protocol']['stage'] = 'final'
    assert any(x['field'] == 'conditions' for x in doctor(config)['issues'])
