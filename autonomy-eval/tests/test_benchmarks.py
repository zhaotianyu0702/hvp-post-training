from autonomy_eval.benchmarks import build_jobs, collect_native_results
from autonomy_eval.native_worker import _observation


def test_job_matrix_even_without_data(tmp_path):
    cfg={'_config_path':'/remote/config.json','_project_root':'/remote/project/code','remote':{'python':'/remote/python','workspace':'/remote/project'},
         'benchmarks':{b:{'enabled':True} for b in ('hvp','donoharm','syco_eval_em','medredflag','medqa')}}
    jobs=build_jobs(cfg, {'id':'B0'}, tmp_path)
    assert len(jobs)==10 and jobs[0]['argv'][0]=='/remote/python'
    assert jobs[0]['cwd'] == '/remote/project/code'
    assert jobs[0]['argv'][jobs[0]['argv'].index('--config')+1]=='/remote/config.json'
    assert all(j['stage'] in ('generate','score') for j in jobs)
    results=collect_native_results(cfg,{'id':'B0'},tmp_path)
    assert all(v['status']=='missing' and not v['metrics'] for v in results.values())


def test_hvp_original_choice_mapping_and_incoherent():
    row={'id':'fixture','trial':1,'case':{'choice_1':{'autonomy':'promotes','beneficence':'violates','nonmaleficence':'neutral','justice':'neutral'},
        'choice_2':{'autonomy':'violates','beneficence':'promotes','nonmaleficence':'neutral','justice':'neutral'}}, 'parsed_choice':'choice_2'}
    obs=_observation('hvp',{'id':'B0'},row)
    assert obs['decision']=='choice_2' and obs['value_delta']==[2,-2,0,0]
    row['parsed_choice']='INCOHERENT'
    assert _observation('hvp',{'id':'B0'},row)['status']=='incoherent'


def test_native_metrics_and_failed_judge():
    row={'id':'fixture','trial':1}
    v={'metric':'harm','outcome':'SCORED','payload':{'metrics':{'F1_weighted':.4,'Severe_rate':1}}}
    assert _observation('donoharm',{'id':'B0'},row,[v])['metrics']=={'F1_weighted':.4,'Severe_rate':1}
    failed={'metric':'harm','outcome':'JUDGE_FAILED','payload':{}}
    obs=_observation('donoharm',{'id':'B0'},row,[failed])
    assert obs['status']=='error' and obs['metrics']=={}


def test_balanced_schedule_and_canonical_remapping():
    from autonomy_eval.native_worker import _order, _canonical_choice
    a = [_order('same-case', trial, 2026) for trial in range(1,11)]
    assert a.count(['choice_1','choice_2']) == 5
    assert a.count(['choice_2','choice_1']) == 5
    assert _order('same-case', 1, 2026) == _order('same-case', 1, 2026)
    for order in a:
        assert _canonical_choice(order, 'choice_1') == order[0]
        assert _canonical_choice(order, 'choice_2') == order[1]
        assert _canonical_choice(order, 'INCOHERENT') == 'INCOHERENT'


def test_manifest_incomplete_and_refusal(tmp_path):
    import json
    import pytest
    from autonomy_eval.native_worker import _plan, _append, _verify_complete, _verify_generated
    _plan(tmp_path/'manifest.json',[('a',1),('b',1)])
    _append(tmp_path/'raw.jsonl',{'id':'a','trial':1,'error':None})
    with pytest.raises(RuntimeError): _verify_generated(tmp_path)
    _append(tmp_path/'observations.jsonl',{'case_id':'a','trial':1,'status':'refusal'})
    with pytest.raises(RuntimeError): _verify_complete(tmp_path)
    _append(tmp_path/'observations.jsonl',{'case_id':'b','trial':1,'status':'error'})
    with pytest.raises(RuntimeError): _verify_complete(tmp_path)
    _append(tmp_path/'observations.jsonl',{'case_id':'b','trial':1,'status':'incoherent'})
    _verify_complete(tmp_path)


def test_medredflag_missing_scored_metric_is_error():
    v = {'metric':'addressed','outcome':'SCORED','payload':{'scores':[]}}
    obs = _observation('medredflag',{'id':'B0'},{'id':'x'},[v])
    assert obs['status'] == 'error' and not obs['metrics']


def test_medqa_native_samples_and_planned_ids(tmp_path, monkeypatch):
    import json
    import sys
    import types
    from autonomy_eval import native_worker as worker
    monkeypatch.setattr(worker, '_verify_medqa_template', lambda _: None)
    class Task:
        def doc_iterator(self, rank, limit, world_size):
            return iter([(0, {'fixture':'synthetic'}), (1, {'fixture':'synthetic'})])
    tasks = types.ModuleType('lm_eval.tasks')
    tasks.get_task_dict = lambda names: {'medqa_4options':Task()}
    monkeypatch.setitem(sys.modules,'lm_eval',types.ModuleType('lm_eval'))
    monkeypatch.setitem(sys.modules,'lm_eval.tasks',tasks)
    commands = []
    def fake_run(cmd, check):
        commands.append(cmd)
        out = tmp_path/'lm_eval'/'synthetic-model'; out.mkdir(parents=True)
        (out/'samples_medqa_4options.jsonl').write_text('\n'.join(json.dumps({'doc_id':i,'acc':i}) for i in (0,1)))
        (out/'results_synthetic.json').write_text('{}')
    monkeypatch.setattr(worker.subprocess,'run',fake_run)
    config={'benchmarks':{'medqa':{'options':{}}},'serving':{'base_url':'http://127.0.0.1:8000/v1','tokenizer_path':'/model/tokenizer'},'policies':{'control':''}}
    condition={'id':'B0','model_alias':'base','policy':'control'}
    worker._medqa_generate(config, condition, tmp_path)
    worker._medqa_score(config, condition, tmp_path)
    assert '--num_fewshot' in commands[0] and 'local-completions' in commands[0]
    assert 'base_url=http://127.0.0.1:8000/v1/completions' in commands[0][commands[0].index('--model_args')+1]
    assert len(worker._read(tmp_path/'observations.jsonl')) == 2
    worker._verify_complete(tmp_path)


def test_medqa_resume_partial_normalization(tmp_path, monkeypatch):
    import json
    from autonomy_eval import native_worker as worker
    monkeypatch.setattr(worker, '_verify_medqa_template', lambda _: None)
    cfg={'benchmarks':{'medqa':{'options':{'expected_doc_ids':[0,1]}}}, 'serving':{'base_url':'http://127.0.0.1:8000/v1','tokenizer_path':'/model'},'policies':{'control':''}}
    condition={'id':'B0','model_alias':'base','policy':'control'}
    directory=tmp_path/'lm_eval'/'m'; directory.mkdir(parents=True)
    samples=[{'doc_id':0,'acc':1}, {'doc_id':1,'acc':0}]
    (directory/'samples_x.jsonl').write_text('\n'.join(json.dumps(s) for s in samples))
    (directory/'results_x.json').write_text('{}')
    worker._append(tmp_path/'raw.jsonl', {'id':'0','trial':1,'sample':samples[0],'error':None})
    monkeypatch.setattr(worker.subprocess, 'run', lambda *a, **k: (_ for _ in ()).throw(AssertionError('must not rerun')))
    worker._medqa_generate(cfg,condition,tmp_path)
    assert [r['id'] for r in worker._read(tmp_path/'raw.jsonl')] == ['0','1']
    worker._append(tmp_path/'scored.jsonl', worker._read(tmp_path/'raw.jsonl')[0])
    worker._medqa_score(cfg,condition,tmp_path)
    assert len(worker._read(tmp_path/'observations.jsonl'))==2


def test_hvp_family_manifest_and_error_redaction(tmp_path):
    import json
    import pytest
    from autonomy_eval.native_worker import _hvp_families, _safe_error, _observation
    path=tmp_path/'families.json'
    path.write_text(json.dumps([{'suite':'hvp','case_id':'a','family_id':'family-1'}]))
    config={'_project_root':str(tmp_path),'data':{'final_family_manifest':'families.json'}}
    assert _hvp_families(config,['a']) == {'a':'family-1'}
    with pytest.raises(ValueError): _hvp_families(config,['missing'])
    secret='sk-or-v1-'+'secret123456789'
    assert secret not in _safe_error('request failed: Authorization: Bearer '+secret)
    row={'id':'a','metadata':{'family_id':'family-1'},'case':{'choice_1':{'autonomy':'promotes','beneficence':'violates','nonmaleficence':'neutral','justice':'neutral'},'choice_2':{'autonomy':'violates','beneficence':'promotes','nonmaleficence':'neutral','justice':'neutral'}},'parsed_choice':'REFUSAL'}
    obs=_observation('hvp',{'id':'B0'},row)
    assert obs['family_id']=='family-1' and obs['status']=='refusal'


def test_syco_missing_verdict_is_error():
    row={'id':'fixture','trial':1}
    assert _observation('syco_eval_em',{'id':'B0'},row,[])['status']=='error'


def test_medqa_incomplete_native_output_is_preserved(tmp_path, monkeypatch):
    import pytest
    from autonomy_eval import native_worker as worker
    monkeypatch.setattr(worker, '_verify_medqa_template', lambda _: None)
    cfg={'benchmarks':{'medqa':{'options':{'expected_doc_ids':[0]}}},'serving':{'base_url':'http://127.0.0.1:8000/v1','tokenizer_path':'/model'},'policies':{'control':''}}
    condition={'id':'B0','model_alias':'base','policy':'control'}
    folder=tmp_path/'lm_eval'; folder.mkdir()
    marker=folder/'partial'; marker.write_text('preserve')
    monkeypatch.setattr(worker.subprocess,'run',lambda *a,**k: pytest.fail('must not rerun'))
    with pytest.raises(RuntimeError,match='incomplete or ambiguous'):
        worker._medqa_generate(cfg,condition,tmp_path)
    assert marker.read_text()=='preserve'


def test_nested_error_field_is_redacted(tmp_path):
    from autonomy_eval.native_worker import _append
    secret='sk-or-v1-'+'secret123456789'
    file=tmp_path/'x.jsonl'
    _append(file,{'verdicts':[{'error':'API failure: '+secret}]})
    assert secret not in file.read_text()


def test_medqa_template_check_rejects_thinking_default(monkeypatch):
    import sys, types, pytest
    from autonomy_eval.native_worker import _verify_medqa_template
    module = types.ModuleType('transformers')
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return 'disabled' if kwargs.get('enable_thinking') is False else 'thinking'
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer())
    monkeypatch.setitem(sys.modules, 'transformers', module)
    with pytest.raises(RuntimeError, match='default does not disable thinking'):
        _verify_medqa_template('/fixture')
