import json
from pathlib import Path

import pytest
from scripts import subscription_pipeline as sub


def test_invalid_workload_stops_before_auth(tmp_path):
    with pytest.raises(sub.batch.BatchError, match='count >= workers'):
        sub.run(run_dir=tmp_path/'run', articles_dir=tmp_path, workers=64, count=1)


@pytest.mark.parametrize("model", [sub.MODEL, "codex/gpt-6.1-terra"])
def test_resume_retries_only_incomplete_articles_and_preserves_attempt(tmp_path, monkeypatch, model):
    run = tmp_path/'run'; article = tmp_path/'articles'/'cardiology'
    article.mkdir(parents=True)
    out = run/'extracted-seeds'/'cardiology'; manifests=out/'_manifests'
    manifests.mkdir(parents=True)
    for pmc, errors in [('PMC1', []), ('PMC2', ['failed'])]:
        (article/f'{pmc}.md').write_text('full article')
        (manifests/f'{pmc}.json').write_text(json.dumps({'chunks_planned':1,
            'chunks_processed':0 if errors else 1, 'errors':errors, 'cases_written':1}))
        (out/f'{pmc}.json').write_text(json.dumps([{'case':pmc,'scenario_type':'within','value_1':'Autonomy'}]))
    initial={'model':model,'status':'partial','article_files':2,'duration_seconds':10,'failed_chunks':1}
    (run/'prepare-manifest.json').write_text(json.dumps(initial))
    calls=[]
    def fake(command, **kwargs):
        calls.append(command)
        (manifests/'PMC2.json').write_text(json.dumps({'chunks_planned':1,
            'chunks_processed':1,'errors':[],'cases_written':1}))
        kwargs['log_path'].write_text('')
        return 0, '', 5.0
    monkeypatch.setattr(sub.batch, '_run_command', fake)
    result=sub.resume_prepare(run, tmp_path/'articles', 4, {}, model=model)
    assert str(article/'PMC2.md') in calls[0] and str(article/'PMC1.md') not in calls[0]
    assert '--force' in calls[0]
    assert calls[0][calls[0].index('--model')+1]==model
    assert result['status']=='complete' and result['fully_processed_articles']==2
    assert result['failed_chunks']==0 and result['duration_seconds']==15
    assert json.loads((run/'prepare-before-retry-01.json').read_text())==initial


def test_resume_refuses_other_model(tmp_path):
    (tmp_path/'prepare-manifest.json').write_text(json.dumps({'model':'openai/gpt-5.2'}))
    with pytest.raises(sub.batch.BatchError, match='another model'):
        sub.resume_prepare(tmp_path,tmp_path,1,{})


def test_recovery_preserves_initial_result_and_retries_only_failed_shards(tmp_path, monkeypatch):
    summary={'label':'workers-64-subscription','valid_cases':1,'shard_results':[
        {'shard':0,'attempts':1,'valid_cases':1},{'shard':1,'attempts':1,'valid_cases':0}]}
    source=tmp_path/'benchmarks'/'workers-64-subscription'/'shard-001'/'seeds'
    source.mkdir(parents=True)
    (source/'seed-00000.json').write_text(json.dumps([{'case':'failed source'}]))
    calls=[]
    def fake(**kwargs):
        calls.append(kwargs)
        stage=kwargs['run_dir']/'benchmarks'/kwargs['label']
        stage.mkdir(parents=True)
        return {'label':kwargs['label'],'valid_cases':1}
    monkeypatch.setattr(sub.batch,'benchmark',fake)
    result=sub.recover_failed(tmp_path,summary,workers=8)
    assert calls[0]['count']==1 and calls[0]['workers']==1
    assert json.loads(next((tmp_path/'recovery-work'/'seeds').glob('*.json')).read_text())[0]['case']=='failed source'
    assert result['failed_original_shards']==[1]
    assert (tmp_path/'benchmarks'/'workers-1-recovery'/'summary.json').exists()
    assert summary['valid_cases']==1
