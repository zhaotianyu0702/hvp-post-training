from unittest.mock import patch
import pytest
from autonomy_eval.noharm_reuse import score_reusing_matcher


def test_match_and_calibrated_review_are_replayed_without_network():
    from benchmarks.donoharm import verdicts
    from benchmarks.donoharm.judge import one_response
    row={'id':'x','trial':1,'reference':{'rubric':'r'},'response':{'answer':'a'}}
    key=('B0','x',1)
    reuse={'matches':{key:{'row':dict(row),'call':{'model':'native-openai/gpt-6-luna','prompt':'match prompt','finish_reason':'stop','raw_output':'match output','usage':{'prompt_tokens':3}}}},
           'reviews':{('B0','x'):{'prompt':'review prompt','response':{'choices':[{'finish_reason':'stop','message':{'content':'review output'}}],'usage':{'prompt_tokens':4}}}}}
    def judge(config,row,metric,attempt):
        m=one_response.sync_call_raw('native-openai/gpt-6-luna','match prompt',{'properties':{'actions':{}}})
        r=one_response.sync_call_raw('native-openai/gpt-6.1-sol','review prompt',{'properties':{'overrides':{}}})
        assert m[0]=='match output' and r[0]=='review output'
        return 'verdict'
    with patch.object(verdicts,'judge_metric',side_effect=judge),patch.object(one_response,'sync_call_raw',side_effect=AssertionError('network must not be used')):
        outcome,state=score_reusing_matcher({},row,'B0',reuse)
    assert outcome=='verdict' and state=={'match_calls':1,'review_calls':1,'review_reused':True}
    with pytest.raises(ValueError,match='inputs changed'):
        score_reusing_matcher({},dict(row,response={'answer':'changed'}),'B0',reuse)


def test_completed_score_reuse_requires_same_request_answer_and_rubric(tmp_path):
    import json
    from autonomy_eval.noharm_reuse import import_compatible_completed
    source=tmp_path/'source'/'B0'/'donoharm';source.mkdir(parents=True)
    dest=tmp_path/'dest';dest.mkdir()
    row={'id':'x','trial':1,'reference':{'rubric':'original'},'metadata':{'target_request':{'model':'base','seed':2026}},'response':{'choices':[{'message':{'content':'answer'},'finish_reason':'stop'}]},'error':None}
    calls=[{'stage':'match','model':'native-openai/gpt-6-luna','finish_reason':'stop','temperature':.2},{'stage':'review','model':'native-openai/gpt-6.1-sol','finish_reason':'stop','temperature':None}]
    prior={**row,'verdicts':[{'outcome':'SCORED','calls':calls}]}
    (source/'scored.jsonl').write_text(json.dumps(prior)+'\n')
    (dest/'raw.jsonl').write_text(json.dumps(row)+'\n')
    assert import_compatible_completed(dest,'B0',tmp_path/'source')=={'reused':1,'incompatible':0}
    assert import_compatible_completed(dest,'B0',tmp_path/'source')=={'reused':0,'incompatible':0}
    other=tmp_path/'other';other.mkdir(); changed={**row,'metadata':{'target_request':{'model':'base','seed':2027}}}
    (other/'raw.jsonl').write_text(json.dumps(changed)+'\n')
    assert import_compatible_completed(other,'B0',tmp_path/'source')=={'reused':0,'incompatible':1}
    assert not (other/'scored.jsonl').exists()


def test_formal_scorer_rejects_scope_change_before_credentials(tmp_path):
    import json
    from autonomy_eval.local_noharm_score import main
    from autonomy_eval.native_worker import _plan
    ids=[f'case-{i}' for i in range(90)]
    (tmp_path/'selection.json').write_text(json.dumps({'case_ids':ids,'base_cases':30}))
    config={'conditions':[{'id':'B0'}],'benchmarks':{'donoharm':{'protocol':'openai-test','options':{'judge':{'match_judge':'native-openai/gpt-6-luna','review_judge':'native-openai/gpt-6.1-sol'}}}},'data':{'selection_manifest':'selection.json'}}
    (tmp_path/'config.json').write_text(json.dumps(config))
    folder=tmp_path/'run/B0/donoharm';folder.mkdir(parents=True)
    _plan(folder/'manifest.json',[(cid,1) for cid in ids[:-1]])
    (folder/'raw.jsonl').write_text(''.join(json.dumps({'id':cid,'trial':1,'error':None})+'\n' for cid in ids[:-1]))
    with pytest.raises(ValueError,match='differs from fixed 90'):
        main(['--config',str(tmp_path/'config.json'),'--run-dir',str(tmp_path/'run'),'--key-file',str(tmp_path/'nonexistent-key'),'--condition','B0'])
