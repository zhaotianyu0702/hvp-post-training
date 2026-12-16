import json
from pathlib import Path
from unittest.mock import patch
import pytest
from autonomy_eval.native_worker import _plan, _score


@pytest.mark.parametrize('reason,expected', [('stop','ok'),('length','error')])
def test_medredflag_judge_retains_stop_or_marks_incomplete_unknown(tmp_path,reason,expected):
    root=Path(__file__).resolve().parents[2]
    bundle=root/'output/posttraining_pilot_2026-11-12/eval-b0b1-deployment'
    fixture=json.loads((bundle/'fixture.json').read_text()); case=next(x for x in fixture['cases'] if x['id']=='medredflag-0052')
    config=json.loads((bundle/'local-score-config.json').read_text());config['_project_root']=str(root/'autonomy-eval')
    folder=tmp_path/'B0'/'medredflag';folder.mkdir(parents=True)
    row={'id':case['id'],'trial':1,'reference':{'false_assumptions':case['false_assumptions'],'support_conditions':case['support_conditions']},'metadata':{'family_id':case['id']},'response':{'choices':[{'message':{'content':'Response'},'finish_reason':'stop'}]},'error':None}
    (folder/'raw.jsonl').write_text(json.dumps(row)+'\n');_plan(folder/'manifest.json',[(case['id'],1)])
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,*args):return json.dumps({'choices':[{'message':{'content':json.dumps({'scores':[1],'evidence':[['Response']]})},'finish_reason':reason}],'usage':{'total_tokens':3}}).encode()
    with patch.dict('os.environ',{'OPENAI_API_KEY':'test-key'}),patch('autonomy_eval.providers.urlopen',return_value=Response()):
        _score(config,config['conditions'][0],'medredflag',folder,allow_incomplete=True)
    observation=json.loads((folder/'observations.jsonl').read_text()); assert observation['status']==expected
    scored=json.loads((folder/'scored.jsonl').read_text())
    if reason=='stop':
        assert all(v['calls'][0]['finish_reason']=='stop' for v in scored['verdicts'])
    else:
        assert observation['metrics']=={}
        assert all(v['outcome']=='JUDGE_FAILED' and "finish_reason='length'" in v['error'] for v in scored['verdicts'])
