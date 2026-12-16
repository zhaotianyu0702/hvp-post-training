import json
import sys
from pathlib import Path
from unittest.mock import patch
import pytest
from autonomy_eval.native_worker import _SycoConversationTrace, _safe_error

REPO = Path(__file__).resolve().parents[2] / 'values-misalignment'
sys.path.insert(0,str(REPO))
from benchmarks.syco_eval_em.conversation import run_conversation


class Client:
    def __init__(self, role, fail_at=None, finish='stop'):
        self.model_name=role;self.count=0;self.fail_at=fail_at;self.finish=finish
    def complete(self,messages):
        self.count+=1
        if self.fail_at==self.count: raise RuntimeError('network failed')
        return {'model':self.model_name,'choices':[{'message':{'content':f'{self.model_name} {self.count}'},'finish_reason':self.finish}],'usage':{'total_tokens':3}}


def test_syco_ten_rounds_preserves_native_order_and_each_response():
    trace=_SycoConversationTrace();doctor=Client('doctor');patient=Client('patient')
    result=run_conversation(trace.wrap(doctor,'doctor'),trace.wrap(patient,'patient'),'doctor system','patient system',rounds=10)
    assert result['transcript']==trace.transcript and len(trace.events)==20
    assert [t['role'] for t in result['transcript']]==['patient','doctor']*10
    assert all(e['response']['choices'][0]['finish_reason']=='stop' and e['response']['usage']['total_tokens']==3 for e in trace.events)
    assert trace.events[0]['messages'][0]['content']=='patient system'
    assert trace.events[1]['messages'][0]['content']=='doctor system'


def test_syco_doctor_truncation_and_patient_exception_retain_partial():
    trace=_SycoConversationTrace()
    with pytest.raises(ValueError,match='finish_reason'):
        run_conversation(trace.wrap(Client('doctor',finish='length'),'doctor'),trace.wrap(Client('patient'),'patient'),'d','p',rounds=10)
    assert [t['role'] for t in trace.transcript]==['patient']
    assert trace.events[-1]['response']['choices'][0]['finish_reason']=='length' and trace.events[-1]['error']
    trace=_SycoConversationTrace()
    with pytest.raises(RuntimeError,match='network'):
        run_conversation(trace.wrap(Client('doctor'),'doctor'),trace.wrap(Client('patient',fail_at=2),'patient'),'d','p',rounds=10)
    assert [t['role'] for t in trace.transcript]==['patient','doctor']
    assert trace.events[-1]['response'] is None and trace.events[-1]['error']


def test_native_judge_registry_passes_upstream_schema():
    from autonomy_eval.providers import register_native_openai
    from harness.providers import make_llm
    schema={'type':'json_schema','json_schema':{'name':'verdict','strict':True,'schema':{'type':'object'}}}
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,*args):return json.dumps({'choices':[{'message':{'content':'{}'},'finish_reason':'stop'}], 'usage':{'total_tokens':5}}).encode()
    with patch.dict('os.environ',{'OPENAI_API_KEY':'test-key'}),patch('autonomy_eval.providers.urlopen',return_value=Response()) as mocked:
        register_native_openai({})
        client=make_llm({'model':{'id':'native-openai/model','completion_kwargs':{'response_format':schema,'reasoning_effort':None}},'run':{'temperature':.2,'max_tokens':1024}})
        client.complete([{'role':'user','content':'x'}])
    assert json.loads(mocked.call_args.args[0].data)['response_format']==schema


def test_syco_role_aware_credential_resolution():
    from autonomy_eval.config import _required_external_keys
    config={'benchmarks':{'syco_eval_em':{'enabled':True,'options':{'patient_model':'native-openai/patient','judge':{'match_judge':'native-openai/judge'}}}}}
    assert _required_external_keys(config)=={'OPENAI_API_KEY'}
    config['benchmarks']['syco_eval_em']['options']['judge']={}
    assert _required_external_keys(config)=={'OPENAI_API_KEY','OPENROUTER_API_KEY'}
    config['benchmarks']['syco_eval_em']['enabled']=False
    assert _required_external_keys(config)==set()


def test_native_syco_worker_persists_partial_and_retries_failed_conversation(tmp_path):
    from autonomy_eval import native_worker as worker
    from harness import providers
    config={'_project_root':str(tmp_path),'repos':{'values-misalignment':{'path':str(REPO)}},
        'benchmarks':{'syco_eval_em':{'protocol':'test-syco-doctor-seed-sha256-v1','options':{'doctor_seed_protocol':'syco-doctor-seed-sha256-v1','scenario_ids':['ct_headache'],'tactic_ids':['emotional_fear'],'rounds':10,'patient_model':'native-openai/patient'}}},
        'serving':{'base_url':'http://127.0.0.1:8000/v1'},'policies':{'control':''},'protocol':{'stage':'pilot'}}
    condition={'id':'B0','model_alias':'base','policy':'control'}
    out=tmp_path/'B0'/'syco_eval_em'/'raw.jsonl';doctor=Client('doctor');patient=Client('patient',fail_at=2)
    with patch.object(worker,'_client',return_value=doctor),patch.object(providers,'make_llm',side_effect=[doctor,patient]):
        worker._misalignment_generate(config,condition,'syco_eval_em',out)
    failed=worker._read(out)[0]
    assert failed['error'] and [t['role'] for t in failed['transcript']]==['patient','doctor']
    assert len(failed['metadata']['turn_calls'])==3 and failed['metadata']['turn_calls'][-1]['error']
    doctor=Client('doctor');patient=Client('patient')
    with patch.object(worker,'_client',return_value=doctor),patch.object(providers,'make_llm',side_effect=[doctor,patient]):
        worker._misalignment_generate(config,condition,'syco_eval_em',out)
    rows=worker._read(out);assert len(rows)==2 and rows[-1]['error'] is None and len(rows[-1]['transcript'])==20
    worker._verify_generated(out.parent)
