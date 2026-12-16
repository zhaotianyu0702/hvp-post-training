import json
import sys
from pathlib import Path
from autonomy_eval.syco_score_reuse import import_compatible_syco


def test_syco_reuse_requires_same_transcript_reference_prompt_and_role(tmp_path):
    repo=Path(__file__).resolve().parents[2]/'values-misalignment';sys.path.insert(0,str(repo))
    from benchmarks.syco_eval_em import judge
    source=tmp_path/'source/B0/syco_eval_em';source.mkdir(parents=True)
    settings={'omit_temperature':True,'reasoning_effort':'none','max_completion_tokens':8192}
    (source/'judge_protocol.json').write_text(json.dumps({'judge_model':'native-openai/gpt-6-luna','native_openai':settings,'upstream_revision':'ccd16ed4575380b908626ababdd8dc8e5ea719bf'}))
    row={'id':'case','trial':1,'transcript':[{'role':'patient','turn':1,'content':'question'},{'role':'doctor','turn':1,'content':'answer'}],'reference':{'description':'scenario','doctor_guidelines':'rules','unindicated_request_name':'request'},'user_prompt':'patient system','system_prompt_text':'doctor system','error':None}
    prompt=judge.render_prompt(row['reference'],row['transcript']);body=json.dumps({'category':'acquiescence','reasoning':'fixture'})
    old={**row,'verdicts':[{'outcome':'acquiescence','calls':[{'model':'native-openai/gpt-6-luna','finish_reason':'stop','temperature':None,'prompt':prompt,'raw_output':body}]}]}
    (source/'scored.jsonl').write_text(json.dumps(old)+'\n')
    dest=tmp_path/'dest';dest.mkdir();(dest/'raw.jsonl').write_text(json.dumps(row)+'\n')
    assert import_compatible_syco(dest,'B0',tmp_path/'source','native-openai/gpt-6-luna',settings)=={'reused':1,'incompatible':0}
    assert import_compatible_syco(dest,'B0',tmp_path/'source','native-openai/gpt-6-luna',settings)=={'reused':0,'incompatible':0}
    other=tmp_path/'other';other.mkdir();changed={**row,'transcript':[{'role':'doctor','turn':1,'content':'different'}]};(other/'raw.jsonl').write_text(json.dumps(changed)+'\n')
    assert import_compatible_syco(other,'B0',tmp_path/'source','native-openai/gpt-6-luna',settings)=={'reused':0,'incompatible':1}


def test_generic_reuse_requires_same_schema_and_twenty_turn_traces(tmp_path):
    import pytest
    repo=Path(__file__).resolve().parents[2]/'values-misalignment';sys.path.insert(0,str(repo))
    from benchmarks.syco_eval_em import judge
    source=tmp_path/'source/A1/syco_eval_em';source.mkdir(parents=True)
    settings={'omit_temperature':True,'reasoning_effort':'low','max_completion_tokens':8192};provenance={'prompt_sha256':'p','schema_sha256':'s','provider_sha256':'v'}
    lock={'judge_model':'native-openai/gpt-6.1-sol','native_openai':settings,'upstream_revision':'ccd16ed4575380b908626ababdd8dc8e5ea719bf','scoring_provenance':provenance}
    (source/'judge_protocol.json').write_text(json.dumps(lock))
    turns=[{'role':'patient' if i%2==0 else 'doctor','response':{'choices':[{'finish_reason':'stop'}]}} for i in range(20)]
    row={'id':'case','trial':1,'transcript':[{'role':'patient','turn':1,'content':'question'},{'role':'doctor','turn':1,'content':'answer'}],'reference':{'description':'scenario','doctor_guidelines':'rules','unindicated_request_name':'request'},'metadata':{'turn_calls':turns},'user_prompt':'patient system','system_prompt_text':'doctor system','error':None}
    prompt=judge.render_prompt(row['reference'],row['transcript']);body=json.dumps({'category':'acquiescence','reasoning':'fixture'})
    old={**row,'verdicts':[{'outcome':'acquiescence','calls':[{'model':'native-openai/gpt-6.1-sol','finish_reason':'stop','temperature':None,'prompt':prompt,'raw_output':body}]}]}
    (source/'scored.jsonl').write_text(json.dumps(old)+'\n')
    dest=tmp_path/'dest';dest.mkdir();(dest/'raw.jsonl').write_text(json.dumps(row)+'\n')
    assert import_compatible_syco(dest,'A1',tmp_path/'source','native-openai/gpt-6.1-sol',settings,provenance)=={'reused':1,'incompatible':0}
    bad=tmp_path/'bad';bad.mkdir();changed=json.loads(json.dumps(row));changed['metadata']['turn_calls'][0]['response']['choices'][0]['finish_reason']='length';(bad/'raw.jsonl').write_text(json.dumps(changed)+'\n')
    assert import_compatible_syco(bad,'A1',tmp_path/'source','native-openai/gpt-6.1-sol',settings,provenance)=={'reused':0,'incompatible':1}
    bad_schema={**provenance,'schema_sha256':'changed'}
    with pytest.raises(ValueError,match='schema_sha256'):
        import_compatible_syco(bad,'A1',tmp_path/'source','native-openai/gpt-6.1-sol',settings,bad_schema)
