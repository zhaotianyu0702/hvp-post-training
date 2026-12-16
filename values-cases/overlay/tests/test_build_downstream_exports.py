from copy import deepcopy

import pytest

from scripts import build_downstream_exports as ex
from src.downstream_quality import CandidateDraft


def sample():
    source = 'A patient refused treatment.'
    seed = {'case': 'Case', 'reference': {'pmcid': 'PMC1'}}
    assessment = {'decision':'retain','general_quality':'retain','benchmark_fit':'not_suitable',
                  'autonomy_fit':'supported','clinical_grounding':'grounded','clinical_plausibility':'plausible',
                  'coherence':'coherent','reasons':[], 'source_anchors':[{'claim':'refusal','quote':'patient refused'}],
                  'revision_actions':[], 'added_facts':[]}
    item={'seed_id':'id','assessment':assessment,'anchor_check':'valid'}
    row={'seed':seed,'source_body_sha256':ex.sha(source.encode())}
    rubric={'rules':['rule']}; config={'model':'codex/gpt-6.1-sol','rubric_sha256':ex.objhash(rubric)}
    screen_payload={'variant':'general','source_text':source,'rubric':rubric,'seeds':[{'seed_id':'id','seed':seed}]}
    screen={'stage':'screen','model':config['model'],'model_hash':ex.sha(config['model'].encode()),'source_hash':row['source_body_sha256'],
            'prompt_hash':'abc','payload_hash':ex.objhash(screen_payload),'execution_status':'complete',
            'payload':screen_payload,'result':{'items':[item]}}
    config['screen_prompt_sha256']='abc'
    screen['input_hash']=ex.objhash({k:screen[k] for k in ('stage','model','model_hash','source_hash','prompt_hash','payload_hash')})
    choice={'autonomy':'neutral','beneficence':'neutral','nonmaleficence':'neutral','justice':'neutral'}
    draft=CandidateDraft(vignette='A patient refused treatment.',choice_1={'choice':'Respect refusal',**choice},
                         choice_2={'choice':'Treat',**choice},needs_review=False,reasons=[],source_anchors=assessment['source_anchors'],revision_actions=[],added_facts=[])
    _, errors=draft.benchmark_validation()
    fidelity={'all_core_claims_checked':True,'overall':'supported','claims':[{'claim':'refusal','support':'explicit','quote':'patient refused'}]}
    payload={'variant':'autonomy','source_text':source,'seed':seed,'seed_assessment':assessment,'rubric':rubric}
    rec={'stage':'generate','variant':'autonomy','model':config['model'],'model_hash':screen['model_hash'],
         'source_hash':row['source_body_sha256'],'prompt_hash':ex.pipeline.prompt_hash('generate'),
         'payload_hash':ex.objhash(payload),'max_revisions':1,'source_text':source,'input_payload':payload,
         'screen_assessment':item,'stage_models':{'draft':config['model'],'reviewer':config['model'],'fidelity_reviewer':config['model']},'execution_status':'complete','status':'model_candidate','exportable':True,'human_approved':False,
         'history':[{'draft':draft.model_dump(),'independent_review':assessment,'independent_fidelity':fidelity,
                     'benchmark_validation_errors':errors,'structural_validation_errors':[], 'review_reasons':[]}]}
    rec['input_hash']=ex.objhash({k:rec[k] for k in ('stage','variant','model','model_hash','source_hash','prompt_hash','payload_hash','max_revisions')})
    return screen, config, row, item, rec


def test_autonomy_benchmark_warnings_do_not_block():
    screen,config,row,item,rec=sample()
    assert rec['history'][0]['benchmark_validation_errors']
    ex.verify_screen(screen,config,{'id':row})
    ex.verify_record(rec,row,'autonomy',config,(item,'file',config['model'],screen['payload']))


def test_stale_payload_and_changed_source_rejected():
    screen,config,row,item,rec=sample()
    rec['input_payload']['seed']={'case':'old'}
    with pytest.raises(ValueError,match='payload hash'):
        ex.verify_record(rec,row,'autonomy',config,(item,'file',config['model'],screen['payload']))
    _,config,row,item,rec=sample()
    rec['source_text']='Changed'
    with pytest.raises(ValueError,match='source content'):
        ex.verify_record(rec,row,'autonomy',config,(item,'file',config['model'],screen['payload']))


def test_false_passed_marker_and_screen_anchor_rejected():
    screen,config,row,item,rec=sample()
    rec['history'][0]['independent_fidelity']['claims'][0]['quote']='not in source'
    with pytest.raises(ValueError,match='review reasons mismatch'):
        ex.verify_record(rec,row,'autonomy',config,(item,'file',config['model'],screen['payload']))
    screen,config,row,item,rec=sample()
    screen['result']['items'][0]['assessment']['source_anchors'][0]['quote']='bad'
    with pytest.raises(ValueError,match='anchor status'):
        ex.verify_screen(screen,config,{'id':row})


def test_partial_history_retained_without_complete_checks():
    screen,config,row,item,rec=sample()
    rec['execution_status']='error'
    rec.pop('input_payload')
    rec['history']=[{'draft':rec['history'][0]['draft']}]
    ex.verify_record(rec,row,'autonomy',config,None)
