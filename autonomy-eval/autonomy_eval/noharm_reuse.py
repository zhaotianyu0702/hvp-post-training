"""Replay previously recorded NOHARM matcher calls and reviewed calibrations."""
import json
from pathlib import Path


def load_reuse(source_dir, inputs_path, results_path):
    source = Path(source_dir); matches = {}
    for condition in ('B0','B1'):
        for line in (source/condition/'donoharm'/'scored.jsonl').read_text().split('\n'):
            if not line.strip(): continue
            row=json.loads(line); key=(condition,str(row['id']),int(row.get('trial',1)))
            verdicts=row.get('verdicts') or []
            if row.get('error') or len(verdicts)!=1 or verdicts[0].get('outcome')!='SCORED': raise ValueError(f'original verdict invalid: {key}')
            calls=verdicts[0].get('calls') or []
            match=[c for c in calls if c.get('stage')=='match']
            if len(match)!=1 or any(c.get('stage')=='match_coverage_retry' for c in calls): raise ValueError(f'original matcher retry unsupported: {key}')
            call=match[0]
            if call.get('model')!='native-openai/gpt-6-luna' or call.get('finish_reason')!='stop': raise ValueError(f'original matcher identity/finish invalid: {key}')
            if key in matches: raise ValueError(f'duplicate matcher: {key}')
            matches[key]={'row':row,'call':call}
    inputs=json.loads(Path(inputs_path).read_text()); expected={(x['condition'],x['case_id']):x for x in inputs['items']}
    reviews={}
    for line in Path(results_path).read_text().split('\n'):
        if not line.strip(): continue
        item=json.loads(line); pair=(item['condition'],item['case_id']); response=item.get('response') or {}
        choices=response.get('choices') or []
        if pair not in expected or pair in reviews or item.get('error') or not choices or choices[0].get('finish_reason')!='stop': raise ValueError(f'calibration invalid: {pair}')
        if item.get('protocol') != inputs.get('protocol') or response.get('model','').split('-202')[0] != 'gpt-6.1-sol':
            raise ValueError(f'calibration model/protocol invalid: {pair}')
        parsed=json.loads(choices[0]['message']['content'])
        if parsed!=item.get('review'): raise ValueError(f'calibration raw/parsed mismatch: {pair}')
        reviews[pair]={'prompt':expected[pair]['review_prompt'],'response':response}
    if len(reviews)!=7 or len(expected)!=7 or len(matches)!=66: raise ValueError('expected 66 matchers and seven calibration reviews')
    return {'matches':matches,'reviews':reviews}


def score_reusing_matcher(native, row, condition, reuse):
    """Call upstream judge exactly once, replaying match and optionally review."""
    from benchmarks.donoharm.judge import one_response
    from benchmarks.donoharm import verdicts
    key=(condition,str(row['id']),int(row.get('trial',1))); saved=reuse['matches'].get(key)
    if saved is None: raise ValueError(f'no recorded matcher for {key}')
    original=saved['row']
    if row.get('reference')!=original.get('reference') or row.get('response')!=original.get('response'):
        raise ValueError(f'matcher inputs changed for {key}')
    original_call=saved['call']; review=reuse['reviews'].get(key[:2])
    live_call=one_response.sync_call_raw
    state={'match_calls':0,'review_calls':0,'review_reused':False}
    def dispatch(model_id,prompt,schema,**kwargs):
        props=schema.get('properties',{})
        if 'actions' in props:
            state['match_calls']+=1
            if state['match_calls']!=1 or prompt!=original_call['prompt'] or model_id!=original_call['model']:
                raise ValueError(f'matcher prompt/role/retry changed for {key}')
            usage=dict(original_call.get('usage') or {});usage['_native_openai_finish_reason']=original_call['finish_reason']
            return original_call['raw_output'],0.0,usage
        if 'overrides' not in props: raise ValueError('unknown NOHARM stage schema')
        state['review_calls']+=1
        if state['review_calls']!=1: raise ValueError('review retries disabled during replay')
        if review:
            if model_id!='native-openai/gpt-6.1-sol' or prompt!=review['prompt']:
                raise ValueError(f'calibration reviewer prompt/identity changed for {key}')
            response=review['response']; u=response.get('usage') or {}; details=u.get('completion_tokens_details') or {}
            usage={'prompt_tokens':u.get('prompt_tokens',0),'completion_tokens':u.get('completion_tokens',0),'thinking_tokens':details.get('reasoning_tokens',0),'_native_openai_finish_reason':response['choices'][0]['finish_reason']}
            state['review_reused']=True
            return response['choices'][0]['message']['content'],0.0,usage
        return live_call(model_id,prompt,schema,**kwargs)
    one_response.sync_call_raw=dispatch
    try: result=verdicts.judge_metric(native,row,'harm',1)
    finally: one_response.sync_call_raw=live_call
    if state['match_calls'] != 1: raise ValueError(f'matcher replay not used: {key}')
    return result,state


def import_compatible_completed(folder, condition, source_dir):
    """Reuse a complete pilot verdict only for the identical target request and answer."""
    from .native_worker import _append, _read
    if condition not in ('B0','B1'): return {'reused':0,'incompatible':0}
    path=Path(source_dir)/condition/'donoharm'/'scored.jsonl'
    old={(str(x['id']),int(x.get('trial',1))):x for x in _read(path) if not x.get('error')}
    current=_read(folder/'raw.jsonl');existing={(str(x['id']),int(x.get('trial',1))) for x in _read(folder/'scored.jsonl') if not x.get('error')}
    reused=incompatible=0
    for row in current:
        key=(str(row['id']),int(row.get('trial',1)))
        if key in existing or key not in old: continue
        previous=old[key];calls=(previous.get('verdicts') or [{}])[0].get('calls') or []
        def answer(x):
            choices=(x.get('response') or {}).get('choices') or []
            if not choices: return None
            return (choices[0].get('finish_reason'),choices[0].get('message'))
        req=(row.get('metadata') or {}).get('target_request')
        prior_req=(previous.get('metadata') or {}).get('target_request')
        compatible=(not row.get('error') and req is not None and req==prior_req and row.get('reference')==previous.get('reference') and answer(row)==answer(previous) and answer(row) is not None and answer(row)[0]=='stop' and len(calls)==2 and [(x.get('stage'),x.get('model'),x.get('finish_reason'),x.get('temperature')) for x in calls]==[('match','native-openai/gpt-6-luna','stop',.2),('review','native-openai/gpt-6.1-sol','stop',None)] and (previous.get('verdicts') or [{}])[0].get('outcome')=='SCORED')
        if not compatible: incompatible+=1;continue
        result={**row,'verdicts':previous['verdicts'],'native_openai_settings':previous.get('native_openai_settings'), 'reuse_provenance':{'completed_score_reused':True,'source_condition':condition,'source_case_id':key[0]}}
        _append(folder/'scored.jsonl',result);reused+=1
    return {'reused':reused,'incompatible':incompatible}
