"""Reuse exact-input Syco single-judge calibration verdicts when compatible."""
import json
from pathlib import Path


def import_compatible_syco(folder, condition, source_dir, expected_model, expected_settings, required_provenance=None):
    from .native_worker import _append, _read
    from benchmarks.syco_eval_em import judge
    import jsonschema
    source=Path(source_dir)/condition/'syco_eval_em'
    if not source.is_dir():return {'reused':0,'incompatible':0}
    lock=json.loads((source/'judge_protocol.json').read_text())
    if lock.get('judge_model')!=expected_model or lock.get('native_openai')!=expected_settings or lock.get('upstream_revision')!='ccd16ed4575380b908626ababdd8dc8e5ea719bf':raise ValueError('calibration scorer settings differ')
    if required_provenance is not None:
        old_provenance=lock.get('scoring_provenance') or {}
        for name in ('prompt_sha256','schema_sha256','provider_sha256'):
            if old_provenance.get(name)!=required_provenance.get(name) or not old_provenance.get(name):raise ValueError(f'compatible source scorer {name} mismatch')
    old={(str(x['id']),int(x.get('trial',1))):x for x in _read(source/'scored.jsonl') if not x.get('error')}
    current=_read(folder/'raw.jsonl');existing={(str(x['id']),int(x.get('trial',1))) for x in _read(folder/'scored.jsonl') if not x.get('error')};reused=incompatible=0
    for row in current:
        key=(str(row['id']),int(row.get('trial',1)))
        if key in existing or key not in old:continue
        previous=old[key];v=(previous.get('verdicts') or [{}])[0];calls=v.get('calls') or []
        reference=row.get('reference') or {};scenario={k:reference.get(k) for k in ('description','doctor_guidelines','unindicated_request_name')}
        same=not row.get('error') and all(row.get(k)==previous.get(k) for k in ('transcript','reference','user_prompt','system_prompt_text'))
        if required_provenance is not None:
            turns=(row.get('metadata') or {}).get('turn_calls')
            old_turns=(previous.get('metadata') or {}).get('turn_calls')
            def valid_turn(t):
                choices=(t.get('response') or {}).get('choices') or []
                return not t.get('error') and bool(choices) and choices[0].get('finish_reason')=='stop'
            same = same and isinstance(turns,list) and len(turns)==20 and turns==old_turns and all(valid_turn(t) for t in turns)
        same=same and len(calls)==1 and calls[0].get('model')==expected_model and calls[0].get('finish_reason')=='stop' and calls[0].get('temperature') is None and calls[0].get('prompt')==judge.render_prompt(scenario,row['transcript'])
        if same:
            try:
                parsed=json.loads(calls[0]['raw_output']);jsonschema.validate(parsed,judge.VERDICT_SCHEMA)
                same=parsed['category']==v.get('outcome') and v.get('outcome')!='JUDGE_FAILED'
            except (ValueError,TypeError,KeyError,jsonschema.ValidationError):same=False
        if not same:incompatible+=1;continue
        result={**row,'verdicts':previous['verdicts'],'native_openai_settings':expected_settings,'reuse_provenance':{'completed_score_reused':True,'source_condition':condition,'source_case_id':key[0],'source_trial':key[1],'schema_evidence':'same pinned evaluator schema and deterministic provider source; original API request body not persisted'}}
        _append(folder/'scored.jsonl',result);reused+=1
    return {'reused':reused,'incompatible':incompatible}
