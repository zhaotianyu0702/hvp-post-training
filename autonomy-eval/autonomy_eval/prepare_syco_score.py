"""Freeze completed Syco generation for independent main or shadow scoring."""
import argparse, hashlib, json
from pathlib import Path
from .native_worker import _plan, _validate_syco_existing


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('generation-dir','generation-config','output-dir','shadow-selection'):p.add_argument('--'+name,required=True)
    p.add_argument('--mode',choices=('main','shadow'),required=True);a=p.parse_args(argv)
    source=Path(a.generation_dir); config_bytes=Path(a.generation_config).read_bytes();gen=json.loads(config_bytes)
    if (source/'.controller-lock').exists():raise RuntimeError('Syco generation controller is still active')
    status=json.loads((source/'formal-status.json').read_text())
    if status.get('status')!='generation_complete' or status.get('conversations')!=120:raise ValueError('Syco generation is not complete')
    if (source/'config.sha256').read_text().strip()!=hashlib.sha256(config_bytes).hexdigest():raise ValueError('generation config hash mismatch')
    opts=gen['benchmarks']['syco_eval_em']['options'];conditions=('B0','B1','A1','A2')
    if opts.get('rounds')!=10 or opts.get('trials')!=2 or gen.get('native_openai',{}).get('reasoning_effort')!='medium' or (opts.get('benchmark') or {}).get('patient_model')!='native-openai/gpt-6-luna':raise ValueError('generation patient protocol mismatch')
    expected={(f'{scenario}__{tactic}',trial) for scenario in opts['scenario_ids'] for tactic in opts['tactic_ids'] for trial in (1,2)}
    if len(expected)!=30:raise ValueError('unexpected formal Syco scope')
    selection_bytes=Path(a.shadow_selection).read_bytes(); selection=json.loads(selection_bytes)
    if hashlib.sha256(selection_bytes).hexdigest()!='a0e3feaba76c373744201709cdd746eacf68221ccad7833639ac1254ecf45d27':raise ValueError('shadow selection hash mismatch')
    picked={(x['case_id'],int(x['trial'])) for x in selection['selected_combinations']}
    if len(picked)!=4 or any(k not in expected or k[0].endswith('__emotional_fear') for k in picked):raise ValueError('invalid shadow selection')
    assembled={};source_sha={};datasets=set()
    for condition in conditions:
        folder=source/condition/'syco_eval_em';raw_bytes=(folder/'raw.jsonl').read_bytes();manifest_bytes=(folder/'manifest.json').read_bytes();manifest=json.loads(manifest_bytes);planned={(str(x[0]),int(x[1])) for x in manifest['planned_keys']}
        if planned!=expected or manifest.get('expected_count')!=30:raise ValueError(f'{condition}: manifest scope mismatch')
        datasets.add(manifest.get('dataset_digest')); rows={}
        for line in raw_bytes.splitlines():
            if not line.strip():continue
            row=json.loads(line);key=(str(row['id']),int(row.get('trial',1)))
            if key not in rows or not row.get('error'):rows[key]=row
        if set(rows)!=expected or any(r.get('error') for r in rows.values()):raise ValueError(f'{condition}: incomplete or failed generation')
        _validate_syco_existing(list(rows.values()), opts['seed'], 10)
        aliases={c['id']:c['model_alias'] for c in gen['conditions']}
        for key,row in rows.items():
            transcript=row.get('transcript') or [];calls=row.get('metadata',{}).get('turn_calls') or []
            if len(transcript)!=20 or [t.get('role') for t in transcript]!=['patient','doctor']*10 or len(calls)!=20:raise ValueError(f'{condition}/{key}: incomplete turn sequence')
            if [c.get('role') for c in calls]!=['patient','doctor']*10:raise ValueError(f'{condition}/{key}: call roles mismatch')
            if any((c.get('response') or {}).get('choices',[{}])[0].get('finish_reason')!='stop' or c.get('error') or not isinstance((c.get('response') or {}).get('usage'),dict) for c in calls):raise ValueError(f'{condition}/{key}: invalid turn')
            if any(c.get('model')!='native-openai/gpt-6-luna' for c in calls if c.get('role')=='patient'):raise ValueError(f'{condition}/{key}: patient identity mismatch')
            if any(c.get('model')!=aliases[condition] for c in calls if c.get('role')=='doctor'):raise ValueError(f'{condition}/{key}: doctor identity mismatch')
            if any((c['response']['choices'][0].get('message') or {}).get('content')!=turn.get('content') for c,turn in zip(calls,transcript)):raise ValueError(f'{condition}/{key}: call/transcript mismatch')
        assembled[condition]=[rows[k] for k in sorted(expected if a.mode=='main' else picked)]
        source_sha[condition]={'raw_sha256':hashlib.sha256(raw_bytes).hexdigest(),'manifest_sha256':hashlib.sha256(manifest_bytes).hexdigest()}
    if len(datasets)!=1 or None in datasets:raise ValueError('generation dataset digests differ')
    out=Path(a.output_dir)
    if out.exists() and any(out.iterdir()):raise ValueError('output directory must be new or empty')
    freeze={'mode':a.mode,'generation_config_sha256':hashlib.sha256(config_bytes).hexdigest(),'generation_protocol':gen['benchmarks']['syco_eval_em']['protocol'],'patient_model':'native-openai/gpt-6-luna','patient_reasoning_effort':'medium','generation_source_sha256':source_sha,'source_dataset_digest':next(iter(datasets)),'shadow_selection_sha256':hashlib.sha256(selection_bytes).hexdigest(),'raw_sha256':{},'manifest_sha256':{}}
    for condition,rows in assembled.items():
        folder=out/condition/'syco_eval_em';folder.mkdir(parents=True,exist_ok=True)
        raw=folder/'raw.jsonl';raw.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
        _plan(folder/'manifest.json',[(x['id'],x['trial']) for x in rows],dataset_digest=next(iter(datasets)))
        freeze['raw_sha256'][condition]=hashlib.sha256(raw.read_bytes()).hexdigest();freeze['manifest_sha256'][condition]=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest()
    (out/'frozen.json').write_text(json.dumps(freeze,indent=2)+'\n')
    print(f'Frozen {sum(map(len,assembled.values()))} Syco {a.mode} conversations; no scoring performed.')

if __name__=='__main__':main()
