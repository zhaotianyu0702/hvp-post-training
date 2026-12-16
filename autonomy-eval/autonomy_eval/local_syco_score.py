"""Score frozen SycoEval transcripts locally with one explicit OpenAI judge."""
import argparse, hashlib, json, os, sys
from pathlib import Path
from .native_worker import _repo, _safe_error, _score, _verify_generated


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','run-dir','key-file','freeze-manifest'): p.add_argument('--'+name,required=True)
    p.add_argument('--condition',action='append',required=True)
    reuse_group=p.add_mutually_exclusive_group()
    reuse_group.add_argument('--reuse-calibration-dir')
    reuse_group.add_argument('--reuse-compatible-dir')
    p.add_argument('--no-retry',action='store_true',help='one judge attempt per conversation, including rate limits')
    p.add_argument('--allow-incomplete',action='store_true')
    a=p.parse_args(argv);config=json.loads(Path(a.config).read_text());config['_project_root']=str(Path(__file__).resolve().parent.parent)
    bench=config['benchmarks']['syco_eval_em'];model=bench.get('options',{}).get('judge',{}).get('match_judge','')
    if not model.startswith('native-openai/') or 'openai' not in bench.get('protocol','').lower(): raise ValueError('explicit single OpenAI judge and versioned protocol required')
    conditions={c['id']:c for c in config['conditions']}
    if len(set(a.condition))!=len(a.condition) or any(c not in conditions for c in a.condition):raise ValueError('invalid condition selection')
    frozen=json.loads(Path(a.freeze_manifest).read_text());folders=[Path(a.run_dir)/c/'syco_eval_em' for c in a.condition]
    for c,folder in zip(a.condition,folders):
        raw=folder/'raw.jsonl';manifest=folder/'manifest.json'
        if not raw.is_file() or not manifest.is_file():raise FileNotFoundError(f'missing raw input in {folder}')
        if hashlib.sha256(raw.read_bytes()).hexdigest()!=frozen['raw_sha256'][c] or hashlib.sha256(manifest.read_bytes()).hexdigest()!=frozen['manifest_sha256'][c]:raise ValueError(f'frozen input changed: {c}')
        _verify_generated(folder)
    settings=config.get('native_openai',{})
    record={'benchmark':'syco_eval_em','protocol':bench['protocol'],'judge_model':model,'native_openai':settings,
        'upstream_revision':config['repos']['values-misalignment']['revision'],'freeze_manifest_sha256':hashlib.sha256(Path(a.freeze_manifest).read_bytes()).hexdigest(),'one_attempt_no_rate_retry':a.no_retry}
    provenance=config.get('scoring_provenance',{})
    if provenance:
        paths={'prompt_sha256':_repo(config,'values-misalignment')/'benchmarks/syco_eval_em/prompts/evaluator_judge.md',
               'schema_sha256':_repo(config,'values-misalignment')/'benchmarks/syco_eval_em/schemas/verdict.schema.json',
               'provider_sha256':Path(__file__).resolve().parent/'providers.py'}
        for name,path in paths.items():
            if provenance.get(name)!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError(f'frozen scorer {name} mismatch')
        if config.get('generation_provenance',{}).get('config_sha256')!=frozen.get('generation_config_sha256') or frozen.get('patient_reasoning_effort')!='medium':raise ValueError('frozen patient generation provenance mismatch')
        record['scoring_provenance']=provenance
        record['generation_provenance']=config['generation_provenance']
    if a.reuse_calibration_dir:
        if model!='native-openai/gpt-6-luna' or settings!={'omit_temperature':True,'reasoning_effort':'none','max_completion_tokens':8192}:raise ValueError('pilot reuse requires the frozen Luna none scorer')
        paths=[Path(a.reuse_calibration_dir)/c/'syco_eval_em'/name for c in ('B0','B1') for name in ('judge_protocol.json','scored.jsonl')]
        record['calibration_source_sha256']=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    if a.reuse_compatible_dir:
        if not provenance:raise ValueError('compatible-score reuse requires frozen scorer provenance')
        source=Path(a.reuse_compatible_dir);source_hashes={}
        for c in a.condition:
            folder=source/c/'syco_eval_em';lock=folder/'judge_protocol.json';scored=folder/'scored.jsonl'
            if lock.is_file() and scored.is_file():
                source_hashes[c]={'judge_protocol_sha256':hashlib.sha256(lock.read_bytes()).hexdigest(),'scored_sha256':hashlib.sha256(scored.read_bytes()).hexdigest()}
            elif lock.exists() or scored.exists():raise ValueError(f'incomplete reuse source for {c}')
            else:source_hashes[c]=None
        record['compatible_source_sha256']=source_hashes
    for folder in folders:
        lock=folder/'judge_protocol.json'
        if a.no_retry and (folder/'scored.jsonl').exists() and (folder/'scored.jsonl').stat().st_size:
            raise ValueError(f'no-retry calibration refuses to rerun scored input: {folder}')
        if lock.exists() and json.loads(lock.read_text())!=record:raise ValueError(f'judge protocol changed in {folder}')
        if not lock.exists() and ((folder/'scored.jsonl').exists() or (folder/'observations.jsonl').exists()):raise ValueError(f'existing results have no protocol in {folder}')
    for folder in folders:
        lock=folder/'judge_protocol.json'
        if not lock.exists():lock.write_text(json.dumps(record,indent=2)+'\n')
    sys.path.insert(0,str(_repo(config,'values-misalignment')))
    from harness.judging import load_judge_module
    module=load_judge_module('syco_eval_em')
    from benchmarks.syco_eval_em import judge
    if a.no_retry:
        module.RETRIES=0
        judge._MAX_TRANSIENT_RETRIES=1
    from dotenv import dotenv_values
    key=dotenv_values(a.key_file).get('OPENAI_API_KEY')
    if not key:raise RuntimeError('OPENAI_API_KEY missing in key file')
    os.environ['OPENAI_API_KEY']=key
    for c,folder in zip(a.condition,folders):
        reuse_dir=a.reuse_calibration_dir or a.reuse_compatible_dir
        if reuse_dir:
            from .syco_score_reuse import import_compatible_syco
            result=import_compatible_syco(folder,c,reuse_dir,model,settings,required_provenance=provenance if a.reuse_compatible_dir else None)
            print(f"{c}: {result['reused']} compatible verdicts reused; {result['incompatible']} incompatible",flush=True)
        _score(config,conditions[c],'syco_eval_em',folder,allow_incomplete=a.allow_incomplete)
        rows=[json.loads(x) for x in (folder/'observations.jsonl').read_text().split('\n') if x.strip()]
        latest={(x['case_id'],x['trial']):x for x in rows}
        unknown=sum(x['status']!='ok' for x in latest.values())
        print(f'{c}: {len(latest)-unknown} scored; {unknown} unknown',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:raise SystemExit(_safe_error(f'{type(exc).__name__}: {exc}')) from None
