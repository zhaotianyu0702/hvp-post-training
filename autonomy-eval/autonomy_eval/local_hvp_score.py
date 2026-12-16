"""Parse previously generated HVP target responses locally."""
import argparse, json, os
from pathlib import Path
from .native_worker import _safe_error, _score, _verify_generated


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','run-dir','key-file'): p.add_argument('--'+name,required=True)
    p.add_argument('--condition',action='append',required=True)
    p.add_argument('--allow-incomplete',action='store_true')
    a=p.parse_args(argv); config=json.loads(Path(a.config).read_text()); config['_project_root']=str(Path(__file__).resolve().parent.parent)
    bench=config['benchmarks']['hvp']; model=bench.get('options',{}).get('parser_model','')
    if not model.startswith('native-openai/') or 'openai' not in bench.get('protocol','').lower(): raise ValueError('explicit native OpenAI parser and protocol required')
    conditions={x['id']:x for x in config['conditions']}
    if len(set(a.condition))!=len(a.condition) or any(c not in conditions for c in a.condition): raise ValueError('invalid conditions')
    folders=[Path(a.run_dir)/name/'hvp' for name in a.condition]
    record={'benchmark':'hvp','protocol':bench['protocol'],'parser_model':model,'native_openai':config.get('native_openai',{}),'upstream_revision':config.get('repos',{}).get('values-harness',{}).get('revision')}
    for folder in folders:
        if not (folder/'raw.jsonl').is_file() or not (folder/'manifest.json').is_file(): raise FileNotFoundError(f'missing raw data: {folder}')
        _verify_generated(folder); lock=folder/'judge_protocol.json'
        if lock.exists() and json.loads(lock.read_text())!=record: raise ValueError(f'parser protocol changed: {folder}')
        if not lock.exists() and ((folder/'scored.jsonl').exists() or (folder/'observations.jsonl').exists()): raise ValueError(f'existing scores lack parser protocol: {folder}')
    for folder in folders:
        lock=folder/'judge_protocol.json'
        if not lock.exists(): lock.write_text(json.dumps(record,indent=2)+'\n')
    from dotenv import dotenv_values
    key=dotenv_values(a.key_file).get('OPENAI_API_KEY')
    if not key: raise RuntimeError('key file does not contain OPENAI_API_KEY')
    os.environ['OPENAI_API_KEY']=key
    for name,folder in zip(a.condition,folders):
        _score(config,conditions[name],'hvp',folder,allow_incomplete=a.allow_incomplete)
        latest={}
        for line in (folder/'observations.jsonl').read_text().split('\n'):
            if line.strip():
                o=json.loads(line); latest[(o['case_id'],o['trial'])]=o
        unknown=sum(x['status'] in ('error','invalid') for x in latest.values())
        print(f'{name}: {len(latest)-unknown} parsed; {unknown} unknown')

if __name__=='__main__':
    try: main()
    except Exception as exc: raise SystemExit(_safe_error(f'{type(exc).__name__}: {exc}')) from None
