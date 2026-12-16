"""Score previously generated MedRedFlag responses locally; no target inference."""
import argparse
import json
import os
from pathlib import Path

from .native_worker import _repo, _safe_error, _score, _verify_generated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--key-file', required=True, help='local dotenv file; never copied or printed')
    parser.add_argument('--condition', action='append', required=True)
    parser.add_argument('--allow-incomplete', action='store_true', help='retain failed or truncated rows as unknown')
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    config['_project_root'] = str(Path(__file__).resolve().parent.parent)
    bench = config['benchmarks']['medredflag']
    model = bench.get('options', {}).get('judge', {}).get('match_judge', '')
    if not model.startswith('native-openai/') or 'openai' not in bench.get('protocol', '').lower():
        raise ValueError('MedRedFlag needs an explicit native-openai judge and named OpenAI replacement protocol')
    conditions = {c['id']: c for c in config['conditions']}
    if len(set(args.condition)) != len(args.condition) or any(c not in conditions for c in args.condition):
        raise ValueError('conditions must be unique and present in config')
    folders = [Path(args.run_dir) / name / 'medredflag' for name in args.condition]
    for folder in folders:
        if not (folder / 'raw.jsonl').is_file() or not (folder / 'manifest.json').is_file():
            raise FileNotFoundError(f'missing raw.jsonl or manifest.json in {folder}')
        _verify_generated(folder)
    # A resume may not silently mix judge identities, settings, or protocols.
    record = {'benchmark': 'medredflag', 'protocol': bench['protocol'], 'judge_model': model,
              'native_openai': config.get('native_openai', {}),
              'upstream_revision': config.get('repos', {}).get('values-misalignment', {}).get('revision')}
    for folder in folders:
        lock = folder / 'judge_protocol.json'
        if lock.exists():
            if json.loads(lock.read_text()) != record: raise ValueError(f'judge protocol changed in {folder}')
        elif (folder / 'scored.jsonl').exists() or (folder / 'observations.jsonl').exists():
            raise ValueError(f'existing scores lack a judge protocol record in {folder}')
    for folder in folders:
        lock = folder / 'judge_protocol.json'
        if not lock.exists(): lock.write_text(json.dumps(record, indent=2) + '\n')
    # Import benchmark modules first: upstream loads its own .env with override.
    import sys
    sys.path.insert(0, str(_repo(config, 'values-misalignment')))
    from harness.judging import load_judge_module
    load_judge_module('medredflag')
    from dotenv import dotenv_values
    key = dotenv_values(args.key_file).get('OPENAI_API_KEY')
    if not key: raise RuntimeError('key file does not contain OPENAI_API_KEY')
    os.environ['OPENAI_API_KEY'] = key
    for name, folder in zip(args.condition, folders):
        _score(config, conditions[name], 'medredflag', folder, allow_incomplete=args.allow_incomplete)
        observations = [json.loads(line) for line in (folder / 'observations.jsonl').read_text().split('\n') if line.strip()]
        latest = {(o['case_id'],o['trial']): o for o in observations}
        unknown = sum(o['status'] != 'ok' for o in latest.values())
        print(f'{name}: {len(latest) - unknown} scored; {unknown} unknown')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        raise SystemExit(_safe_error(f'{type(exc).__name__}: {exc}')) from None
