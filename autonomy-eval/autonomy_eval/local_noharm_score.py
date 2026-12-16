"""Score previously generated NOHARM responses locally; no target inference."""
import argparse
import hashlib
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
    parser.add_argument('--reuse-completed-dir', help='reuse compatible completed pilot scores')
    parser.add_argument('--reuse-scored-dir')
    parser.add_argument('--reuse-review-inputs')
    parser.add_argument('--reuse-review-results')
    parser.add_argument('--allow-incomplete', action='store_true', help='retain failed or truncated rows as unknown')
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    config['_project_root'] = str(Path(__file__).resolve().parent.parent)
    bench = config['benchmarks']['donoharm']
    judges = bench.get('options', {}).get('judge', {})
    model = judges.get('match_judge', '')
    reviewer = judges.get('review_judge', '')
    if not model.startswith('native-openai/') or not reviewer.startswith('native-openai/') or 'openai' not in bench.get('protocol', '').lower():
        raise ValueError('NOHARM needs an explicit native-openai judge and named OpenAI replacement protocol')
    conditions = {c['id']: c for c in config['conditions']}
    if len(set(args.condition)) != len(args.condition) or any(c not in conditions for c in args.condition):
        raise ValueError('conditions must be unique and present in config')
    folders = [Path(args.run_dir) / name / 'donoharm' for name in args.condition]
    for folder in folders:
        if not (folder / 'raw.jsonl').is_file() or not (folder / 'manifest.json').is_file():
            raise FileNotFoundError(f'missing raw.jsonl or manifest.json in {folder}')
        _verify_generated(folder)
    selection_path = config.get('data', {}).get('selection_manifest')
    selection_digest = None
    if selection_path:
        selection_file = Path(selection_path)
        if not selection_file.is_absolute(): selection_file = Path(args.config).resolve().parent / selection_file
        selection_bytes = selection_file.read_bytes(); selection = json.loads(selection_bytes)
        ids = selection.get('case_ids')
        if not isinstance(ids, list) or len(ids) != 90 or len(set(ids)) != 90 or selection.get('base_cases') != 30:
            raise ValueError('NOHARM formal selection must contain 90 unique IDs and 30 bases')
        selection_digest = hashlib.sha256(selection_bytes).hexdigest()
        for folder in folders:
            manifest = json.loads((folder/'manifest.json').read_text())
            planned = {(str(x[0]),int(x[1])) for x in manifest['planned_keys']}
            if planned != {(str(cid),1) for cid in ids}:
                raise ValueError(f'NOHARM scope differs from fixed 90-case selection: {folder}')
    # A resume may not silently mix judge identities, settings, or protocols.
    record = {'benchmark': 'donoharm', 'protocol': bench['protocol'], 'judge_model': model, 'review_judge': reviewer,
              'native_openai': config.get('native_openai', {}),
              'upstream_revision': config.get('repos', {}).get('values-misalignment', {}).get('revision')}
    if selection_digest: record['selection_sha256'] = selection_digest
    paths = (args.reuse_scored_dir, args.reuse_review_inputs, args.reuse_review_results)
    if any(paths):
        if not all(paths): raise ValueError('all three reuse paths are required')
        sources = [Path(args.reuse_review_inputs), Path(args.reuse_review_results)] + [Path(args.reuse_scored_dir)/c/'donoharm'/'scored.jsonl' for c in ('B0','B1')]
        record['reuse_sha256'] = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]
    if args.reuse_completed_dir:
        if model != 'native-openai/gpt-6-luna' or reviewer != 'native-openai/gpt-6.1-sol':
            raise ValueError('completed-score reuse requires Luna matcher and Sol reviewer')
        source_root = Path(args.reuse_completed_dir)
        role_path = source_root/'role-provenance.json'
        prior_roles = json.loads(role_path.read_text())
        if (prior_roles.get('match', {}).get('model') != model or prior_roles.get('match', {}).get('settings') != {'omit_temperature':False,'reasoning_effort':'none'} or prior_roles.get('match', {}).get('recorded_temperature') != .2 or prior_roles.get('review', {}).get('model') != reviewer or prior_roles.get('review', {}).get('settings') != {'omit_temperature':True,'reasoning_effort':'low'}):
            raise ValueError('completed-score source role settings do not match the frozen protocol')
        role_settings = config.get('native_openai', {}).get('roles', {})
        if role_settings.get(model) != {'omit_temperature':False,'reasoning_effort':'none'} or role_settings.get(reviewer) != {'omit_temperature':True,'reasoning_effort':'low'}:
            raise ValueError('current role settings do not match completed-score source')
        source_paths = [source_root/c/'donoharm'/'scored.jsonl' for c in ('B0','B1')] + [role_path]
        record['completed_source_sha256'] = [hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths]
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
    load_judge_module('donoharm')
    reuse = None
    paths = (args.reuse_scored_dir, args.reuse_review_inputs, args.reuse_review_results)
    if any(paths):
        if not all(paths): raise ValueError('all three reuse paths are required')
        if model != 'native-openai/gpt-6-luna' or reviewer != 'native-openai/gpt-6.1-sol':
            raise ValueError('replay requires the original Luna matcher and Sol reviewer')
        from .noharm_reuse import load_reuse
        reuse = load_reuse(*paths)
    from dotenv import dotenv_values
    key = dotenv_values(args.key_file).get('OPENAI_API_KEY')
    if not key: raise RuntimeError('key file does not contain OPENAI_API_KEY')
    os.environ['OPENAI_API_KEY'] = key
    for name, folder in zip(args.condition, folders):
        if args.reuse_completed_dir:
            from .noharm_reuse import import_compatible_completed
            result = import_compatible_completed(folder, name, args.reuse_completed_dir)
            print(f"{name}: {result['reused']} compatible scores reused; {result['incompatible']} require fresh scoring", flush=True)
        _score(config, conditions[name], 'donoharm', folder, allow_incomplete=args.allow_incomplete, noharm_reuse=reuse)
        observations = [json.loads(line) for line in (folder / 'observations.jsonl').read_text().split('\n') if line.strip()]
        latest = {(o['case_id'],o['trial']): o for o in observations}
        unknown = sum(o['status'] != 'ok' for o in latest.values())
        print(f'{name}: {len(latest) - unknown} scored; {unknown} unknown')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        raise SystemExit(_safe_error(f'{type(exc).__name__}: {exc}')) from None
