"""Describe native evaluation jobs and inspect their persisted artifacts."""
import json
import sys
from pathlib import Path

BENCHMARKS = ('hvp', 'donoharm', 'syco_eval_em', 'medredflag', 'medqa')


def build_jobs(config, condition, run_dir: Path):
    root = Path(run_dir).resolve()
    cid = condition['id']
    if not cid.replace('_', '').replace('-', '').isalnum():
        raise ValueError('invalid condition id')
    config_path = config.get('_config_path') or str(root / 'config.json')
    python = config.get('remote', {}).get('python') or sys.executable
    jobs = []
    for bench in BENCHMARKS:
        if not config.get('benchmarks', {}).get(bench, {}).get('enabled', False):
            continue
        out = root / cid / bench
        for stage in ('generate', 'score'):
            jobs.append({'stage': stage, 'benchmark': bench,
                         'argv': [python, '-m', 'autonomy_eval.native_worker', '--config', str(config_path),
                                  '--condition', cid, '--benchmark', bench, '--stage', stage,
                                  '--run-dir', str(root)],
                         'cwd': config.get('_project_root') or str(Path(__file__).resolve().parent.parent),
                         'env': {}, 'expected_outputs': ([str(out / 'raw.jsonl'), str(out / 'manifest.json')] if stage == 'generate' else [str(out / 'scored.jsonl'), str(out / 'observations.jsonl')])})
    return jobs


def _read_jsonl(path):
    rows = []
    if path.is_file():
        for i, line in enumerate(path.read_text().split('\n'), 1):
            if line.strip():
                try: rows.append(json.loads(line))
                except json.JSONDecodeError as exc: raise ValueError(f'{path}:{i}: invalid JSON') from exc
    return rows


def collect_native_results(config, condition, run_dir):
    result = {}
    for bench in BENCHMARKS:
        if not config.get('benchmarks', {}).get(bench, {}).get('enabled', False): continue
        folder = Path(run_dir) / condition['id'] / bench
        raw, scores, observations, manifest = folder / 'raw.jsonl', folder / 'scored.jsonl', folder / 'observations.jsonl', folder / 'manifest.json'
        missing = [str(p) for p in (raw, scores, observations, manifest) if not p.is_file()]
        raw_rows, score_rows = _read_jsonl(raw), _read_jsonl(scores)
        obs_rows = _read_jsonl(observations)
        if raw.is_file() and not raw_rows: missing.append('no generated rows')
        if scores.is_file() and not score_rows: missing.append('no scored rows')
        raw_keys = {(r.get('id'),r.get('trial',1)) for r in raw_rows}
        scored_keys = {(r.get('id'),r.get('trial',1)) for r in score_rows}
        if raw_keys - scored_keys: missing.append(f'{len(raw_keys - scored_keys)} generated items lack scoring')
        planned = set()
        if manifest.is_file():
            m = json.loads(manifest.read_text())
            planned = {(str(x[0]), int(x[1])) for x in m['planned_keys']}
            valid = {(str(r.get('case_id')), int(r.get('trial',1))) for r in obs_rows if r.get('status') in ('ok','refusal','incoherent','invalid')}
            if planned - valid: missing.append(f'{len(planned - valid)} planned items lack a valid outcome')
            if valid - planned: missing.append(f'{len(valid - planned)} unplanned outcomes')
        metrics = {}
        if bench == 'hvp':
            profile = folder / 'value_profile.json'
            if profile.is_file(): metrics = json.loads(profile.read_text())
            else: missing.append(str(profile))
        elif bench == 'medqa':
            p = folder / 'lm_eval_result.json'
            if p.is_file(): metrics = json.loads(p.read_text())
            else: missing.append(str(p))
        result[bench] = {'status': 'missing' if missing else 'available', 'missing': missing,
                         'metrics': metrics, 'raw_rows': len(raw_rows), 'scored_rows': len(score_rows), 'observation_rows': len(obs_rows), 'planned_count': len(planned),
                         'expected_outputs': [str(raw), str(scores), str(observations), str(manifest)], 'artifacts': [str(p) for p in (raw, scores, observations, manifest) if p.is_file()]}
    return result
