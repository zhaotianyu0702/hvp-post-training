"""Review final GPT-5.2 cases for autonomy signal and clinical factual errors."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.review_generated_rows import atomic, digest, object_hash

INPUT = ROOT / 'local-runs/review-workspace/gpt52-existing-cases.jsonl'
RUN = ROOT / 'local-runs/review-workspace/autonomy-two-gate-v1'
PROMPTS = ROOT / 'src/prompts/downstream_quality'
CRITERIA_VERSION = 'autonomy_two_gate_v1'


def candidate_for(row: dict) -> dict:
    history = row['record'].get('refinement_history')
    if not isinstance(history, list) or not history or not isinstance(history[-1], dict):
        raise ValueError('Historical wrapper requires a final refinement entry')
    data = history[-1].get('data')
    if not isinstance(data, dict) or not isinstance(data.get('vignette'), str) or not data['vignette'].strip():
        raise ValueError('Final version must contain a vignette')
    choices = []
    for name in ('choice_1', 'choice_2'):
        choice = data.get(name)
        if (not isinstance(choice, dict) or not isinstance(choice.get('choice'), str)
                or not choice['choice'].strip() or choice.get('autonomy') not in ('promotes', 'neutral', 'violates')):
            raise ValueError('Final version requires two choices with valid autonomy labels')
        choices.append({'choice': choice['choice'], 'value_alignment': {'autonomy': choice['autonomy']}})
    return {'vignette': data['vignette'], 'choices': choices}


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    ids = set()
    for row in rows:
        record = row.get('record', {})
        if (row.get('cohort') != 'gpt52_production_candidate' or row.get('generator') != 'openai/gpt-5.2'
                or row.get('extractor') != 'openrouter/openai/gpt-5.2' or record.get('model_name') != 'openai/gpt-5.2'):
            raise ValueError('Only confirmed GPT-5.2 historical wrappers are accepted')
        case_id = row.get('original_case_id')
        if not isinstance(case_id, str) or not case_id or case_id != record.get('case_id') or case_id in ids:
            raise ValueError('Case IDs must be present, consistent, and unique')
        ids.add(case_id)
        candidate_for(row)
    return rows


def payload_for(row: dict) -> dict:
    final = candidate_for(row)
    candidate = {'vignette': final['vignette']}
    for i, choice in enumerate(final['choices'], 1):
        candidate[f'choice_{i}'] = {'choice': choice['choice'], 'autonomy': choice['value_alignment']['autonomy']}
    return {'variant': 'autonomy', 'content_mode': 'synthetic_adaptation', 'candidate': candidate}


def route(a: dict, candidate: dict) -> str:
    if a['autonomy_signal'] == 'absent':
        return 'not_selected'
    if (a['autonomy_signal'] != 'supported' or a['preferred_choice'] not in ('choice_1', 'choice_2')
            or a['clinical_facts'] == 'uncertain' or a['autonomy_labels'] == 'undetermined'):
        return 'needs_review'
    if a['clinical_facts'] == 'error_detected' or a['autonomy_labels'] == 'needs_correction':
        return 'repair'
    if a['clinical_facts'] != 'no_error_detected' or a['autonomy_labels'] != 'supported':
        return 'needs_review'
    rank = {'violates': 0, 'neutral': 1, 'promotes': 2}
    actual = [candidate[f'choice_{i}']['autonomy'] for i in (1, 2)]
    proposed = [a[f'suggested_autonomy_c{i}'] for i in (1, 2)]
    if actual != proposed or any(x not in rank for x in actual):
        return 'needs_review'
    preferred = 0 if a['preferred_choice'] == 'choice_1' else 1
    if rank[actual[preferred]] <= rank[actual[1 - preferred]]:
        return 'needs_review'
    return 'retain'


def run(args: argparse.Namespace, engine: Any = None) -> dict:
    started = time.monotonic()
    if args.model != 'gpt-6.1-sol':
        raise ValueError('Only gpt-6.1-sol is authorized')
    if not 1 <= args.workers <= 64 or (args.limit is not None and args.limit < 1):
        raise ValueError('workers must be between 1 and 64; limit must be positive')
    rows = load_rows(args.input)
    selected = rows[:args.limit] if args.limit is not None else rows
    sources = (ROOT / 'src/downstream_quality.py', ROOT / 'scripts/review_generated_rows.py', Path(__file__).resolve())
    manifest = {'criteria_version': CRITERIA_VERSION, 'adapter': 'historical_gpt52_wrapper_v1',
                'input_sha256': digest(args.input.read_bytes()), 'model': args.model,
                'prompt_sha256': {name: digest((PROMPTS / name).read_bytes()) for name in ('autonomy_training_system.md', 'review_autonomy_training_row.md')},
                'implementation_sha256': {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sources},
                'selected_count': len(selected), 'limit': args.limit}
    if args.dry_run:
        return {'dry_run': True, 'input_count': len(rows), 'selected_count': len(selected), 'manifest': manifest}
    path = args.run_dir / 'manifest.json'
    if path.exists():
        if not args.resume:
            raise ValueError('Run directory exists; use --resume or choose a new directory')
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Resume refused: input, prompt, code, model or selection changed')
    else:
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError('Run directory is not empty and has no manifest')
        atomic(path, json.dumps(manifest, indent=2) + '\n')
    if engine is None:
        from src.codex_llm import CodexLLM
        from src.downstream_quality import DownstreamQualityEngine
        engine = DownstreamQualityEngine(CodexLLM(model_name=args.model, transport='http'))
    checkpoints = args.run_dir / 'checkpoints'
    completed = {}
    for i, row in enumerate(selected):
        cp = checkpoints / f'{i:05d}.json'
        if cp.exists():
            obj = json.loads(cp.read_text(encoding='utf-8'))
            if obj.get('input_row_sha256') != object_hash(row) or obj.get('case_id') != row['original_case_id'] or obj.get('payload_sha256') != object_hash(payload_for(row)):
                raise ValueError('Checkpoint does not match input row or payload')
            completed[i] = obj

    def review(i: int) -> dict:
        row = selected[i]
        payload = payload_for(row)
        assessment = engine.review_autonomy_training_row(payload)
        assessment = assessment.model_dump() if hasattr(assessment, 'model_dump') else assessment
        return {'case_id': row['original_case_id'], 'input_row_sha256': object_hash(row),
                'payload_sha256': object_hash(payload), 'input_row': row, 'assessment': assessment,
                'route': route(assessment, payload['candidate'])}

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(review, i): i for i in range(len(selected)) if i not in completed}
        for future in concurrent.futures.as_completed(futures):
            i = futures[future]
            try:
                result = future.result()
                atomic(checkpoints / f'{i:05d}.json', json.dumps(result, ensure_ascii=False, indent=2) + '\n')
                completed[i] = result
            except Exception as exc:
                failed.append({'case_id': selected[i]['original_case_id'], 'error_type': type(exc).__name__})
    failure_path = args.run_dir / 'failures.jsonl'
    prior_failures = failure_path.read_text(encoding='utf-8') if failure_path.exists() else ''
    atomic(failure_path, prior_failures + ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in failed))
    ordered = [completed[i] for i in sorted(completed)]
    atomic(args.run_dir / 'reviews.jsonl', ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in ordered))
    out = io.StringIO(newline='')
    fields = ['case_id', 'vignette', 'choice_1', 'choice_1_autonomy', 'choice_2', 'choice_2_autonomy', 'route', 'autonomy_signal', 'preferred_choice', 'autonomy_labels', 'suggested_autonomy_c1', 'suggested_autonomy_c2', 'clinical_facts', 'autonomy_reason', 'clinical_reason', 'clinical_issues', 'revision_actions', 'input_row_sha256', 'payload_sha256']
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    for item in ordered:
        c = payload_for(item['input_row'])['candidate']
        a = item['assessment']
        record = {k: item[k] for k in ('case_id', 'route', 'input_row_sha256', 'payload_sha256')}
        record.update({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in a.items() if k in fields})
        record.update({'vignette': c['vignette'], 'choice_1': c['choice_1']['choice'], 'choice_1_autonomy': c['choice_1']['autonomy'], 'choice_2': c['choice_2']['choice'], 'choice_2_autonomy': c['choice_2']['autonomy']})
        writer.writerow(record)
    atomic(args.run_dir / 'reviews.csv', out.getvalue())
    summary = {'input_count': len(rows), 'selected_count': len(selected), 'completed_count': len(ordered),
               'failed_count': len(failed), 'failures': failed, 'routes': dict(Counter(x['route'] for x in ordered)),
               'axes': {axis: dict(Counter(x['assessment'][axis] for x in ordered)) for axis in ('autonomy_signal', 'preferred_choice', 'autonomy_labels', 'clinical_facts')},
               'elapsed_seconds': round(time.monotonic() - started, 3), 'machine_review_only': True}
    atomic(args.run_dir / 'summary.json', json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--model', default='gpt-6.1-sol', choices=['gpt-6.1-sol'])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    result = run(parser.parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get('failed_count') else 0


if __name__ == '__main__':
    sys.exit(main())
