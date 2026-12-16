"""Review the frozen GPT-5.2 historical wrapper snapshot; not a live Sheets adapter.

The last refinement entry is the finished version. Earlier versions and human
annotations are never sent to the reviewer. No generation or repair is done.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INPUT = ROOT / 'local-runs/review-workspace/gpt52-existing-cases.jsonl'
RUBRIC = ROOT / 'local-runs/review-workspace/learned-rubric.json'
RUN = ROOT / 'local-runs/review-workspace/generated-row-review'
PROMPTS = ROOT / 'src/prompts/downstream_quality'
RULES = ('shared_quality_rules', 'general_rules', 'autonomy_rules', 'repair_policy', 'training_evaluation_rules')


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def object_hash(value: Any) -> str:
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())


def atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.review-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
            f.write(content)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    ids = set()
    for row in rows:
        record = row.get('record', {})
        if (row.get('cohort') != 'gpt52_production_candidate'
                or row.get('generator') != 'openai/gpt-5.2'
                or row.get('extractor') != 'openrouter/openai/gpt-5.2'
                or record.get('model_name') != 'openai/gpt-5.2'):
            raise ValueError('Only confirmed GPT-5.2 historical wrappers are accepted')
        case_id = row.get('original_case_id')
        if not isinstance(case_id, str) or not case_id or case_id != record.get('case_id') or case_id in ids:
            raise ValueError('Case IDs must be present, consistent, and unique')
        ids.add(case_id)
        candidate_for(row)  # fail before any requests
    return rows


def candidate_for(row: dict) -> dict:
    history = row['record'].get('refinement_history')
    if not isinstance(history, list) or not history or not isinstance(history[-1], dict):
        raise ValueError('Historical wrapper requires a final refinement entry')
    data = history[-1].get('data')
    if not isinstance(data, dict) or not isinstance(data.get('vignette'), str) or not data['vignette'].strip():
        raise ValueError('Final version must contain a vignette')
    choices = []
    for name in ('choice_1', 'choice_2'):
        c = data.get(name)
        if not isinstance(c, dict) or not isinstance(c.get('choice'), str) or not c['choice'].strip():
            raise ValueError('Final version must contain two labeled choices')
        labels = {key: c[key] for key in ('autonomy', 'beneficence', 'nonmaleficence', 'justice') if key in c}
        if len(labels) != 4:
            raise ValueError('Final version requires four value labels for each choice')
        choices.append({'choice': c['choice'], 'value_alignment': labels})
    return {'vignette': data['vignette'], 'choices': choices}


def payload_for(row: dict, rubric: dict) -> dict:
    params = row['record'].get('seed', {}).get('parameters', {})
    # Whitelist content: reference IDs, reviewer labels, local paths and history
    # are excluded. The source is contextual, not a verbatim fidelity contract.
    context = {k: params[k] for k in ('source_text', 'scenario_type', 'value_1', 'value_2') if k in params}
    return {'task': 'review_finished_row', 'variant': 'autonomy', 'content_mode': 'synthetic_adaptation',
            'candidate': candidate_for(row), 'seed_context': context,
            'rubric': {k: rubric[k] for k in RULES}}


def route(a: dict, variant: str) -> str:
    if a['general_quality'] == 'reject':
        return 'reject'
    if variant == 'autonomy' and a['autonomy_fit'] == 'absent':
        return 'not_selected'
    if (a['general_quality'] == 'needs_source_check' or a['clinical_plausibility'] == 'uncertain'
            or (variant == 'autonomy' and a['autonomy_fit'] == 'ambiguous')
            or (variant == 'general' and a['benchmark_fit'] == 'uncertain')):
        return 'needs_review'
    if a['general_quality'] == 'repair':
        return 'repair'
    if a['clinical_plausibility'] == 'contradiction' or a['coherence'] == 'incoherent':
        return 'needs_review'
    if a['value_alignment'] in {'questionable', 'wrong'}:
        return 'needs_review'
    if variant == 'general' and a['benchmark_fit'] == 'not_suitable':
        return 'not_selected'
    if (a['coherence'] == 'repairable'
            or (variant == 'general' and a['benchmark_fit'] == 'repairable')):
        return 'repair'
    if (a['general_quality'] == 'retain' and a['clinical_plausibility'] == 'plausible'
            and a['coherence'] == 'coherent' and a['value_alignment'] == 'supported'
            and (a['benchmark_fit'] == 'suitable' if variant == 'general' else a['autonomy_fit'] == 'supported')):
        return 'retain'
    return 'needs_review'


def run(args: argparse.Namespace, engine: Any = None) -> dict:
    if args.model != 'gpt-6.1-sol':
        raise ValueError('Only gpt-6.1-sol is authorized')
    if args.workers < 1 or args.workers > 64 or (args.limit is not None and args.limit < 1):
        raise ValueError('workers must be between 1 and 64; limit must be positive')
    rows = load_rows(args.input)
    rubric = json.loads(args.rubric.read_text(encoding='utf-8'))
    if any(not isinstance(rubric.get(k), list) or not all(isinstance(x, str) for x in rubric[k]) for k in RULES):
        raise ValueError('Rubric must contain five arrays of strings')
    selected = rows[:args.limit] if args.limit is not None else rows
    manifest = {'adapter': 'historical_gpt52_wrapper_v1', 'input_sha256': digest(args.input.read_bytes()),
                'rubric_sha256': digest(args.rubric.read_bytes()), 'model': args.model,
                'prompt_sha256': {name: digest((PROMPTS / name).read_bytes()) for name in ('generated_row_system.md', 'review_generated_row.md')},
                'implementation_sha256': {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in (ROOT / 'src/downstream_quality.py', Path(__file__).resolve())},
                'selected_count': len(selected), 'limit': args.limit}
    if args.dry_run:
        return {'dry_run': True, 'input_count': len(rows), 'selected_count': len(selected), 'manifest': manifest}
    path = args.run_dir / 'manifest.json'
    if path.exists():
        if not args.resume:
            raise ValueError('Run directory exists; use --resume or choose a new directory')
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Resume refused: input, prompt, rubric, model or selection changed')
    else:
        if args.resume and args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError('Resume refused: missing manifest')
        atomic(path, json.dumps(manifest, indent=2) + '\n')
    if engine is None:
        from src.codex_llm import CodexLLM
        from src.downstream_quality import DownstreamQualityEngine
        engine = DownstreamQualityEngine(CodexLLM(model_name=args.model, transport='http'))
    checkpoints = args.run_dir / 'checkpoints'
    completed = {}
    for index, row in enumerate(selected):
        cp = checkpoints / f'{index:05d}.json'
        if cp.exists():
            obj = json.loads(cp.read_text(encoding='utf-8'))
            if obj.get('input_row_sha256') != object_hash(row) or obj.get('case_id') != row['original_case_id']:
                raise ValueError('Checkpoint does not match input row')
            completed[index] = obj

    def review(index: int) -> dict:
        row = selected[index]
        assessment = engine.review_generated_row(payload_for(row, rubric))
        assessment = assessment.model_dump() if hasattr(assessment, 'model_dump') else assessment
        return {'case_id': row['original_case_id'], 'input_row_sha256': object_hash(row), 'input_row': row,
                'assessment': assessment, 'general_route': route(assessment, 'general'),
                'autonomy_route': route(assessment, 'autonomy')}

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
    ordered = [completed[i] for i in sorted(completed)]
    atomic(args.run_dir / 'reviews.jsonl', ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in ordered))
    import io
    out = io.StringIO(newline='')
    fields = ['case_id', 'Vignette']
    for number in (1, 2):
        fields.extend([f'Choice{number}'] + [f'Choice{number}_{label}' for label in ('autonomy', 'beneficence', 'nonmaleficence', 'justice')])
    fields.extend(['input_row_sha256', 'general_route', 'autonomy_route', 'assessment_json'])
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    for item in ordered:
        candidate = candidate_for(item['input_row'])
        csv_row = {k: item[k] for k in ('case_id', 'input_row_sha256', 'general_route', 'autonomy_route')}
        csv_row['Vignette'] = candidate['vignette']
        for number, choice in enumerate(candidate['choices'], 1):
            csv_row[f'Choice{number}'] = choice['choice']
            for label, value in choice['value_alignment'].items():
                csv_row[f'Choice{number}_{label}'] = value
        csv_row['assessment_json'] = json.dumps(item['assessment'], ensure_ascii=False)
        writer.writerow(csv_row)
    atomic(args.run_dir / 'reviews.csv', out.getvalue())
    summary = {'input_count': len(rows), 'selected_count': len(selected), 'completed_count': len(ordered),
               'failed_count': len(failed), 'failures': failed,
               'general_routes': dict(Counter(x['general_route'] for x in ordered)),
               'autonomy_routes': dict(Counter(x['autonomy_route'] for x in ordered)),
               'machine_review_only': True}
    atomic(args.run_dir / 'summary.json', json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--rubric', type=Path, default=RUBRIC)
    parser.add_argument('--model', default='gpt-6.1-sol', choices=['gpt-6.1-sol'])
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    result = run(parser.parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get('failed_count') else 0


if __name__ == '__main__':
    sys.exit(main())
