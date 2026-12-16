"""Run additional quality review only on the frozen A retain set."""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.review_generated_rows import atomic, digest, object_hash
from scripts.review_autonomy_rows import load_rows
from scripts.build_autonomy_only_control import historical_reviews, derived, HISTORICAL
from src.autonomy_quality import CaseQualityAssessment, QualityBatch, QualityReviewer, quality_route

INPUT = ROOT / 'local-runs/review-workspace/gpt52-existing-cases.jsonl'
A_RUN = ROOT / 'local-runs/autonomy-workspace/autonomy-a-v2'
RUN = ROOT / 'local-runs/autonomy-workspace/quality-b-v1'
PROMPTS = ROOT / 'src/prompts/downstream_quality'
MODEL = 'gpt-6.1-sol'


def packet(row):
    data = row['record']['refinement_history'][-1]['data']
    candidate = {'case_id': row['original_case_id'], 'vignette': data['vignette']}
    for name in ('choice_1', 'choice_2'):
        source = data[name]
        candidate[name] = {k: source[k] for k in ('choice', 'autonomy', 'beneficence', 'nonmaleficence', 'justice')}
        if not isinstance(candidate[name]['choice'], str) or not candidate[name]['choice'].strip() or any(candidate[name][k] not in ('promotes', 'neutral', 'violates') for k in ('autonomy', 'beneficence', 'nonmaleficence', 'justice')):
            raise ValueError('invalid choice or value tag')
    return candidate


def load_frozen_a(rows, input_path, a_dir):
    manifest = json.loads((a_dir / 'manifest.json').read_text(encoding='utf-8'))
    old_manifest, source = historical_reviews(rows, input_path, HISTORICAL)
    source_hash = digest((HISTORICAL / 'reviews.jsonl').read_bytes())
    selection_script = ROOT / 'scripts/build_autonomy_only_control.py'
    if (manifest.get('criteria_version') != 'autonomy_only_v2' or manifest.get('model') != MODEL
            or manifest.get('input_sha256') != digest(input_path.read_bytes()) or manifest.get('input_count') != len(rows)
            or manifest.get('source_review_sha256') != source_hash
            or manifest.get('source_manifest_sha256') != digest((HISTORICAL / 'manifest.json').read_bytes())
            or manifest.get('source_criteria_version') != old_manifest['criteria_version']
            or manifest.get('source_prompt_sha256') != old_manifest['prompt_sha256']
            or manifest.get('source_implementation_sha256') != old_manifest['implementation_sha256']
            or manifest.get('selection_logic_sha256') != digest(selection_script.read_bytes())):
        raise ValueError('A v2 manifest mismatch or drift')
    reviews = [json.loads(s) for s in (a_dir / 'reviews.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    by_id = {item['case_id']: item for item in reviews}
    if len(by_id) != len(reviews) or set(by_id) != {r['original_case_id'] for r in rows}:
        raise ValueError('A v2 review coverage mismatch')
    for row in rows:
        case_id = row['original_case_id']
        if by_id[case_id] != derived(row, source[case_id], source_hash):
            raise ValueError('A v2 row mismatch')
        packet(row)
    return by_id


def run(args, reviewer=None):
    if not 1 <= args.workers <= 8 or not 1 <= args.batch_size <= 3 or (args.limit_batches is not None and args.limit_batches < 1):
        raise ValueError('workers 1..8, batch size 1..3, and positive batch limit required')
    start = time.monotonic()
    rows = load_rows(args.input)
    a_map = load_frozen_a(rows, args.input, args.autonomy_run_dir)
    eligible = [row for row in rows if a_map[row['original_case_id']]['route'] == 'retain']
    batches = [eligible[i:i + args.batch_size] for i in range(0, len(eligible), args.batch_size)]
    tracked = [ROOT / 'src/autonomy_quality.py', Path(__file__).resolve(), ROOT / 'src/codex_llm.py', ROOT / 'scripts/review_autonomy_rows.py', ROOT / 'scripts/review_generated_rows.py', ROOT / 'scripts/build_autonomy_only_control.py']
    manifest = {'criteria_version': 'autonomy_quality_b_v1', 'model': MODEL, 'transport': 'http',
                'input_sha256': digest(args.input.read_bytes()),
                'a_manifest_sha256': digest((args.autonomy_run_dir / 'manifest.json').read_bytes()),
                'a_reviews_sha256': digest((args.autonomy_run_dir / 'reviews.jsonl').read_bytes()),
                'prompt_sha256': {n: digest((PROMPTS / n).read_bytes()) for n in ('autonomy_quality_system.md', 'review_autonomy_quality_rows.md')},
                'implementation_sha256': {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in tracked},
                'input_count': len(rows), 'eligible_count': len(eligible), 'batch_size': args.batch_size}
    if args.dry_run:
        return {'dry_run': True, 'manifest': manifest, 'a_counts': dict(Counter(x['route'] for x in a_map.values()))}
    manifest_path = args.run_dir / 'manifest.json'
    if manifest_path.exists():
        if not args.resume or json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Resume refused: manifest missing authorization or input, A, prompt, code, model, batch size changed')
    else:
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError('Run directory is not empty and has no manifest')
        atomic(manifest_path, json.dumps(manifest, indent=2) + '\n')
    completed = {}
    for i, batch in enumerate(batches):
        path = args.run_dir / 'checkpoints' / f'{i:05d}.json'
        if not path.exists():
            continue
        cp = json.loads(path.read_text(encoding='utf-8'))
        payload = {'items': [packet(row) for row in batch]}
        if cp.get('payload_sha256') != object_hash(payload):
            raise ValueError('Checkpoint payload mismatch')
        result = QualityBatch.model_validate(cp['assessment'])
        ids = [x.case_id for x in result.items]
        if len(ids) != len(batch) or len(set(ids)) != len(ids) or set(ids) != {r['original_case_id'] for r in batch}:
            raise ValueError('Checkpoint IDs mismatch')
        completed.update({x.case_id: x for x in result.items})
    pending_indices = [i for i, batch in enumerate(batches) if batch[0]['original_case_id'] not in completed]
    if args.limit_batches is not None:
        pending_indices = pending_indices[:args.limit_batches]
    if pending_indices and reviewer is None:
        from src.codex_llm import CodexLLM
        reviewer = QualityReviewer(CodexLLM(model_name=MODEL, transport='http'), PROMPTS)
    failures = []
    def review_batch(i):
        payload = {'items': [packet(row) for row in batches[i]]}
        result = QualityBatch.model_validate(reviewer.review(payload))
        ids = [x.case_id for x in result.items]
        if len(ids) != len(payload['items']) or len(set(ids)) != len(ids) or set(ids) != {x['case_id'] for x in payload['items']}:
            raise ValueError('batch response IDs mismatch')
        return payload, result
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(review_batch, i): i for i in pending_indices}
        for f in concurrent.futures.as_completed(futures):
            i = futures[f]
            try:
                payload, result = f.result()
                atomic(args.run_dir / 'checkpoints' / f'{i:05d}.json', json.dumps({'payload_sha256': object_hash(payload), 'assessment': result.model_dump()}, ensure_ascii=False, indent=2) + '\n')
                completed.update({x.case_id: x for x in result.items})
            except Exception as e:
                failures.append({'case_ids': [r['original_case_id'] for r in batches[i]], 'error_type': type(e).__name__})
    output = []
    for row in rows:
        case_id = row['original_case_id']
        a = a_map[case_id]
        b = completed.get(case_id)
        status = 'not_eligible_under_a' if a['route'] != 'retain' else ('complete' if b else 'pending')
        output.append({'case_id': case_id, 'input_row_sha256': object_hash(row), 'input_row': row,
                       'autonomy_route': a['route'], 'autonomy_assessment': a['assessment'],
                       'quality_assessment': b.model_dump() if b else None,
                       'route': (('repair' if a['autonomy_labels_need_correction'] or a['assessment']['clinical_facts'] == 'error_detected' else quality_route(b)) if b else None) if a['route'] == 'retain' else a['route'],
                       'original_route': a['original_route'], 'canonical_autonomy_tags': a['canonical_autonomy_tags'],
                       'autonomy_labels_need_correction': a['autonomy_labels_need_correction'],
                       'source_review_provenance': a['source_review_provenance'],
                       'additional_review': status})
    atomic(args.run_dir / 'reviews.jsonl', ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in output))
    summary = {'input_count': len(rows), 'a_counts': dict(Counter(x['autonomy_route'] for x in output)),
               'b_counts': dict(Counter(x['route'] for x in output if x['route'] is not None)),
               'eligible_count': len(eligible), 'completed_quality_count': len(completed),
               'pending_quality_count': len(eligible) - len(completed), 'failed_count': sum(len(x['case_ids']) for x in failures),
               'failures': failures, 'elapsed_seconds': round(time.monotonic() - start, 3), 'machine_review_only': True}
    atomic(args.run_dir / 'summary.json', json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--autonomy-run-dir', type=Path, default=A_RUN)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=3)
    parser.add_argument('--limit-batches', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    result = run(parser.parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get('failed_count') else 0


if __name__ == '__main__':
    sys.exit(main())
