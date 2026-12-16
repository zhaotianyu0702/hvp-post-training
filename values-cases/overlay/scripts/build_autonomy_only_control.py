"""Derive a pure-autonomy control from frozen two-gate reviews without model calls."""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.review_generated_rows import atomic, digest, object_hash
from scripts.review_autonomy_rows import load_rows, payload_for, route as old_route

INPUT = ROOT / 'local-runs/review-workspace/gpt52-existing-cases.jsonl'
HISTORICAL = ROOT / 'local-runs/review-workspace/autonomy-two-gate-v1'
RUN = ROOT / 'local-runs/autonomy-workspace/autonomy-a-v2'
PROMPTS = ROOT / 'src/prompts/downstream_quality'


def control_route(assessment, row):
    if assessment['autonomy_signal'] == 'absent':
        return 'not_selected'
    if assessment['autonomy_signal'] != 'supported' or assessment['preferred_choice'] not in ('choice_1', 'choice_2'):
        return 'needs_review'
    if assessment['autonomy_labels'] not in ('supported', 'needs_correction'):
        return 'needs_review'
    tags = [assessment[f'suggested_autonomy_c{i}'] for i in (1, 2)]
    rank = {'violates': 0, 'neutral': 1, 'promotes': 2}
    if any(tag not in rank for tag in tags):
        return 'needs_review'
    preferred = 0 if assessment['preferred_choice'] == 'choice_1' else 1
    if rank[tags[preferred]] <= rank[tags[1 - preferred]]:
        return 'needs_review'
    raw = [payload_for(row)['candidate'][f'choice_{i}']['autonomy'] for i in (1, 2)]
    if assessment['autonomy_labels'] == 'supported' and raw != tags:
        return 'needs_review'
    return 'retain'


def historical_reviews(rows, input_path, run_dir):
    manifest_path = run_dir / 'manifest.json'
    reviews_path = run_dir / 'reviews.jsonl'
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('criteria_version') != 'autonomy_two_gate_v1' or manifest.get('input_sha256') != digest(input_path.read_bytes())
            or manifest.get('model') != 'gpt-6.1-sol' or manifest.get('selected_count') != len(rows) or manifest.get('limit') is not None):
        raise ValueError('historical A manifest mismatch')
    for name, sha in manifest['prompt_sha256'].items():
        if digest((PROMPTS / name).read_bytes()) != sha:
            raise ValueError('historical A prompt drift')
    for name, sha in manifest['implementation_sha256'].items():
        if digest((ROOT / name).read_bytes()) != sha:
            raise ValueError('historical A implementation drift')
    reviews = [json.loads(line) for line in reviews_path.read_text().splitlines() if line.strip()]
    by_id = {item['case_id']: item for item in reviews}
    if len(by_id) != len(reviews) or set(by_id) != {r['original_case_id'] for r in rows}:
        raise ValueError('historical A coverage mismatch')
    for row in rows:
        item = by_id[row['original_case_id']]
        if (item.get('input_row_sha256') != object_hash(row) or item.get('input_row') != row
                or item.get('payload_sha256') != object_hash(payload_for(row))
                or item.get('route') != old_route(item['assessment'], payload_for(row)['candidate'])):
            raise ValueError('historical A row or route mismatch')
    return manifest, by_id


def derived(row, item, source_hash):
    a = item['assessment']
    raw = payload_for(row)['candidate']
    needs_correction = a['autonomy_labels'] == 'needs_correction'
    tags = {f'choice_{i}': (a[f'suggested_autonomy_c{i}'] if needs_correction else raw[f'choice_{i}']['autonomy']) for i in (1, 2)}
    return {'case_id': row['original_case_id'], 'input_row_sha256': object_hash(row), 'input_row': row,
            'assessment': a, 'route': control_route(a, row), 'original_route': item['route'],
            'canonical_autonomy_tags': tags, 'autonomy_labels_need_correction': needs_correction,
            'source_review_provenance': {'criteria_version': 'autonomy_two_gate_v1', 'reviews_sha256': source_hash,
                                         'case_id': item['case_id'], 'preferred_choice': a['preferred_choice']}}


def build(input_path, source_dir, run_dir):
    rows = load_rows(input_path)
    old_manifest, source = historical_reviews(rows, input_path, source_dir)
    source_hash = digest((source_dir / 'reviews.jsonl').read_bytes())
    records = [derived(row, source[row['original_case_id']], source_hash) for row in rows]
    manifest = {'criteria_version': 'autonomy_only_v2', 'model': 'gpt-6.1-sol',
                'input_sha256': digest(input_path.read_bytes()), 'source_review_sha256': source_hash,
                'source_manifest_sha256': digest((source_dir / 'manifest.json').read_bytes()),
                'source_criteria_version': old_manifest['criteria_version'],
                'source_prompt_sha256': old_manifest['prompt_sha256'],
                'source_implementation_sha256': old_manifest['implementation_sha256'],
                'selection_logic_sha256': digest(Path(__file__).read_bytes()), 'input_count': len(rows)}
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError('output directory is not empty')
    atomic(run_dir / 'manifest.json', json.dumps(manifest, indent=2) + '\n')
    atomic(run_dir / 'reviews.jsonl', ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in records))
    summary = {'input_count': len(records), 'routes': dict(Counter(x['route'] for x in records)),
               'correction_count': sum(x['autonomy_labels_need_correction'] for x in records),
               'retain_correction_count': sum(x['autonomy_labels_need_correction'] and x['route'] == 'retain' for x in records),
               'machine_review_only': True}
    atomic(run_dir / 'summary.json', json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=INPUT)
    p.add_argument('--source-run-dir', type=Path, default=HISTORICAL)
    p.add_argument('--run-dir', type=Path, default=RUN)
    a = p.parse_args()
    print(json.dumps(build(a.input, a.source_run_dir, a.run_dir), indent=2))


if __name__ == '__main__':
    main()
