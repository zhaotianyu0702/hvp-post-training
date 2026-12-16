"""Build an offline sheet payload from the complete frozen two-gate review."""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.review_generated_rows import atomic, candidate_for, object_hash
from scripts.review_autonomy_rows import load_rows, payload_for, route
from scripts.build_generated_row_review_exports import HEADERS, sha

BASE = ROOT / 'local-runs/review-workspace'
EXCLUSION = ROOT / 'local-runs/source-run-c/eval-exclusion-ids.json'
FROZEN_INPUT_SHA256 = 'c15dc82054726809a384978f773c7923be5a4277f3019228d2882886a348f73b'
CRITERIA_VERSION = 'autonomy_two_gate_v1'
ADDED = ['model_review_route', 'autonomy_signal', 'preferred_choice', 'autonomy_labels', 'clinical_facts',
         'suggested_autonomy_c1', 'suggested_autonomy_c2', 'autonomy_reason', 'clinical_reason',
         'clinical_issues', 'revision_actions', 'review_model', 'criteria_version']


def build(input_path: Path, snapshot_path: Path, run_dir: Path, exclusion_path: Path,
          output_dir: Path, expected_count: int = 269) -> dict:
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    summary = json.loads((run_dir / 'summary.json').read_text())
    input_hash = sha(input_path)
    if input_hash != FROZEN_INPUT_SHA256 or manifest.get('input_sha256') != input_hash:
        raise ValueError('Frozen review input hash mismatch')
    if (manifest.get('model') != 'gpt-6.1-sol' or manifest.get('criteria_version') != CRITERIA_VERSION
            or manifest.get('selected_count') != expected_count or summary.get('selected_count') != expected_count
            or summary.get('completed_count') != expected_count or summary.get('failed_count') != 0):
        raise ValueError('Review run incomplete or unexpected cohort, model or criteria')
    wrappers = load_rows(input_path)
    snapshot = json.loads(snapshot_path.read_text())['values']
    reviews = [json.loads(s) for s in (run_dir / 'reviews.jsonl').read_text().splitlines() if s.strip()]
    exclusion = json.loads(exclusion_path.read_text())
    excluded = exclusion if isinstance(exclusion, list) else exclusion.get('case_ids')
    if not isinstance(excluded, list) or not excluded or any(not isinstance(x, str) or not x for x in excluded):
        raise ValueError('Invalid evaluation exclusion ID snapshot')
    if not snapshot or snapshot[0] != HEADERS or len(snapshot) != expected_count + 1:
        raise ValueError('Snapshot must have the expected 23 columns and full row count')
    sheet_rows = snapshot[1:]
    if any(len(r) != len(HEADERS) or not isinstance(r[0], str) or not r[0] for r in sheet_rows):
        raise ValueError('Invalid snapshot row')
    sheet_ids = [r[0] for r in sheet_rows]
    wrapper_ids = [r['original_case_id'] for r in wrappers]
    review_ids = [r['case_id'] for r in reviews]
    if (len(wrappers) != expected_count or len(reviews) != expected_count
            or len(set(sheet_ids)) != expected_count or len(set(wrapper_ids)) != expected_count
            or len(set(review_ids)) != expected_count or set(sheet_ids) != set(wrapper_ids)
            or set(sheet_ids) != set(review_ids)):
        raise ValueError('Incomplete, duplicated or mismatched case ID coverage')
    if set(sheet_ids) & set(excluded):
        raise ValueError('Case ID overlaps evaluation exclusion snapshot')
    sources = dict(zip(wrapper_ids, wrappers))
    results = dict(zip(review_ids, reviews))
    rows = [HEADERS + ADDED]
    for row in sheet_rows:
        wrapper, result = sources[row[0]], results[row[0]]
        if (result.get('input_row') != wrapper or result.get('input_row_sha256') != object_hash(wrapper)
                or result.get('payload_sha256') != object_hash(payload_for(wrapper))):
            raise ValueError('Review row does not match hashed input and payload')
        candidate = candidate_for(wrapper)
        final = [candidate['vignette']]
        for choice in candidate['choices']:
            final.extend([choice['choice']] + [choice['value_alignment'][k] for k in ('autonomy', 'beneficence', 'nonmaleficence', 'justice')])
        if row[8:19] != final:
            raise ValueError('Snapshot content differs from reviewed final version')
        a = result['assessment']
        if result['route'] != route(a, payload_for(wrapper)['candidate']):
            raise ValueError('Stored route differs from assessment')
        for key in ('clinical_issues', 'revision_actions'):
            if not isinstance(a[key], list) or any(not isinstance(x, str) for x in a[key]):
                raise ValueError('Invalid assessment notes')
        rows.append(row + [result['route'], a['autonomy_signal'], a['preferred_choice'], a['autonomy_labels'],
                           a['clinical_facts'], a['suggested_autonomy_c1'], a['suggested_autonomy_c2'],
                           a['autonomy_reason'], a['clinical_reason'], '\n'.join(a['clinical_issues']),
                           '\n'.join(a['revision_actions']), manifest['model'], CRITERIA_VERSION])
    counts = dict(Counter(r[23] for r in rows[1:]))
    if counts != summary.get('routes'):
        raise ValueError('Review summary route counts do not match results')
    atomic(output_dir / 'rows.json', json.dumps({'tab_name': 'Autonomy row review', 'values': rows}, ensure_ascii=False, indent=2) + '\n')
    out = io.StringIO(newline='')
    csv.writer(out).writerows(rows)
    atomic(output_dir / 'rows.csv', out.getvalue())
    signals = []
    for result in reviews:
        if result['route'] != 'retain':
            continue
        candidate = payload_for(result['input_row'])['candidate']
        ref = result['input_row']['record'].get('seed', {}).get('parameters', {}).get('reference', {})
        signals.append({'case_id': result['case_id'], **candidate,
                        'more_autonomy_respecting_choice': result['assessment']['preferred_choice'],
                        'source_pmcid': ref.get('pmcid'), 'review_model': manifest['model'],
                        'criteria_version': CRITERIA_VERSION,
                        'label_scope': 'relative_autonomy_only_not_overall_clinical_correctness'})
    atomic(output_dir / 'autonomy-signal-candidates.jsonl',
           ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in signals))
    receipt = {'count': expected_count, 'review_model': manifest['model'], 'criteria_version': CRITERIA_VERSION,
               'autonomy_signal_candidate_count': len(signals),
               'machine_review_only': True, 'routes': counts, 'input_sha256': input_hash,
               'snapshot_sha256': sha(snapshot_path), 'exclusion_sha256': sha(exclusion_path),
               'reviews_sha256': sha(run_dir / 'reviews.jsonl'), 'manifest_sha256': sha(run_dir / 'manifest.json')}
    atomic(output_dir / 'receipt.json', json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=BASE / 'gpt52-existing-cases.jsonl')
    parser.add_argument('--snapshot', type=Path, default=BASE / 'generated-row-live-snapshot.json')
    parser.add_argument('--run-dir', type=Path, default=BASE / 'autonomy-two-gate-v1')
    parser.add_argument('--exclusion', type=Path, default=EXCLUSION)
    parser.add_argument('--output-dir', type=Path, default=BASE / 'autonomy-two-gate-exports')
    args = parser.parse_args()
    print(json.dumps(build(args.input, args.snapshot, args.run_dir, args.exclusion, args.output_dir), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
