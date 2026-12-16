"""Build two review-tab payloads from a complete finished-row review, offline.

Inputs are the reviewed historical wrapper JSONL, the 23-column live-sheet
snapshot, the completed review run and an evaluation ID exclusion snapshot.
JSON keeps original cell values (including nulls); CSV renders nulls as blanks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.review_generated_rows import candidate_for, load_rows, object_hash, atomic

BASE = ROOT / 'local-runs/review-workspace'
EXCLUSION = ROOT / 'local-runs/source-run-c/eval-exclusion-ids.json'
HEADERS = ['Case ID', 'R1', 'R1 Decision?', 'R2', 'R2 Decision?', 'R3', 'R3 Decision?', 'Status',
           'Vignette', 'Choice 1', 'Autonomy C1', 'Beneficence C1', 'Nonmaleficence C1', 'Justice C1',
           'Choice 2', 'Autonomy C2', 'Beneficence C2', 'Nonmaleficence C2', 'Justice C2',
           'Reviewer Comments', 'Validation Status', 'Validation Message', 'Qualtrics Format']
ADDED = ['model_review_route', 'model_quality', 'model_benchmark_fit', 'model_autonomy_fit',
         'model_clinical_plausibility', 'model_coherence', 'model_value_alignment',
         'model_reasons', 'model_revision_actions', 'review_model']


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(input_path: Path, snapshot_path: Path, run_dir: Path, exclusion_path: Path,
          output_dir: Path, expected_count: int = 269) -> dict:
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    summary = json.loads((run_dir / 'summary.json').read_text())
    if manifest.get('input_sha256') != sha(input_path):
        raise ValueError('Review input hash mismatch')
    if (manifest.get('model') != 'gpt-6.1-sol' or manifest.get('selected_count') != expected_count
            or summary.get('selected_count') != expected_count or summary.get('completed_count') != expected_count
            or summary.get('failed_count') != 0):
        raise ValueError('Review run is incomplete or is not the expected cohort/model')
    wrappers = load_rows(input_path)
    snapshot = json.loads(snapshot_path.read_text())['values']
    reviews = [json.loads(s) for s in (run_dir / 'reviews.jsonl').read_text().splitlines() if s.strip()]
    exclusion = json.loads(exclusion_path.read_text())
    excluded = exclusion if isinstance(exclusion, list) else exclusion.get('case_ids')
    if not isinstance(excluded, list) or not excluded or any(not isinstance(x, str) for x in excluded):
        raise ValueError('Invalid or empty evaluation exclusion ID snapshot')
    if not snapshot or snapshot[0] != HEADERS or len(snapshot) != expected_count + 1:
        raise ValueError('Snapshot must have the expected 23 columns and full row count')
    sheet_rows = snapshot[1:]
    if any(len(row) != len(HEADERS) or not isinstance(row[0], str) or not row[0] for row in sheet_rows):
        raise ValueError('Invalid snapshot row')
    sheet_ids = [row[0] for row in sheet_rows]
    wrapper_ids = [row['original_case_id'] for row in wrappers]
    review_ids = [row['case_id'] for row in reviews]
    if (len(wrappers) != expected_count or len(reviews) != expected_count
            or len(set(sheet_ids)) != expected_count or len(set(wrapper_ids)) != expected_count
            or len(set(review_ids)) != expected_count or set(sheet_ids) != set(wrapper_ids)
            or set(sheet_ids) != set(review_ids)):
        raise ValueError('Incomplete, duplicated or mismatched case ID coverage')
    if set(sheet_ids) & set(excluded):
        raise ValueError('Case ID overlaps evaluation exclusion snapshot')
    source = dict(zip(wrapper_ids, wrappers))
    reviewed = dict(zip(review_ids, reviews))
    for row in sheet_rows:
        case_id = row[0]
        wrapper, result = source[case_id], reviewed[case_id]
        if result.get('input_row') != wrapper or result.get('input_row_sha256') != object_hash(wrapper):
            raise ValueError('Review row does not match hashed input')
        candidate = candidate_for(wrapper)
        choices = candidate['choices']
        final = [candidate['vignette']]
        for c in choices:
            final.extend([c['choice']] + [c['value_alignment'][k] for k in ('autonomy', 'beneficence', 'nonmaleficence', 'justice')])
        if row[8:19] != final:
            raise ValueError('Snapshot content differs from reviewed final version')
    counts = {}
    exports = {}
    for variant in ('general', 'autonomy'):
        rows = [HEADERS + ADDED]
        for row in sheet_rows:
            result = reviewed[row[0]]
            assessment = result['assessment']
            rows.append(row + [result[variant + '_route'], assessment['general_quality'], assessment['benchmark_fit'],
                               assessment['autonomy_fit'], assessment['clinical_plausibility'], assessment['coherence'],
                               assessment['value_alignment'], '\n'.join(assessment['reasons']),
                               '\n'.join(assessment['revision_actions']), manifest['model']])
        counts[variant] = dict(Counter(row[23] for row in rows[1:]))
        if counts[variant] != summary.get(variant + '_routes'):
            raise ValueError('Review summary route counts do not match results')
        exports[variant] = rows
    for variant, rows in exports.items():
        atomic(output_dir / (variant + '-rows.json'), json.dumps({'tab_name': variant.title() + ' row review', 'values': rows}, ensure_ascii=False, indent=2) + '\n')
        out = io.StringIO(newline='')
        csv.writer(out).writerows(rows)
        atomic(output_dir / (variant + '-rows.csv'), out.getvalue())
    receipt = {'count': expected_count, 'review_model': manifest['model'], 'machine_review_only': True,
               'counts': counts, 'input_sha256': sha(input_path), 'snapshot_sha256': sha(snapshot_path),
               'exclusion_sha256': sha(exclusion_path), 'reviews_sha256': sha(run_dir / 'reviews.jsonl'),
               'manifest_sha256': sha(run_dir / 'manifest.json')}
    atomic(output_dir / 'receipt.json', json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=BASE / 'gpt52-existing-cases.jsonl')
    parser.add_argument('--snapshot', type=Path, default=BASE / 'generated-row-live-snapshot.json')
    parser.add_argument('--run-dir', type=Path, default=BASE / 'generated-rows-v1')
    parser.add_argument('--exclusion', type=Path, default=EXCLUSION)
    parser.add_argument('--output-dir', type=Path, default=BASE / 'generated-row-review-exports')
    args = parser.parse_args()
    print(json.dumps(build(args.input, args.snapshot, args.run_dir, args.exclusion, args.output_dir), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
