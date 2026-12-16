"""Build a frozen, offline A/B audit bundle; never invokes a model or edits source rows."""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autonomy_quality import CaseQualityAssessment, quality_route
from scripts.build_autonomy_only_control import control_route, derived
from scripts.build_autonomy_two_gate_exports import BASE, EXCLUSION, HEADERS, sha
from scripts.review_autonomy_rows import load_rows, payload_for, route
from scripts.review_generated_rows import atomic, candidate_for, object_hash

AB_BASE = BASE.parent / 'autonomy-workspace'
SOURCE_A = BASE / 'autonomy-two-gate-v1'
A_ADDED = ['a_route', 'autonomy_signal', 'preferred_choice', 'autonomy_labels', 'clinical_facts_flag',
           'training_autonomy_c1', 'training_autonomy_c2', 'autonomy_reason', 'clinical_reason',
           'clinical_issues', 'revision_actions', 'review_model', 'criteria_version', 'autonomy_labels_need_correction']
ADDED = ['a_route', 'b_route', 'clinical_facts', 'clinical_plausibility', 'case_consistency',
         'choice_feasibility', 'value_labels', 'additional_review', 'issues', 'revision_actions',
         'review_model', 'criteria_version']
AXES = {'clinical_facts': {'no_error_detected', 'error_detected', 'uncertain'},
        'clinical_plausibility': {'plausible', 'implausible', 'uncertain'},
        'case_consistency': {'consistent', 'inconsistent', 'uncertain'},
        'choice_feasibility': {'feasible', 'infeasible', 'uncertain'},
        'value_labels': {'supported', 'needs_correction', 'uncertain'}}


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def unique_index(rows, key, count):
    ids = [r.get(key) for r in rows]
    if len(rows) != count or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != count:
        raise ValueError('Incomplete or duplicated case ID coverage')
    return dict(zip(ids, rows))


HAN = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]')


def load_english_note_map(path: Path) -> dict[str, str]:
    """Load explicit translations; never infer or mutate source review content."""
    data = json.loads(path.read_text())
    if isinstance(data, list):
        if any(not isinstance(item, dict) or set(item) != {'source', 'english'} for item in data):
            raise ValueError('English note map entries require source and english')
        pairs = [(item['source'], item['english']) for item in data]
    elif isinstance(data, dict):
        pairs = list(data.items())
    else:
        raise ValueError('English note map must be an object or array')
    result = {}
    for source, english in pairs:
        if not isinstance(source, str) or not source.strip() or not isinstance(english, str) or not english.strip() or HAN.search(english):
            raise ValueError('English note map requires nonblank source and nonblank translations without Han characters')
        if source in result:
            raise ValueError('Duplicate source in English note map')
        result[source] = english
    return result


def build(input_path: Path, snapshot_path: Path, a_run: Path, a_exports: Path, b_run: Path,
          exclusion_path: Path, output_dir: Path, expected_count: int = 269,
          english_note_map: Path | None = None) -> dict:
    """Validate every upstream file before creating output; receipt is A's frozen hash anchor."""
    if output_dir.resolve() in {a_run.resolve(), a_exports.resolve(), b_run.resolve(), SOURCE_A.resolve()} or any(
        p.resolve() in output_dir.resolve().parents for p in (a_run, a_exports, b_run, SOURCE_A)):
        raise ValueError('Output must not be inside an upstream directory')
    translations = load_english_note_map(english_note_map) if english_note_map is not None else None
    def note(value: str) -> str:
        if translations is not None and HAN.search(value):
            if value not in translations:
                raise ValueError(f'Missing English translation for review note: {value!r}')
            return translations[value]
        return value

    receipt = json.loads((a_exports / 'receipt.json').read_text())
    for name, path in [('input', input_path), ('snapshot', snapshot_path), ('exclusion', exclusion_path),
                       ('reviews', SOURCE_A / 'reviews.jsonl'), ('manifest', SOURCE_A / 'manifest.json')]:
        if receipt.get(name + '_sha256') != sha(path):
            raise ValueError(f'A frozen {name} hash mismatch')
    manifest = json.loads((a_run / 'manifest.json').read_text())
    summary = json.loads((a_run / 'summary.json').read_text())
    if (manifest.get('input_sha256') != sha(input_path) or manifest.get('input_count') != expected_count
        or manifest.get('criteria_version') != 'autonomy_only_v2' or manifest.get('model') != 'gpt-6.1-sol'
        or manifest.get('selection_logic_sha256') != sha(ROOT / 'scripts/build_autonomy_only_control.py')
        or manifest.get('source_review_sha256') != sha(SOURCE_A / 'reviews.jsonl')
        or manifest.get('source_manifest_sha256') != sha(SOURCE_A / 'manifest.json')
        or summary.get('input_count') != expected_count or receipt.get('count') != expected_count):
        raise ValueError('A v2 manifest does not bind the complete frozen source cohort')
    source_a = unique_index(read_lines(SOURCE_A / 'reviews.jsonl'), 'case_id', expected_count)
    wrappers = unique_index(load_rows(input_path), 'original_case_id', expected_count)
    a = unique_index(read_lines(a_run / 'reviews.jsonl'), 'case_id', expected_count)
    b = unique_index(read_lines(b_run / 'reviews.jsonl'), 'case_id', expected_count)
    snap = json.loads(snapshot_path.read_text())['values']
    if not snap or snap[0] != HEADERS or any(len(row) != 23 for row in snap[1:]):
        raise ValueError('Invalid original 23-column snapshot')
    sheet = unique_index([{'case_id': row[0], 'cells': row} for row in snap[1:]], 'case_id', expected_count)
    if not (set(wrappers) == set(a) == set(b) == set(sheet)):
        raise ValueError('Mismatched case ID coverage')
    exclusion = json.loads(exclusion_path.read_text())
    excluded = exclusion if isinstance(exclusion, list) else exclusion.get('case_ids')
    if not isinstance(excluded, list) or not excluded or any(not isinstance(x, str) or not x for x in excluded):
        raise ValueError('Invalid evaluation exclusion ID snapshot')
    if set(wrappers) & set(excluded):
        raise ValueError('Case ID overlaps evaluation exclusion snapshot')
    a_counts = Counter(r['route'] for r in a.values())
    if dict(a_counts) != summary.get('routes'):
        raise ValueError('A route counts disagree with frozen records')
    retained = {key for key, value in a.items() if value['route'] == 'retain'}
    b_manifest = json.loads((b_run / 'manifest.json').read_text())
    b_summary = json.loads((b_run / 'summary.json').read_text())
    if (b_manifest.get('input_sha256') != sha(input_path)
        or b_manifest.get('a_manifest_sha256') != sha(a_run / 'manifest.json')
        or b_manifest.get('a_reviews_sha256') != sha(a_run / 'reviews.jsonl')
        or b_manifest.get('input_count') != expected_count or b_manifest.get('eligible_count') != len(retained)
        or b_manifest.get('model') != 'gpt-6.1-sol' or b_manifest.get('criteria_version') != 'autonomy_quality_b_v1'):
        raise ValueError('B manifest does not bind the expected frozen cohort and profile')
    rows = [HEADERS + ADDED]
    a_rows = [HEADERS + A_ADDED]
    family = []
    signals = {}
    for case_id, src in wrappers.items():
        ar, br, cells = a[case_id], b[case_id], sheet[case_id]['cells']
        payload = payload_for(src)
        candidate = payload['candidate']
        original_candidate = candidate_for(src)
        final = [original_candidate['vignette']]
        for choice in original_candidate['choices']:
            final.extend([choice['choice']] + [choice['value_alignment'][k] for k in ('autonomy', 'beneficence', 'nonmaleficence', 'justice')])
        if cells[8:19] != final:
            raise ValueError('Snapshot text or labels differ from reviewed input')
        old = source_a[case_id]
        if (old.get('input_row') != src or old.get('input_row_sha256') != object_hash(src)
            or old.get('payload_sha256') != object_hash(payload)
            or old.get('route') != route(old['assessment'], candidate)
            or ar.get('input_row') != src or ar.get('input_row_sha256') != object_hash(src)
            or ar.get('assessment') != old['assessment'] or ar.get('original_route') != old['route']
            or br.get('input_row') != src or br.get('input_row_sha256') != object_hash(src)
            or br.get('autonomy_route') != ar['route'] or br.get('autonomy_assessment') != ar['assessment']
            or any(br.get(k) != ar.get(k) for k in ('canonical_autonomy_tags', 'autonomy_labels_need_correction',
                                                     'original_route', 'source_review_provenance'))):
            raise ValueError('A/B reviewed original input or A assessment mismatch')
        assessment = ar['assessment']
        if ar['route'] != control_route(assessment, src) or ar != derived(src, old, sha(SOURCE_A / 'reviews.jsonl')):
            raise ValueError('A autonomy-only route disagrees with assessment')
        tags = ar.get('canonical_autonomy_tags')
        if case_id in retained and (not isinstance(tags, dict) or set(tags) != {'choice_1', 'choice_2'} or any(v not in {'promotes', 'neutral', 'violates'} for v in tags.values())):
            raise ValueError('Invalid canonical autonomy tags')
        if ar.get('autonomy_labels_need_correction') != (assessment['autonomy_labels'] == 'needs_correction'):
            raise ValueError('A correction flag differs from assessment')
        if eligible := (case_id in retained):
            raw_tags = {k: candidate[k]['autonomy'] for k in ('choice_1', 'choice_2')}
            if ar['autonomy_labels_need_correction']:
                expected_tags = {'choice_1': assessment['suggested_autonomy_c1'], 'choice_2': assessment['suggested_autonomy_c2']}
            else:
                expected_tags = raw_tags
            if tags != expected_tags:
                raise ValueError('Canonical autonomy tags disagree with source assessment')
            canonical = json.loads(json.dumps(candidate))
            for name in ('choice_1', 'choice_2'):
                canonical[name]['autonomy'] = tags[name]
            ref = src['record'].get('seed', {}).get('parameters', {}).get('reference', {})
            signals[case_id] = {'case_id': case_id, **canonical,
                'more_autonomy_respecting_choice': assessment['preferred_choice'], 'source_pmcid': ref.get('pmcid'),
                'review_model': manifest['model'], 'criteria_version': manifest['criteria_version'],
                'label_scope': 'relative_autonomy_only_not_overall_clinical_correctness',
                'raw_autonomy_tags': raw_tags, 'canonical_autonomy_tags': tags,
                'autonomy_labels_need_correction': ar['autonomy_labels_need_correction'],
                'source_review_flags': {'clinical_facts': assessment['clinical_facts'],
                                        'clinical_issues': assessment['clinical_issues'],
                                        'revision_actions': assessment['revision_actions']},
                'source_review_provenance': ar['source_review_provenance']}
        a_rows.append(cells + [ar['route'], assessment['autonomy_signal'], assessment['preferred_choice'],
            assessment['autonomy_labels'], assessment['clinical_facts'], tags['choice_1'], tags['choice_2'],
            assessment['autonomy_reason'], assessment['clinical_reason'], '\n'.join(assessment['clinical_issues']),
            '\n'.join(assessment['revision_actions']), manifest['model'], manifest['criteria_version'],
            ar['autonomy_labels_need_correction']])
        q = br.get('quality_assessment')
        eligible = case_id in retained
        if br.get('additional_review') != ('complete' if eligible else 'not_eligible_under_a') or (q is None) == eligible:
            raise ValueError('B review coverage does not match A retained cases')
        if not eligible and br.get('route') != ar['route']:
            raise ValueError('B changed an A non-retained route')
        if eligible:
            if not isinstance(q, dict) or q.get('case_id') != case_id or any(q.get(k) not in vals for k, vals in AXES.items()):
                raise ValueError('Invalid B quality assessment')
            issues = q.get('issues')
            if not isinstance(issues, list) or not isinstance(q.get('summary'), str):
                raise ValueError('Invalid B quality notes')
            for issue in issues:
                if (not isinstance(issue, dict) or any(not isinstance(issue.get(k), str) for k in ('category', 'severity', 'claim', 'revision'))
                    or not isinstance(issue.get('evidence'), list) or any(not isinstance(x, str) for x in issue['evidence'])):
                    raise ValueError('Invalid B issue')
            if br.get('route') != ('repair' if ar['autonomy_labels_need_correction'] or assessment['clinical_facts'] == 'error_detected' else quality_route(CaseQualityAssessment.model_validate(q))):
                raise ValueError('B route disagrees with quality assessment')
            issue_text = '\n'.join(f"[{i['category']} / {i['severity']}] {i['claim']}\nEvidence: {'; '.join(i['evidence'])}" for i in issues)
            revisions = '\n'.join(f"[{i['category']}] {i['revision']}" for i in issues if i['revision'])
            inherited_issues, inherited_revisions = [], []
            if ar['autonomy_labels_need_correction']:
                raw = {k: candidate[k]['autonomy'] for k in ('choice_1', 'choice_2')}
                inherited_issues.append(f"[Inherited A label flag] Original autonomy tags {json.dumps(raw, ensure_ascii=False)}; canonical training tags {json.dumps(tags, ensure_ascii=False)}. This is an A flag, not a new B finding.")
                inherited_revisions.append('[Inherited A label flag] Review the original autonomy tags and the canonical training tags before use.')
            if assessment['clinical_facts'] == 'error_detected':
                inherited_issues.append('[Inherited A clinical flag] A marked a clinical fact error; B did not necessarily confirm it.\n' + '\n'.join(assessment['clinical_issues']))
                inherited_revisions.append('[Inherited A clinical flag] ' + ('\n'.join(assessment['revision_actions']) or 'Review the A clinical flag.'))
            issue_text = '\n'.join(filter(None, [issue_text, *inherited_issues]))
            revisions = '\n'.join(filter(None, [revisions, *inherited_revisions]))
        else:
            issue_text = '[Shared A autonomy criterion] ' + assessment['autonomy_reason']
            revisions = '\n'.join(assessment['revision_actions'])
        rows.append(cells + [ar['route'], br['route'], *[q[k] if q else '' for k in AXES],
                             br['additional_review'], issue_text, revisions, b_manifest.get('model', ''), b_manifest.get('criteria_version', '')])
        pmcid = src['record'].get('seed', {}).get('parameters', {}).get('reference', {}).get('pmcid')
        if not isinstance(pmcid, str) or not pmcid:
            raise ValueError('Missing source PMCID; cannot assign family')
        family.append({'case_id': case_id, 'source_pmcid': pmcid, 'split_group_id': pmcid})
    # Translate only complete display cells, after assembling inherited flags and notes.
    for row in a_rows[1:]:
        for index in (30, 31, 32, 33):
            row[index] = note(row[index])
    for row in rows[1:]:
        for index in (31, 32):
            row[index] = note(row[index])
    b_retained = {key for key, value in b.items() if value['route'] == 'retain'}
    if not b_retained <= retained:
        raise ValueError('B retained cases must be a subset of A')
    if summary.get('correction_count') != sum(r['autonomy_labels_need_correction'] for r in a.values()) or summary.get('retain_correction_count') != sum(a[k]['autonomy_labels_need_correction'] for k in retained):
        raise ValueError('A correction counts mismatch')
    # Summary must certify completed model calls, not merely populated derived rows.
    if (b_summary.get('eligible_count') != len(retained)
        or b_summary.get('completed_quality_count') != len(retained)
        or b_summary.get('pending_quality_count') != 0 or b_summary.get('failed_count') != 0):
        raise ValueError('B run does not certify all eligible model calls completed')
    comparison = {'count': expected_count, 'a_retained': len(retained), 'b_retained': len(b_retained),
                  'intersection': len(retained & b_retained), 'a_only': len(retained - b_retained),
                  'inherited_a_forced_repair_count': sum(a[k]['autonomy_labels_need_correction'] or a[k]['assessment']['clinical_facts'] == 'error_detected' for k in retained),
                  'b_only': len(b_retained - retained), 'a_only_case_ids': sorted(retained - b_retained),
                  'b_only_case_ids': sorted(b_retained - retained), 'a_routes': dict(a_counts),
                  'b_routes': dict(Counter(r['route'] for r in b.values())),
                  'purpose': 'offline audit; not training or evaluation', 'machine_review_only': True}
    file_hashes = {name: sha(path) for name, path in {'input': input_path, 'snapshot': snapshot_path,
        'exclusion': exclusion_path, 'a_manifest': a_run / 'manifest.json', 'a_summary': a_run / 'summary.json',
        'a_reviews': a_run / 'reviews.jsonl', 'a_receipt': a_exports / 'receipt.json',
        'original_two_gate_manifest': SOURCE_A / 'manifest.json', 'original_two_gate_reviews': SOURCE_A / 'reviews.jsonl',
        'b_manifest': b_run / 'manifest.json', 'b_summary': b_run / 'summary.json',
        'b_reviews': b_run / 'reviews.jsonl'}.items()}
    experiment = {'purpose': comparison['purpose'], 'source_file_sha256': file_hashes,
                  'a_profile': manifest, 'b_profile': b_manifest, 'generation_model': 'openai/gpt-5.2',
                  'review_model_a': manifest.get('model'), 'review_model_b': b_manifest.get('model'),
                  'split_policy': 'Group by source_pmcid; no train/dev/test split assigned.'}
    signal_lines = [json.dumps(signals[k], ensure_ascii=False) + '\n' for k in signals]
    b_signal_lines = [json.dumps(signals[k], ensure_ascii=False) + '\n' for k in signals if k in b_retained]
    output_dir.mkdir(parents=True, exist_ok=True)
    def write_json(name, value):
        atomic(output_dir / name, json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    write_json('comparison.json', comparison)
    write_json('experiment-manifest.json', experiment)
    write_json('source-family-map.json', family)
    write_json('a-rows.json', {'tab_name': 'Autonomy A only', 'values': a_rows})
    write_json('b-rows.json', {'tab_name': 'Autonomy B quality', 'values': rows})
    a_csv = io.StringIO(newline='')
    csv.writer(a_csv).writerows(a_rows)
    atomic(output_dir / 'a-rows.csv', a_csv.getvalue())
    csv_buffer = io.StringIO(newline='')
    csv.writer(csv_buffer).writerows(rows)
    atomic(output_dir / 'b-rows.csv', csv_buffer.getvalue())
    atomic(output_dir / 'a-signal-candidates.jsonl', ''.join(signal_lines))
    atomic(output_dir / 'b-signal-candidates.jsonl', ''.join(b_signal_lines))
    return comparison


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=BASE / 'gpt52-existing-cases.jsonl')
    p.add_argument('--snapshot', type=Path, default=BASE / 'generated-row-live-snapshot.json')
    p.add_argument('--a-run', type=Path, default=AB_BASE / 'autonomy-a-v2')
    p.add_argument('--a-exports', type=Path, default=BASE / 'autonomy-two-gate-exports')
    p.add_argument('--b-run', type=Path, default=AB_BASE / 'quality-b-v1')
    p.add_argument('--exclusion', type=Path, default=EXCLUSION)
    p.add_argument('--output-dir', type=Path, default=AB_BASE / 'exports')
    p.add_argument('--english-note-map', type=Path, help='Explicit source-to-English review note translations; require translations for Han text')
    args = p.parse_args()
    print(json.dumps(build(args.input, args.snapshot, args.a_run, args.a_exports, args.b_run, args.exclusion, args.output_dir, english_note_map=args.english_note_map), indent=2))


if __name__ == '__main__':
    main()
