import json
import shutil
from pathlib import Path

import pytest
from scripts import build_autonomy_ab_exports as mod


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """Create synthetic B assessments for the actual frozen A, with no model calls."""
    base = mod.BASE
    a = tmp_path / 'a'; exports = tmp_path / 'a_exports'; b = tmp_path / 'b'
    a.mkdir(); exports.mkdir()
    source = tmp_path / 'source'; source.mkdir()
    for name in ('manifest.json', 'summary.json', 'reviews.jsonl'):
        shutil.copyfile(mod.AB_BASE / 'autonomy-a-v2' / name, a / name)
        shutil.copyfile(base / 'autonomy-two-gate-v1' / name, source / name)
    monkeypatch.setattr(mod, 'SOURCE_A', source)
    for name in ('receipt.json', 'autonomy-signal-candidates.jsonl'):
        shutil.copyfile(base / 'autonomy-two-gate-exports' / name, exports / name)
    inp = tmp_path / 'input.jsonl'; shutil.copyfile(base / 'gpt52-existing-cases.jsonl', inp)
    snap = tmp_path / 'snapshot.json'; shutil.copyfile(base / 'generated-row-live-snapshot.json', snap)
    excl = tmp_path / 'exclusion.json'; shutil.copyfile(mod.EXCLUSION, excl)
    b.mkdir()
    original = mod.read_lines(a / 'reviews.jsonl')
    output = []
    changed = False
    for r in original:
        eligible = r['route'] == 'retain'
        q = None
        if eligible:
            q = {'case_id': r['case_id'], 'clinical_facts': 'no_error_detected', 'clinical_plausibility': 'plausible',
                 'case_consistency': 'consistent', 'choice_feasibility': 'feasible', 'value_labels': 'supported',
                 'issues': [], 'summary': 'Synthetic test assessment'}
            if not changed and not r['autonomy_labels_need_correction'] and r['assessment']['clinical_facts'] != 'error_detected':
                q['value_labels'] = 'needs_correction'
                q['issues'] = [{'category': 'value_label', 'severity': 'material', 'claim': 'Example',
                                'evidence': ['Example evidence'], 'revision': 'Review label'}]
                changed = True
        output.append({'case_id': r['case_id'], 'input_row_sha256': r['input_row_sha256'], 'input_row': r['input_row'],
                       'autonomy_route': r['route'], 'autonomy_assessment': r['assessment'], 'quality_assessment': q,
                       'route': ('repair' if q and (q['issues'] or r['autonomy_labels_need_correction'] or r['assessment']['clinical_facts'] == 'error_detected') else r['route']),
                       **{k: r[k] for k in ('canonical_autonomy_tags', 'autonomy_labels_need_correction', 'original_route', 'source_review_provenance')},
                       'additional_review': 'complete' if eligible else 'not_eligible_under_a'})
    (b / 'reviews.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in output))
    (b / 'manifest.json').write_text(json.dumps({'input_sha256': mod.sha(inp), 'a_manifest_sha256': mod.sha(a / 'manifest.json'),
        'a_reviews_sha256': mod.sha(a / 'reviews.jsonl'), 'input_count': 269, 'eligible_count': 194,
        'model': 'gpt-6.1-sol', 'criteria_version': 'autonomy_quality_b_v1'}))
    (b / 'summary.json').write_text(json.dumps({'eligible_count': 194, 'completed_quality_count': 194,
                                                'pending_quality_count': 0, 'failed_count': 0}))
    return inp, snap, a, exports, b, excl, tmp_path / 'out'


def run(bundle):
    return mod.build(*bundle)


def test_frozen_output_and_raw_subset(bundle):
    inp, snap, a, exports, b, excl, out = bundle
    before = {p: mod.sha(p) for folder in (a, exports) for p in folder.iterdir() if p.is_file()}
    comparison = run(bundle)
    assert (comparison['a_retained'], comparison['b_retained'], comparison['a_only'], comparison['b_only']) == (194, 172, 22, 0)
    source_lines = (out / 'a-signal-candidates.jsonl').read_text().splitlines()
    assert set((out / 'b-signal-candidates.jsonl').read_text().splitlines()) <= set(source_lines)
    original = json.loads(snap.read_text())['values']
    rows = json.loads((out / 'b-rows.json').read_text())['values']
    assert len(rows[0]) == 35
    a_rows = json.loads((out / 'a-rows.json').read_text())
    assert a_rows['tab_name'] == 'Autonomy A only' and len(a_rows['values'][0]) == 37
    assert {r[0]: r[:23] for r in a_rows['values'][1:]} == {r[0]: r for r in original[1:]}
    b_index = {r['case_id']: r for r in mod.read_lines(b / 'reviews.jsonl')}
    clinical = next(r for r in b_index.values() if r['autonomy_route'] == 'retain' and not r['autonomy_labels_need_correction'] and r['autonomy_assessment']['clinical_facts'] == 'error_detected')
    assert clinical['route'] == 'repair' and clinical['quality_assessment']['clinical_facts'] == 'no_error_detected'
    sheet_clinical = next(row for row in rows[1:] if row[0] == clinical['case_id'])
    assert 'Inherited A clinical flag' in sheet_clinical[31] and 'not necessarily confirm' in sheet_clinical[31]
    assert 'Inherited A clinical flag' in sheet_clinical[32]
    label = next(r for r in b_index.values() if r['autonomy_route'] == 'retain' and r['autonomy_labels_need_correction'])
    sheet_label = next(row for row in rows[1:] if row[0] == label['case_id'])
    assert 'Original autonomy tags' in sheet_label[31] and 'canonical training tags' in sheet_label[31]
    assert 'not a new B finding' in sheet_label[31] and 'Inherited A label flag' in sheet_label[32]
    assert comparison['inherited_a_forced_repair_count'] == 21
    assert {r[0]: r[:23] for r in rows[1:]} == {r[0]: r for r in original[1:]}
    assert any('Example evidence' in row[31] and 'Review label' in row[32] for row in rows[1:])
    assert all(mod.sha(p) == h for p, h in before.items())
    assert all(r['source_pmcid'] == r['split_group_id'] for r in json.loads((out / 'source-family-map.json').read_text()))


def test_rejects_incomplete_and_mutated_inputs(bundle):
    *_, b, excl, out = bundle
    records = mod.read_lines(b / 'reviews.jsonl')
    (b / 'reviews.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in records[:-1]))
    with pytest.raises(ValueError, match='coverage'):
        run(bundle)
    records[0]['input_row']['record']['case_id'] = 'altered'
    (b / 'reviews.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in records))
    with pytest.raises(ValueError, match='input or A assessment'):
        run(bundle)
    assert not out.exists()


def test_exclusion_overlap_even_with_valid_frozen_hash(bundle):
    inp, snap, a, exports, b, excl, out = bundle
    case_id = next(iter(mod.read_lines(inp)))['original_case_id']
    excl.write_text(json.dumps([case_id]))
    receipt = json.loads((exports / 'receipt.json').read_text())
    receipt['exclusion_sha256'] = mod.sha(excl)
    (exports / 'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='overlaps'):
        run(bundle)
    assert not out.exists()


def test_rejects_b_promoting_nonretained_and_frozen_hash_change(bundle):
    inp, snap, a, exports, b, excl, out = bundle
    records = mod.read_lines(b / 'reviews.jsonl')
    nonretained = next(r for r in records if r['autonomy_route'] != 'retain')
    nonretained['route'] = 'retain'
    (b / 'reviews.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in records))
    with pytest.raises(ValueError, match='non-retained'):
        run(bundle)
    with (mod.SOURCE_A / 'reviews.jsonl').open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError, match='frozen reviews hash mismatch'):
        run(bundle)
    assert not out.exists()


def test_english_note_map_preserves_sources_and_raw_data(bundle, tmp_path):
    inp, snap, a, exports, b, excl, out = bundle
    records = mod.read_lines(b / 'reviews.jsonl')
    issue = next(r['quality_assessment']['issues'][0] for r in records if r['quality_assessment'] and r['quality_assessment']['issues'])
    issue.update(claim='test issue', evidence=['test evidence'], revision='test revision')
    (b / 'reviews.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in records))
    before = {p: mod.sha(p) for p in [inp, snap, *a.iterdir(), *b.iterdir()]}
    baseline = run(bundle)
    raw_a = json.loads((out / 'a-rows.json').read_text())['values']
    raw_b = json.loads((out / 'b-rows.json').read_text())['values']
    signals = (out / 'a-signal-candidates.jsonl').read_bytes()
    translations = {}
    for rows, indices in ((raw_a, (30, 31, 32, 33)), (raw_b, (31, 32))):
        for row in rows[1:]:
            for index in indices:
                value = row[index]
                if mod.HAN.search(value):
                    translations[value] = 'Translated review note'
    mapping = tmp_path / 'notes.json'
    mapping.write_text(json.dumps([{'source': k, 'english': v} for k, v in translations.items()], ensure_ascii=False))
    translated = mod.build(*bundle, english_note_map=mapping)
    a_rows = json.loads((out / 'a-rows.json').read_text())['values']
    b_rows = json.loads((out / 'b-rows.json').read_text())['values']
    assert baseline == translated
    assert [r[:23] for r in a_rows] == [r[:23] for r in raw_a]
    assert [r[:23] for r in b_rows] == [r[:23] for r in raw_b]
    assert all(not mod.HAN.search(str(r[i])) for r in a_rows[1:] for i in (30, 31, 32, 33))
    assert all(not mod.HAN.search(str(r[i])) for r in b_rows[1:] for i in (31, 32))
    assert any('Translated review note' in r[31] and 'Translated review note' in r[32] for r in b_rows[1:])
    assert (out / 'a-signal-candidates.jsonl').read_bytes() == signals
    assert all(mod.sha(p) == h for p, h in before.items())
    mapping.write_text('{}')
    with pytest.raises(ValueError, match='Missing English translation'):
        mod.build(*bundle, english_note_map=mapping)
    mapping.write_text(json.dumps({'test': 'text'}))
    with pytest.raises(ValueError, match='without Han'):
        mod.build(*bundle, english_note_map=mapping)
