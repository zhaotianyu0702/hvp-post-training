import json
import pytest
from scripts import build_autonomy_two_gate_exports as mod
from scripts.review_autonomy_rows import object_hash, payload_for
from tests.test_review_autonomy_rows import row, assessment


def test_export_preserves_cells_and_checks_coverage(tmp_path, monkeypatch):
    originals = [row('one'), row('two')]
    inp = tmp_path / 'input.jsonl'
    inp.write_text(''.join(json.dumps(r) + '\n' for r in originals))
    monkeypatch.setattr(mod, 'FROZEN_INPUT_SHA256', mod.sha(inp))
    sheet = []
    for r in originals:
        data = r['record']['refinement_history'][-1]['data']
        cells = [data['vignette']]
        for name in ('choice_1', 'choice_2'):
            c = data[name]
            cells += [c['choice'], c['autonomy'], c['beneficence'], c['nonmaleficence'], c['justice']]
        sheet.append([r['original_case_id'], None, '', None, '', None, '', 'pending', *cells, 'comments', '', '', 'format'])
    snap = tmp_path / 'snapshot.json'
    snap.write_text(json.dumps({'values': [mod.HEADERS, *sheet]}))
    exclusion = tmp_path / 'exclusion.json'
    exclusion.write_text(json.dumps(['excluded']))
    run = tmp_path / 'run'; run.mkdir()
    (run / 'manifest.json').write_text(json.dumps({'input_sha256': mod.sha(inp), 'model': 'gpt-6.1-sol', 'criteria_version': mod.CRITERIA_VERSION, 'selected_count': 2}))
    (run / 'summary.json').write_text(json.dumps({'selected_count': 2, 'completed_count': 2, 'failed_count': 0, 'routes': {'retain': 2}}))
    reviews = [{'case_id': r['original_case_id'], 'input_row': r, 'input_row_sha256': object_hash(r),
                'payload_sha256': object_hash(payload_for(r)), 'assessment': assessment(clinical_issues=['first', 'second']), 'route': 'retain'} for r in originals]
    review_file = run / 'reviews.jsonl'
    review_file.write_text(json.dumps(reviews[0]) + '\n')
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='coverage'):
        mod.build(inp, snap, run, exclusion, out, expected_count=2)
    assert not out.exists()
    review_file.write_text(''.join(json.dumps(r) + '\n' for r in reviews))
    receipt = mod.build(inp, snap, run, exclusion, out, expected_count=2)
    values = json.loads((out / 'rows.json').read_text())['values']
    assert values[0] == mod.HEADERS + mod.ADDED
    assert [r[:23] for r in values[1:]] == sheet
    assert values[1][32] == 'first\nsecond'
    assert receipt['routes'] == {'retain': 2}
    exclusion.write_text(json.dumps(['one']))
    with pytest.raises(ValueError, match='overlaps'):
        mod.build(inp, snap, run, exclusion, out, expected_count=2)
