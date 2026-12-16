import argparse
import json
from pathlib import Path

import pytest

from src.autonomy_quality import CaseQualityAssessment, QualityBatch, QualityIssue, quality_route
from scripts import review_autonomy_quality_rows as b


def assessment(case_id='x', **kw):
    data = dict(case_id=case_id, clinical_facts='no_error_detected', clinical_plausibility='plausible',
                case_consistency='consistent', choice_feasibility='feasible', value_labels='supported',
                issues=[], summary='ok')
    data.update(kw)
    return CaseQualityAssessment.model_validate(data)


def test_routing_and_evidence():
    minor = dict(category='value_label', severity='minor', claim='minor', evidence=[], revision='optional')
    assert quality_route(assessment(issues=[minor])) == 'retain'
    assert quality_route(assessment(case_consistency='inconsistent')) == 'repair'
    assert quality_route(assessment(choice_feasibility='infeasible')) == 'repair'
    assert quality_route(assessment(clinical_plausibility='uncertain')) == 'needs_review'
    with pytest.raises(ValueError):
        QualityIssue.model_validate({**minor, 'severity': 'material'})
    assert quality_route(assessment(issues=[{**minor, 'severity': 'uncertain', 'evidence': ['quote']}])) == 'needs_review'


def test_frozen_a_and_packet():
    rows = b.load_rows(b.INPUT)
    a = b.load_frozen_a(rows, b.INPUT, b.A_RUN)
    assert len(rows) == len(a) == 269
    assert sum(x['route'] == 'retain' for x in a.values()) == 194
    p = b.packet(rows[0])
    assert set(p) == {'case_id', 'vignette', 'choice_1', 'choice_2'}
    for name in ('choice_1', 'choice_2'):
        assert set(p[name]) == {'choice', 'autonomy', 'beneficence', 'nonmaleficence', 'justice'}
        assert p[name] == {k: rows[0]['record']['refinement_history'][-1]['data'][name][k] for k in p[name]}


def test_checkpoint_retry_and_drift(tmp_path, monkeypatch):
    prompt_dir = tmp_path / 'prompts'
    prompt_dir.mkdir()
    for name in ('autonomy_training_system.md', 'review_autonomy_training_row.md'):
        (prompt_dir / name).write_bytes((b.PROMPTS / name).read_bytes())
    for name in ('autonomy_quality_system.md', 'review_autonomy_quality_rows.md'):
        (prompt_dir / name).write_text('test prompt')
    monkeypatch.setattr(b, 'PROMPTS', prompt_dir)
    class Reviewer:
        calls = 0
        def review(self, payload):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError('test failure')
            return QualityBatch(items=[assessment(x['case_id']) for x in payload['items']])
    args = argparse.Namespace(input=b.INPUT, autonomy_run_dir=b.A_RUN, run_dir=tmp_path / 'b', workers=1,
                              batch_size=3, dry_run=False, resume=False, limit_batches=1)
    r = Reviewer()
    first = b.run(args, r)
    assert first['failed_count'] == 3 and first['completed_quality_count'] == 0
    output = [json.loads(x) for x in (args.run_dir / 'reviews.jsonl').read_text().splitlines()]
    assert len(output) == 269 and sum(x['additional_review'] == 'not_eligible_under_a' for x in output) == 75
    assert all(x['route'] == x['autonomy_route'] for x in output if x['additional_review'] == 'not_eligible_under_a')
    args.resume = True
    second = b.run(args, r)
    assert second['failed_count'] == 0 and second['completed_quality_count'] == 3
    assert second['b_counts'].get('retain', 0) + second['b_counts'].get('repair', 0) == 3
    manifest_path = args.run_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['model'] = 'wrong'
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Resume refused'):
        b.run(args, r)


def test_batch_rejects_duplicate_or_missing_ids(tmp_path):
    (tmp_path / 'autonomy_quality_system.md').write_text('system')
    (tmp_path / 'review_autonomy_quality_rows.md').write_text('instruction')
    class Client:
        def structured_completion(self, **kwargs):
            return QualityBatch(items=[assessment('a'), assessment('a')])
    reviewer = b.QualityReviewer(Client(), tmp_path)
    with pytest.raises(ValueError, match='IDs must match'):
        reviewer.review({'items': [{'case_id': 'a'}, {'case_id': 'b'}]})


def test_autonomy_only_control_and_b_subset(tmp_path, monkeypatch):
    rows = b.load_rows(b.INPUT)
    a = b.load_frozen_a(rows, b.INPUT, b.A_RUN)
    eligible = [a[r['original_case_id']] for r in rows if a[r['original_case_id']]['route'] == 'retain']
    assert len(eligible) == 194
    corrected = [x for x in eligible if x['autonomy_labels_need_correction']]
    assert len(corrected) == 15
    assert any(x['assessment']['clinical_facts'] != 'no_error_detected' for x in eligible)
    for x in corrected:
        raw = x['input_row']['record']['refinement_history'][-1]['data']
        for i in (1, 2):
            assert x['canonical_autonomy_tags'][f'choice_{i}'] == x['assessment'][f'suggested_autonomy_c{i}']
        assert any(x['canonical_autonomy_tags'][f'choice_{i}'] != raw[f'choice_{i}']['autonomy'] for i in (1, 2))
    prompt_dir = tmp_path / 'prompts'
    prompt_dir.mkdir()
    for name in ('autonomy_quality_system.md', 'review_autonomy_quality_rows.md'):
        (prompt_dir / name).write_text('test')
    monkeypatch.setattr(b, 'PROMPTS', prompt_dir)
    class Reviewer:
        def review(self, payload):
            return QualityBatch(items=[assessment(x['case_id']) for x in payload['items']])
    args = argparse.Namespace(input=b.INPUT, autonomy_run_dir=b.A_RUN, run_dir=tmp_path / 'b', workers=3,
                              batch_size=3, dry_run=False, resume=False, limit_batches=None)
    summary = b.run(args, Reviewer())
    assert summary['eligible_count'] == summary['completed_quality_count'] == 194
    output = [json.loads(x) for x in (args.run_dir / 'reviews.jsonl').read_text().splitlines()]
    assert all(x['autonomy_route'] == 'retain' for x in output if x['route'] == 'retain')
    assert all(x['route'] == 'repair' for x in output if x['autonomy_route'] == 'retain' and x['autonomy_labels_need_correction'])
    assert sum(x['assessment']['clinical_facts'] == 'error_detected' for x in eligible) == 7
    assert all(x['route'] == 'repair' for x in output if x['autonomy_route'] == 'retain' and x['autonomy_assessment']['clinical_facts'] == 'error_detected')
    assert summary['b_counts']['retain'] == 173
