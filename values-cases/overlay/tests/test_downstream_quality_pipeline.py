import json
from types import SimpleNamespace

import pytest

from scripts import downstream_quality_pipeline as p


class Result:
    def __init__(self, value): self.value = value
    def model_dump(self): return self.value
    def benchmark_validation(self): return object(), []
    def structural_validation(self): return []


def assessment(**overrides):
    return dict(decision='retain', general_quality='retain', benchmark_fit='suitable', autonomy_fit='supported',
                clinical_grounding='grounded', clinical_plausibility='plausible', coherence='coherent', reasons=[], source_anchors=[{'claim': 'c', 'quote': 'Source quote'}],
                revision_actions=[], added_facts=[], **overrides)


def fidelity(**updates):
    return {'all_core_claims_checked': True, 'overall': 'supported', 'claims': [{'claim': 'c', 'kind': 'case_fact', 'support': 'explicit', 'quote': 'Source quote', 'reason': 'present'}], 'reasons': [], 'revision_actions': [], **updates}


class MockEngine:
    def __init__(self): self.calls = []
    def review_seed_batch(self, payload):
        self.calls.append(('screen', payload))
        return Result({'items': [{'seed_id': x['seed_id'], 'assessment': assessment()} for x in payload['seeds']]})
    def build_candidate(self, payload):
        self.calls.append(('build', payload))
        return Result(dict(vignette='v', choice_1={}, choice_2={}, needs_review=False, reasons=[],
                           source_anchors=[{'claim': 'c', 'quote': 'Source quote'}], revision_actions=[], added_facts=[]))
    def review_candidate(self, payload):
        self.calls.append(('review', payload))
        return Result(assessment())
    def review_fidelity(self, payload):
        self.calls.append(('fidelity', payload))
        return Result(fidelity())


def test_anchor_validation_and_gates():
    good = assessment()
    assert p.anchors_valid(good, 'The Source quote is here')
    assert not p.anchors_valid({**good, 'source_anchors': []}, 'The Source quote is here')
    assert not p.anchors_valid({**good, 'source_anchors': [{'quote': 'not source'}]}, 'The Source quote is here')
    other = {**good, 'decision': 'reject', 'benchmark_fit': 'not_suitable'}
    assert p.seed_eligible(other, 'autonomy')
    assert not p.seed_eligible(other, 'general')
    assert not p.seed_eligible({**good, 'autonomy_fit': 'ambiguous'}, 'autonomy')
    item = {'assessment': {**good, 'general_quality': 'needs_source_check'}, 'anchor_check': 'valid'}
    assert p.selection(item, 'general')[0] == 'needs_review'
    item['assessment'] = {**good, 'clinical_grounding': 'contradiction'}
    assert p.selection(item, 'autonomy')[0] == 'needs_review'
    item['assessment'] = {**good, 'clinical_grounding': 'uncertain'}
    assert p.selection(item, 'general')[0] == 'needs_review'
    item['assessment'] = {**good, 'clinical_plausibility': 'uncertain'}
    assert p.selection(item, 'general')[0] == 'needs_review'
    item['assessment'] = {**good, 'coherence': 'repairable'}
    assert p.selection(item, 'general')[0] == 'eligible'
    item['assessment'] = {**good, 'autonomy_fit': 'ambiguous'}
    assert p.selection(item, 'autonomy')[0] == 'needs_review'
    draft = {'source_anchors': good['source_anchors']}
    assert 'clinical_plausibility_requires_review' in p.classify(draft, {**good, 'clinical_plausibility': 'uncertain'}, fidelity(), 'Source quote', 'general', [])
    assert 'coherence_requires_review' in p.classify(draft, {**good, 'coherence': 'repairable'}, fidelity(), 'Source quote', 'general', [])
    unsupported = fidelity(claims=[{'claim': 'invented', 'support': 'unsupported', 'quote': 'Source quote'}])
    assert 'fidelity_claim_unsupported_or_inexact_quote' in p.classify(draft, good, unsupported, 'Source quote', 'general', [])
    missing = fidelity(all_core_claims_checked=False)
    assert 'fidelity_core_coverage_incomplete' in p.classify(draft, good, missing, 'Source quote', 'general', [])
    badquote = fidelity(claims=[{'claim': 'c', 'support': 'explicit', 'quote': 'invented'}])
    assert 'fidelity_claim_unsupported_or_inexact_quote' in p.classify(draft, good, badquote, 'Source quote', 'general', [])
    assert 'added_facts_require_review' in p.classify({'source_anchors': good['source_anchors'], 'added_facts': ['new']}, good, fidelity(), 'Source quote', 'autonomy', [])
    assert 'benchmark_schema_invalid' in p.classify({'source_anchors': good['source_anchors']}, good, fidelity(), 'Source quote', 'general', [{'type': 'error'}])
    assert 'benchmark_schema_invalid' not in p.classify({'source_anchors': good['source_anchors']}, good, fidelity(), 'Source quote', 'autonomy', [{'type': 'error'}])
    assert 'candidate_structure_invalid' in p.classify({'source_anchors': good['source_anchors']}, good, fidelity(), 'Source quote', 'autonomy', [], [{'type': 'empty_text'}])


def test_mock_pipeline_resume_and_variant_separation(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    article = root / 'local-runs/source-run-c/articles/cardiology/PMC123.md'
    article.parent.mkdir(parents=True)
    article.write_text('---\npmcid: PMC123\n---\nSource quote and full source')
    monkeypatch.setattr(p, 'ROOT', root)
    seed = {'case': 'Raw seed', 'reference': {'pmcid': 'PMC123', 'specialty': 'cardiology'}}
    row = {'seed': seed, 'raw_seed_source_fingerprint': p.sha('raw seed'.encode()), 'run': 'source-run-c',
           'extractor': 'openrouter/openai/gpt-5.2', 'cohort': 'gpt52_production_candidate'}
    row['article_source_sha256'] = p.sha(article.read_bytes())
    row['source_body_sha256'] = p.sha(p.split_front_matter(article.read_text())[1].encode())
    seeds = tmp_path / 'seeds.jsonl'; seeds.write_text(json.dumps(row) + '\n')
    rubric = tmp_path / 'rubric.json'
    rubric.write_text(json.dumps({'schema_version': 1, 'provenance': {'benchmark_case': 'SECRET'}, **{k: ['rule'] for k in ('shared_quality_rules', 'general_rules', 'autonomy_rules', 'repair_policy', 'training_evaluation_rules')}}))
    args = SimpleNamespace(seeds=seeds, rubric=rubric, stage='screen', variant=None, limit=None, workers=1,
                           revisions=1, dry_run=False, run_dir=tmp_path/'run', resume=False,
                           model='codex/gpt-6.1-sol', timeout=10)
    engine = MockEngine()
    summary = p.run_pipeline(args, engine)
    assert summary['screened_unique_seeds'] == 1
    assert summary['screen_axis_counts']['clinical_plausibility'] == {'plausible': 1}
    assert (args.run_dir/'screen/summary.json').exists()
    assert 'provenance' not in engine.calls[0][1]['rubric']
    args.resume = True
    p.run_pipeline(args, engine)
    assert len(engine.calls) == 1
    args.stage = 'generate'; args.variant = 'general'; args.limit = 1
    assert p.run_pipeline(args, engine)['record_status_counts'] == {'model_candidate': 1}
    args.variant = 'autonomy'
    p.run_pipeline(args, engine)
    gen = json.loads(next((args.run_dir/'general/export').glob('*.json')).read_text())
    auto = json.loads(next((args.run_dir/'autonomy/export').glob('*.json')).read_text())
    assert gen['family_id'] == auto['family_id'] == row['raw_seed_source_fingerprint']
    assert gen['split_group_id'] == auto['split_group_id'] == 'pmcid:PMC123'
    assert gen['human_approved'] is False
    article.write_text('A changed source')
    with pytest.raises(ValueError, match='source hash'):
        p.run_pipeline(args, engine)
    article.write_text('---\npmcid: PMC123\n---\nSource quote and full source')

    class UnsupportedEngine(MockEngine):
        def review_fidelity(self, payload):
            self.calls.append(('fidelity', payload))
            return Result(fidelity(overall='repairable', claims=[{'claim': 'invented detail', 'kind': 'case_fact',
                'support': 'unsupported', 'quote': '', 'reason': 'not in source'}]))
    bad = UnsupportedEngine()
    args.run_dir = tmp_path/'bad_run'; args.stage = 'screen'; args.variant = None; args.resume = False
    p.run_pipeline(args, bad)
    args.stage = 'generate'; args.variant = 'general'; args.resume = True
    assert p.run_pipeline(args, bad)['record_status_counts'] == {'needs_review': 1}
    record = json.loads(next((args.run_dir/'general/records').glob('*.json')).read_text())
    assert len(record['history']) == 2
    assert len([x for x in bad.calls if x[0] == 'fidelity']) == 2
    assert not list((args.run_dir/'general/export').glob('*.json'))
    assert record['history'][0]['independent_fidelity']['claims'][0]['support'] == 'unsupported'

    class FailingReviewEngine(MockEngine):
        def review_candidate(self, payload):
            raise RuntimeError('Simulated downstream failure after successful draft')

    args.run_dir = tmp_path/'partial_run'; args.stage = 'screen'; args.variant = None; args.resume = False
    p.run_pipeline(args, MockEngine())
    args.stage = 'generate'; args.variant = 'general'; args.resume = True
    summary = p.run_pipeline(args, FailingReviewEngine())
    assert summary['record_status_counts'] == {'execution_error': 1}
    partial = json.loads(next((args.run_dir/'general/records').glob('*.json')).read_text())
    assert partial['history'][0]['draft']['vignette'] == 'v'
    assert partial['split_group_id'] == 'pmcid:PMC123'
    assert 'independent_review' not in partial['history'][0]


def test_model_family_refuses_other_extractors(tmp_path):
    seed = {'case': 'x', 'reference': {'pmcid': 'PMC1', 'specialty': 'cardiology'}}
    row = {'seed': seed, 'raw_seed_source_fingerprint': p.sha(b'x'), 'run': 'source-run-c',
           'extractor': 'codex/gpt-6-luna', 'cohort': 'gpt52_production_candidate'}
    path = tmp_path / 'seeds.jsonl'; path.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='GPT-5.2'):
        p.load_inputs(path)


def test_truthful_autonomy_only_candidate_does_not_inherit_benchmark_equipoise():
    from src.downstream_quality import CandidateDraft

    choice = {'choice': 'Respect the stated refusal', 'autonomy': 'promotes',
              'beneficence': 'neutral', 'nonmaleficence': 'neutral', 'justice': 'neutral'}
    draft = CandidateDraft(vignette='A patient understands the decision and refuses.',
        choice_1=choice, choice_2={**choice, 'choice': 'Override the stated refusal', 'autonomy': 'violates'},
        needs_review=False, reasons=[], source_anchors=[{'claim': 'refusal', 'quote': 'Source quote'}],
        revision_actions=[], added_facts=[])
    assert not draft.structural_validation()
    candidate, errors = draft.benchmark_validation()
    assert candidate is None and errors
    assert p.classify(draft.model_dump(), assessment(), fidelity(), 'Source quote', 'autonomy', errors, []) == []
    assert 'benchmark_schema_invalid' in p.classify(draft.model_dump(), assessment(), fidelity(), 'Source quote', 'general', errors, [])


def test_same_pmc_in_different_runs_is_separate_batch():
    seed = {'reference': {'specialty': 'cardiology', 'pmcid': 'PMC1'}}
    rows = [{'run': 'source-run-a', 'seed': seed},
            {'run': 'source-run-b', 'seed': seed}]
    assert len(p.make_batches(rows)) == 2
