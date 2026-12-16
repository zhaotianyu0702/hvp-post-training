import argparse
import csv
import json
from pathlib import Path

import pytest

from scripts import review_generated_rows as mod


def example(case_id='one'):
    choice = {'choice': 'Final option', 'autonomy': 'promotes', 'beneficence': 'neutral', 'nonmaleficence': 'neutral', 'justice': 'neutral'}
    return {'cohort': 'gpt52_production_candidate', 'extractor': 'openrouter/openai/gpt-5.2',
            'generator': 'openai/gpt-5.2', 'original_case_id': case_id,
            'record': {'case_id': case_id, 'model_name': 'openai/gpt-5.2', 'status': 'human rejected',
                       'seed': {'parameters': {'source_text': 'context', 'reference': {'benchmark_id': 'secret'}}},
                       'refinement_history': [{'data': {'vignette': 'old'}},
                           {'human_evaluation': {'comment': 'private'}, 'data': {'vignette': 'final', 'choice_1': choice, 'choice_2': choice}}]}}


def assessment(**kw):
    a = dict(general_quality='retain', benchmark_fit='suitable', autonomy_fit='supported',
             clinical_plausibility='plausible', coherence='coherent', value_alignment='supported', reasons=[], revision_actions=[])
    a.update(kw)
    return a


def test_final_payload_excludes_metadata():
    row = example()
    payload = mod.payload_for(row, {key: ['rule'] for key in mod.RULES})
    encoded = json.dumps(payload)
    assert payload['candidate']['vignette'] == 'final'
    assert payload['candidate']['choices'][0]['value_alignment']['autonomy'] == 'promotes'
    assert all(x not in encoded for x in ['human rejected', 'private', 'benchmark_id', 'secret', 'old'])
    assert payload['content_mode'] == 'synthetic_adaptation'


def test_cohort_and_route_guards(tmp_path):
    row = example(); row['record']['model_name'] = 'other'
    path = tmp_path / 'input.jsonl'; path.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='GPT-5.2'):
        mod.load_rows(path)
    assert mod.route(assessment(), 'general') == 'retain'
    assert mod.route(assessment(), 'autonomy') == 'retain'
    assert mod.route(assessment(autonomy_fit='ambiguous'), 'autonomy') == 'needs_review'
    assert mod.route(assessment(autonomy_fit='absent'), 'autonomy') == 'not_selected'
    assert mod.route(assessment(autonomy_fit='absent'), 'general') == 'retain'
    assert mod.route(assessment(general_quality='needs_source_check'), 'autonomy') == 'needs_review'
    autonomy_only = assessment(benchmark_fit='not_suitable', autonomy_fit='supported')
    assert mod.route(autonomy_only, 'general') == 'not_selected'
    assert mod.route(autonomy_only, 'autonomy') == 'retain'
    fixable = assessment(general_quality='repair', clinical_plausibility='contradiction')
    assert mod.route(fixable, 'general') == mod.route(fixable, 'autonomy') == 'repair'
    assert mod.route(assessment(clinical_plausibility='contradiction'), 'general') == 'needs_review'
    assert mod.route(assessment(value_alignment='wrong'), 'general') == 'needs_review'
    assert mod.route(assessment(general_quality='repair', value_alignment='wrong'), 'general') == 'repair'


def test_resume_preserves_completed_and_refuses_drift(tmp_path, monkeypatch):
    inp = tmp_path / 'input.jsonl'; inp.write_text('\n'.join(json.dumps(example(i)) for i in ('one', 'two')) + '\n')
    rub = tmp_path / 'rubric.json'; rub.write_text(json.dumps({key: ['rule'] for key in mod.RULES}))
    prompts = tmp_path / 'prompts'; prompts.mkdir()
    for name in ('generated_row_system.md', 'review_generated_row.md'):
        (prompts / name).write_text(name)
    monkeypatch.setattr(mod, 'PROMPTS', prompts)
    args = argparse.Namespace(input=inp, rubric=rub, run_dir=tmp_path / 'run', model='gpt-6.1-sol', workers=1, limit=None, dry_run=False, resume=False)
    class Engine:
        calls = 0
        def review_generated_row(self, payload):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError('failure')
            return assessment()
    engine = Engine()
    first = mod.run(args, engine)
    assert (first['completed_count'], first['failed_count']) == (1, 1)
    saved = json.loads((args.run_dir / 'reviews.jsonl').read_text())
    assert saved['input_row'] == example('one')
    with (args.run_dir / 'reviews.csv').open(newline='') as f:
        csv_row = next(csv.DictReader(f))
    assert csv_row['Vignette'] == 'final'
    assert csv_row['Choice1'] == 'Final option'
    assert csv_row['Choice1_autonomy'] == 'promotes'
    assert csv_row['Choice2_justice'] == 'neutral'
    args.resume = True
    second = mod.run(args, engine)
    assert (second['completed_count'], engine.calls) == (2, 3)
    rub.write_text(json.dumps({key: ['changed'] for key in mod.RULES}))
    with pytest.raises(ValueError, match='Resume refused'):
        mod.run(args, engine)
