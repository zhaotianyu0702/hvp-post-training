import argparse
import json
from pathlib import Path

import pytest

from scripts import review_autonomy_rows as review


def row(case_id='one'):
    labels = {'autonomy': 'promotes', 'beneficence': 'violates', 'nonmaleficence': 'neutral', 'justice': 'violates'}
    other = dict(labels, autonomy='violates')
    data = {'vignette': 'A case', 'choice_1': {'choice': 'Ask', **labels}, 'choice_2': {'choice': 'Override', **other}}
    return {'cohort': 'gpt52_production_candidate', 'generator': 'openai/gpt-5.2', 'extractor': 'openrouter/openai/gpt-5.2', 'original_case_id': case_id,
            'human_label': 'secret', 'record': {'case_id': case_id, 'model_name': 'openai/gpt-5.2', 'seed': {'secret': 'hidden'}, 'refinement_history': [{'data': data}]}}


def assessment(**changes):
    result = {'autonomy_signal': 'supported', 'preferred_choice': 'choice_1', 'autonomy_labels': 'supported',
              'suggested_autonomy_c1': 'promotes', 'suggested_autonomy_c2': 'violates', 'clinical_facts': 'no_error_detected',
              'autonomy_reason': 'Differing choices', 'clinical_reason': 'No error', 'clinical_issues': [], 'revision_actions': []}
    result.update(changes)
    return result


def test_payload_whitelists_final_autonomy_only(tmp_path):
    payload = review.payload_for(row())
    assert payload == {'variant': 'autonomy', 'content_mode': 'synthetic_adaptation', 'candidate': {'vignette': 'A case', 'choice_1': {'choice': 'Ask', 'autonomy': 'promotes'}, 'choice_2': {'choice': 'Override', 'autonomy': 'violates'}}}
    assert review.route(assessment(), payload['candidate']) == 'retain'
    stripped = row()
    for choice in ('choice_1', 'choice_2'):
        data = stripped['record']['refinement_history'][-1]['data'][choice]
        for key in ('beneficence', 'nonmaleficence', 'justice'):
            del data[key]
    assert review.payload_for(stripped) == payload
    path = tmp_path / 'stripped.jsonl'
    path.write_text(json.dumps(stripped) + '\n')
    assert review.load_rows(path) == [stripped]


def test_routes():
    candidate = review.payload_for(row())['candidate']
    assert review.route(assessment(clinical_facts='error_detected'), candidate) == 'repair'
    assert review.route(assessment(clinical_facts='uncertain'), candidate) == 'needs_review'
    assert review.route(assessment(autonomy_signal='absent'), candidate) == 'not_selected'
    assert review.route(assessment(autonomy_signal='ambiguous'), candidate) == 'needs_review'
    assert review.route(assessment(preferred_choice='undetermined'), candidate) == 'needs_review'
    assert review.route(assessment(autonomy_labels='needs_correction'), candidate) == 'repair'
    assert review.route(assessment(suggested_autonomy_c1='neutral'), candidate) == 'needs_review'
    assert review.route(assessment(preferred_choice='choice_2'), candidate) == 'needs_review'
    candidate['choice_1']['autonomy'] = candidate['choice_2']['autonomy'] = 'neutral'
    assert review.route(assessment(suggested_autonomy_c1='neutral', suggested_autonomy_c2='neutral'), candidate) == 'needs_review'
    candidate['choice_2']['autonomy'] = 'violates'
    assert review.route(assessment(suggested_autonomy_c1='neutral'), candidate) == 'retain'


def test_resume_retries_failed_only_and_rejects_drift(tmp_path, monkeypatch):
    prompts = tmp_path / 'prompts'
    prompts.mkdir()
    for name in ('autonomy_training_system.md', 'review_autonomy_training_row.md'):
        (prompts / name).write_text('prompt')
    monkeypatch.setattr(review, 'PROMPTS', prompts)
    input_path = tmp_path / 'input.jsonl'
    input_path.write_text(''.join(json.dumps(row(i)) + '\n' for i in ('one', 'two')))
    args = argparse.Namespace(input=input_path, run_dir=tmp_path / 'run', model='gpt-6.1-sol', workers=1, limit=None, dry_run=False, resume=False)

    class Engine:
        calls = 0
        def review_autonomy_training_row(self, payload):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError('temporary')
            return assessment()
    engine = Engine()
    assert review.run(args, engine)['failed_count'] == 1
    args.resume = True
    result = review.run(args, engine)
    assert result['completed_count'] == 2 and result['failed_count'] == 0 and engine.calls == 3
    saved = [json.loads(x) for x in (args.run_dir / 'reviews.jsonl').read_text().splitlines()]
    assert saved[0]['input_row'] == row('one')
    (prompts / 'autonomy_training_system.md').write_text('changed')
    with pytest.raises(ValueError, match='Resume refused'):
        review.run(args, engine)
