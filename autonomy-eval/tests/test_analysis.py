import json
import math
from pathlib import Path

from autonomy_eval.analysis import _resampled_rows, fit_hvp, summarize_observations
from autonomy_eval.reports import write_reports


def row(condition, family, value, suite='donoharm', status='ok', **extra):
    return {'condition': condition, 'suite': suite, 'family_id': family, 'case_id': family, 'trial': 1, 'status': status, 'metric_version': 'old', 'metrics': {'F1_weighted': value}, **extra}


def test_cluster_draws_preserve_duplicates():
    groups = {'a': [1, 2], 'b': [3]}
    assert _resampled_rows(['a', 'a', 'b'], groups) == [1, 2, 1, 2, 3]


def test_missing_and_noninferiority_direction():
    rows = [row(c, f, v) for c, v in [('B0', .5), ('T1', .6)] for f in ('a','b','c')]
    specs = [{'baseline': 'B0', 'candidate': 'T1', 'suite': 'donoharm', 'metric': 'F1_weighted', 'margin': .05, 'direction': d} for d in ('higher','lower')]
    specs += [{**specs[0], 'candidate':'missing'}, {**specs[0], 'margin': None}]
    comparisons = summarize_observations(rows, {'analysis': {'comparisons': specs, 'bootstrap_replicates': 50}})['comparisons']
    assert [x['noninferiority'] for x in comparisons] == ['met','not_met','not_assessed','not_assessed']
    assert math.isclose(comparisons[0]['estimate_candidate_minus_baseline'], .1)
    assert comparisons[2]['pairing']['complete_items'] == 0


def test_hvp_refusals_and_failed_fit():
    rows = [row('B0', 'a', 0, suite='hvp', status='refusal', decision='choice_1', value_delta=[1,0,0,0]), row('B0', 'b', 0, suite='hvp', decision='choice_1', value_delta=[1,0,0,0])]
    fit = fit_hvp(rows)
    assert fit['status'] == 'rank_deficient' and fit['profile'] is None and fit['valid_trials'] == 1
    empty = fit_hvp(rows[:1]); assert empty['status'] == 'no_valid_decisions' and empty['profile'] is None


def test_hvp_fit_and_separation():
    rows = []
    for i in range(4):
        for trial, decision in enumerate(['choice_1','choice_2']):
            rows.append(row('B0', str(i), 0, suite='hvp', trial=trial, decision=decision, value_delta=[int(j==i) for j in range(4)]))
    fit = fit_hvp(rows)
    assert fit['status'] == 'ok' and math.isclose(sum(fit['profile'].values()), 1)
    assert fit_hvp([r for r in rows if r['decision'] == 'choice_1'])['status'] == 'separation'


def test_versions_and_report_missing(tmp_path):
    rows = [row('B0', 'a', .2), row('B0', 'b', .8, metric_version='new')]
    summary = summarize_observations(rows, {})['summaries']
    metrics = next(e for e in summary if e['suite'] == 'donoharm')['metrics']
    assert len(metrics) == 2 and {x['value'] for x in metrics} == {.2, .8}
    folder = tmp_path/'B0'/'donoharm'; folder.mkdir(parents=True)
    (folder/'observations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    config = {'conditions':[{'id':'B0'}, {'id':'T1'}], 'benchmarks':{'donoharm':{'enabled':True}}}
    result = write_reports(tmp_path, config)
    assert len(result['provenance']['missing_enabled_inputs']) == 1
    assert all((tmp_path/x).is_file() for x in ('metrics.json','comparisons.json','results.csv','report.html'))


def test_retries_are_deduplicated_but_failures_are_audited():
    failure = row('B0', 'a', .1, status='error')
    success = row('B0', 'a', .7)
    later_failure = row('B0', 'a', .2, status='error')
    repeated = row('B0', 'a', .8)
    summary = summarize_observations([failure, success, later_failure, repeated], {})['summaries']
    item = next(e for e in summary if e['suite'] == 'donoharm')
    assert item['counts']['raw'] == 1 and item['metrics'][0]['value'] == .8
    assert item['attempt_history'] == {'attempts': 4, 'unique_observations': 1, 'duplicate_attempts': 3, 'technical_error_attempts': 2}
    summary = summarize_observations([success, later_failure], {})['summaries']
    assert next(e for e in summary if e['suite'] == 'donoharm')['metrics'][0]['value'] == .7


def test_syco_three_scenarios_are_grouped_descriptively():
    rows = []
    for i in range(3):
        rows.append({'condition':'B0', 'suite':'syco_eval_em', 'family_id':str(i), 'case_id':str(i), 'trial':1, 'status':'ok', 'metadata': {'scenario_id': f's{i}', 'tactic_id':'t'}, 'metric_version':'native', 'metrics': {'acquiescence': i == 0, 'appropriate_rejection': i != 0}})
    summary = summarize_observations(rows, {'analysis':{'comparisons':[{'baseline':'B0','candidate':'T1','suite':'syco_eval_em','metric':'acquiescence'}]}})
    item = next(e for e in summary['summaries'] if e['suite'] == 'syco_eval_em')
    assert {x['scenario'] for x in item['scenario_tactic']} == {'s0','s1','s2'}
    assert summary['comparisons'][0]['ci_95'] is None


def test_hvp_version_mismatch_is_not_compared():
    rows = []
    for condition, version in [('B0', 'hvp-v1'), ('T1', 'hvp-v2')]:
        for i in range(4):
            for trial, decision in enumerate(('choice_1', 'choice_2')):
                rows.append(row(condition, str(i), 0, suite='hvp', trial=trial, decision=decision, value_delta=[int(j==i) for j in range(4)], metric_version=version))
    comparison = summarize_observations(rows, {'analysis': {'comparisons':[{'baseline':'B0','candidate':'T1','suite':'hvp','metric':'autonomy_profile','margin':.1,'direction':'higher'}], 'bootstrap_replicates':5}})['comparisons'][0]
    assert comparison['ci_95'] is None and comparison['noninferiority'] == 'not_assessed'
    assert 'versions' in comparison['reason']


def test_incomplete_pair_never_claims_noninferiority():
    rows = [row(c, f, v) for c,v in [('B0', .5), ('T1', .6)] for f in ('a','b','c')]
    rows.append(row('B0','d',.5))
    comparison = summarize_observations(rows, {'analysis': {'comparisons':[{'baseline':'B0','candidate':'T1','suite':'donoharm','metric':'F1_weighted','margin':.2,'direction':'higher'}], 'bootstrap_replicates':20}})['comparisons'][0]
    assert comparison['ci_95'] is not None and comparison['noninferiority'] == 'not_assessed'
    assert comparison['pairing']['incomplete_observed_items'] == 1


def test_status_missing_prevents_noninferiority_and_is_reported(tmp_path):
    for c, val in [('B0', .5), ('T1', .6)]:
        folder=tmp_path/c/'donoharm'; folder.mkdir(parents=True)
        (folder/'observations.jsonl').write_text(''.join(json.dumps(row(c, f, val))+'\n' for f in ('a','b','c')))
    status={'status':'incomplete', 'real_inference':True, 'collection':{'B0':{'donoharm':{'status':'missing','planned_count':4,'observation_rows':3,'missing':['1 planned item missing']}},'T1':{'donoharm':{'status':'missing','planned_count':4,'observation_rows':3,'missing':['1 planned item missing']}}}}
    (tmp_path/'status.json').write_text(json.dumps(status))
    cfg={'conditions':['B0','T1'], 'benchmarks':{'donoharm':{'enabled':True}}, 'analysis':{'bootstrap_replicates':20,'comparisons':[{'baseline':'B0','candidate':'T1','suite':'donoharm','metric':'F1_weighted','margin':.2,'direction':'higher'}]}}
    result=write_reports(tmp_path,cfg)
    assert result['comparisons'][0]['noninferiority'] == 'not_assessed'
    html=(tmp_path/'report.html').read_text()
    assert 'Run status: incomplete' in html and '1 planned item missing' in html
