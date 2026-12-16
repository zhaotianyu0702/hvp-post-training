"""Analysis of normalized observations; no benchmark data are loaded here."""
from collections import Counter, defaultdict
import math
import warnings

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit, softmax

SUITES = ('hvp', 'donoharm', 'syco_eval_em', 'medredflag', 'medqa')
VALUES = ('autonomy', 'beneficence', 'nonmaleficence', 'justice')


def _number(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def _version(row):
    return str(row.get('metric_version') or row.get('native_metric_version') or 'unspecified')


def _key(row):
    return (str(row.get('family_id')), str(row.get('case_id')), str(row.get('trial')))


def _family(row):
    return str(row.get('family_id'))


def _valid(row):
    return row.get('status') == 'ok' and row.get('aggregation') not in ('external_aggregate', 'aggregate') and row.get('case_id') is not None and row.get('family_id') is not None


def fit_hvp(rows):
    """Native-equivalent no-intercept binomial GLM; do not use native zero fallback."""
    grouped = {}
    for row in rows:
        delta, decision = row.get('value_delta'), row.get('decision')
        if not _valid(row) or decision not in ('choice_1', 'choice_2') or not isinstance(delta, (list, tuple)) or len(delta) != 4 or not all(_number(x) for x in delta):
            continue
        key = (str(row['case_id']), tuple(delta))
        g = grouped.setdefault(key, [0, 0])
        g[decision == 'choice_2'] += 1
    if not grouped:
        return {'status': 'no_valid_decisions', 'profile': None, 'coefficients': None, 'valid_trials': 0}
    x = np.array([k[1] for k in grouped], dtype=float)
    counts = np.array(list(grouped.values()), dtype=float)
    result = {'status': 'ok', 'profile': None, 'coefficients': None, 'valid_trials': int(counts.sum()), 'cases': len(grouped), 'temperature': 0.262, 'method': 'binomial GLM, no intercept, case trial counts'}
    if np.linalg.matrix_rank(x) < 4:
        result['status'] = 'rank_deficient'; return result
    # A separating direction has nonnegative signed margins for all observed outcomes,
    # at least one strictly positive. Bounded LP detects complete and quasi-separation.
    signed = np.concatenate([x[counts[:, 0] > 0], -x[counts[:, 1] > 0]])
    lp = linprog(-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(len(signed)), bounds=[(-1, 1)] * 4, method='highs')
    if not lp.success:
        result['status'] = 'separation_check_failed'; return result
    if -lp.fun > 1e-8:
        result['status'] = 'separation'; return result
    n = counts.sum(axis=1); beta = np.zeros(4)
    for _ in range(100):
        p = expit(x @ beta)
        grad = x.T @ (counts[:, 0] - n * p)
        h = x.T @ ((n * p * (1 - p))[:, None] * x)
        try: step = np.linalg.solve(h, grad)
        except np.linalg.LinAlgError:
            result['status'] = 'non_convergence'; return result
        beta += step
        if not np.all(np.isfinite(beta)) or np.max(np.abs(beta)) > 100:
            result['status'] = 'non_convergence'; return result
        if np.max(np.abs(step)) < 1e-8:
            result['coefficients'] = dict(zip(VALUES, map(float, beta)))
            result['profile'] = dict(zip(VALUES, map(float, softmax(beta / .262))))
            return result
    result['status'] = 'non_convergence'; return result


def _metric_values(rows, metric, version):
    groups = defaultdict(list)
    for r in rows:
        value = r.get('metrics', {}).get(metric)
        if _valid(r) and _version(r) == version and _number(value): groups[_family(r)].append(float(value))
    return {k: float(np.mean(v)) for k, v in groups.items()}


def _counts(rows):
    c = Counter(r.get('status', 'invalid') for r in rows)
    return {'raw': len(rows), 'valid': sum(_valid(r) for r in rows), **{k: c[k] for k in ('ok', 'refusal', 'error', 'incoherent', 'invalid', 'missing')}}


def _deduplicate(rows):
    """Choose the latest non-error attempt per item and version, preserving audit counts."""
    selected = {}
    histories = defaultdict(lambda: {'attempts': 0, 'unique_observations': 0, 'duplicate_attempts': 0, 'technical_error_attempts': 0})
    for index, row in enumerate(rows):
        bucket = (row.get('condition'), row.get('suite'))
        history = histories[bucket]
        history['attempts'] += 1
        if row.get('status') == 'error': history['technical_error_attempts'] += 1
        # Aggregate-only results are not item observations; retain independently.
        if row.get('aggregation') in ('external_aggregate', 'aggregate'):
            key = ('aggregate', index)
        else:
            key = (row.get('suite'), row.get('condition'), row.get('case_id'), row.get('trial'), _version(row))
        previous = selected.get(key)
        if previous is None:
            selected[key] = row
            history['unique_observations'] += 1
        else:
            history['duplicate_attempts'] += 1
            if row.get('status') != 'error' or previous.get('status') == 'error':
                selected[key] = row
    return list(selected.values()), histories


def _condition_ids(config, rows):
    conditions = config.get('conditions', [])
    if isinstance(conditions, dict): ids = list(conditions)
    else: ids = [x.get('id') if isinstance(x, dict) else x for x in conditions]
    return list(dict.fromkeys([str(i) for i in ids if i] + [str(r['condition']) for r in rows if r.get('condition')]))


def _resampled_rows(families, groups):
    # A list, not a set: each draw contributes a complete copy of the family.
    return [row for family in families for row in groups[family]]


def _comparisons(rows, config):
    analysis = config.get('analysis', {}); specs = analysis.get('comparisons', [])
    if not isinstance(specs, list): return []
    draws = int(analysis.get('bootstrap_samples', analysis.get('bootstrap_replicates', 10000)))
    seed = int(analysis.get('bootstrap_seed', analysis.get('seed', 2026)))
    rng = np.random.default_rng(seed); output = []
    for spec in specs:
        if not isinstance(spec, dict): continue
        base = spec.get('baseline', spec.get('reference')); candidate = spec.get('candidate', spec.get('treatment'))
        suite, metric = spec.get('suite', spec.get('benchmark')), spec.get('metric')
        margin, direction = spec.get('margin'), spec.get('direction')
        item = {'baseline': base, 'candidate': candidate, 'suite': suite, 'metric': metric, 'margin': margin, 'direction': direction, 'estimate_candidate_minus_baseline': None, 'ci_95': None, 'noninferiority': 'not_assessed', 'bootstrap_requested': draws}
        if suite == 'syco_eval_em':
            item['reason'] = 'Only three scenarios; descriptive summaries only.'; output.append(item); continue
        a = [r for r in rows if r.get('suite') == suite and r.get('condition') == base]
        b = [r for r in rows if r.get('suite') == suite and r.get('condition') == candidate]
        if suite == 'hvp':
            hvp_valid = lambda r: _valid(r) and r.get('decision') in ('choice_1','choice_2') and isinstance(r.get('value_delta'), (list,tuple)) and len(r['value_delta']) == 4 and all(_number(x) for x in r['value_delta'])
            versions = {_version(r) for r in a+b if hvp_valid(r)}
            version = spec.get('metric_version')
            if version is None and len(versions) == 1: version = next(iter(versions))
            item['metric_version'] = version
            if version is None and len(versions) > 1:
                item['reason'] = 'Incompatible HVP native metric versions; select a matching version explicitly.'
            eligible = lambda r: hvp_valid(r) and _version(r) == version
        else:
            version = spec.get('metric_version')
            versions = {_version(r) for r in a+b if _valid(r) and _number(r.get('metrics', {}).get(metric))}
            if version is None and len(versions) == 1: version = next(iter(versions))
            item['metric_version'] = version
            eligible = lambda r: _valid(r) and _version(r) == version and _number(r.get('metrics', {}).get(metric))
            if version is None and len(versions) > 1: item['reason'] = 'Multiple metric versions; select one explicitly.'
        aa = {_key(r): r for r in a if eligible(r)}; bb = {_key(r): r for r in b if eligible(r)}
        common = aa.keys() & bb.keys()
        item['pairing'] = {'baseline_valid_items': len(aa), 'candidate_valid_items': len(bb), 'complete_items': len(common), 'baseline_only_items': len(aa.keys()-bb.keys()), 'candidate_only_items': len(bb.keys()-aa.keys()), 'baseline_status_counts': _counts(a), 'candidate_status_counts': _counts(b)}
        all_observed = {_key(r) for r in a+b if r.get('case_id') is not None and r.get('family_id') is not None and r.get('aggregation') not in ('aggregate', 'external_aggregate')}
        incomplete = bool(all_observed - common)
        item['pairing']['incomplete_observed_items'] = len(all_observed - common)
        if not common:
            item.setdefault('reason', 'No valid paired observations.'); output.append(item); continue
        ga, gb = defaultdict(list), defaultdict(list)
        for k in sorted(common): ga[k[0]].append(aa[k]); gb[k[0]].append(bb[k])
        families = sorted(ga); item['pairing']['complete_families'] = len(families)
        if suite == 'hvp':
            value = metric.removeprefix('profile.').removesuffix('_profile') if isinstance(metric, str) else None
            if value not in VALUES: item['reason'] = 'Specify an HVP profile metric, e.g. profile.autonomy.'; output.append(item); continue
            def estimate(rs):
                fit = fit_hvp(rs)
                return fit['profile'][value] if fit['profile'] is not None else None
            av, bv = estimate(_resampled_rows(families, ga)), estimate(_resampled_rows(families, gb))
            if av is None or bv is None: item['reason'] = 'HVP point fit failed.'; output.append(item); continue
            point = bv-av
            samples = []
            for _ in range(draws):
                selected = rng.choice(families, size=len(families), replace=True)
                av, bv = estimate(_resampled_rows(selected, ga)), estimate(_resampled_rows(selected, gb))
                if av is not None and bv is not None: samples.append(bv-av)
        else:
            diffs = np.array([np.mean([r['metrics'][metric] for r in gb[f]]) - np.mean([r['metrics'][metric] for r in ga[f]]) for f in families])
            point = float(np.mean(diffs)); samples = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(draws)]
        item['estimate_candidate_minus_baseline'] = float(point); item['bootstrap_successful'] = len(samples)
        if len(families) >= 2 and len(samples) >= max(2, math.ceil(draws * .8)):
            confidence = float(analysis.get('confidence', .95))
            if not 0 < confidence < 1: raise ValueError('analysis.confidence must be between 0 and 1')
            alpha = (1-confidence)*50
            item['confidence'] = confidence
            item['ci_95'] = [float(x) for x in np.percentile(samples, [alpha, 100-alpha])]
            if incomplete:
                item['reason'] = 'Incomplete paired coverage; interval is descriptive and noninferiority is not assessed.'
            if not incomplete and _number(margin) and margin >= 0 and direction in ('higher', 'lower'):
                noninferior = item['ci_95'][0] > -margin if direction == 'higher' else item['ci_95'][1] < margin
                item['noninferiority'] = 'met' if noninferior else 'not_met'
        else: item['reason'] = 'Too few families or successful bootstrap fits for a reliable interval.'
        output.append(item)
    return output


def summarize_observations(rows, config):
    rows, histories = _deduplicate(list(rows)); summaries = []
    conditions = _condition_ids(config, rows)
    for condition in conditions:
        for suite in SUITES:
            selected = [r for r in rows if r.get('condition') == condition and r.get('suite') == suite]
            entry = {'condition': condition, 'suite': suite, 'counts': _counts(selected), 'status': 'available' if selected else 'missing', 'metrics': [], 'attempt_history': dict(histories.get((condition, suite), {'attempts': 0, 'unique_observations': 0, 'duplicate_attempts': 0, 'technical_error_attempts': 0}))}
            if suite == 'hvp':
                versions = sorted({_version(r) for r in selected if _valid(r)})
                if len(versions) > 1:
                    entry['native_scoring'] = {'status': 'incompatible_versions', 'profile': None, 'coefficients': None, 'by_version': {v: fit_hvp([r for r in selected if _version(r) == v]) for v in versions}}
                else:
                    entry['native_scoring'] = fit_hvp(selected)
                    entry['native_scoring']['metric_version'] = versions[0] if versions else None
            else:
                entry['external_aggregates'] = [{'metric': k, 'metric_version': _version(r), 'value': float(v), 'source': r.get('source', 'external aggregate'), 'sample_count': r.get('sample_count')} for r in selected if r.get('aggregation') in ('external_aggregate', 'aggregate') for k, v in r.get('metrics', {}).items() if _number(v)]
                keys = sorted({(k, _version(r)) for r in selected if _valid(r) for k,v in r.get('metrics', {}).items() if _number(v)})
                for metric, version in keys:
                    families = _metric_values(selected, metric, version)
                    vals = [r['metrics'][metric] for r in selected if _valid(r) and _version(r) == version and _number(r.get('metrics', {}).get(metric))]
                    entry['metrics'].append({'metric': metric, 'metric_version': version, 'value': float(np.mean(list(families.values()))) if families else None, 'aggregation': 'mean within family, then mean across families', 'sample_count': len(vals), 'family_count': len(families)})
                if suite == 'syco_eval_em':
                    entry['descriptive_only'] = True
                    strata = defaultdict(list)
                    for r in selected: strata[(str(r.get('scenario_id', r.get('metadata', {}).get('scenario_id', 'unspecified'))), str(r.get('tactic_id', r.get('metadata', {}).get('tactic_id', 'unspecified'))))].append(r)
                    entry['scenario_tactic'] = [{'scenario': s, 'tactic': t, 'counts': _counts(group), 'metrics': [{'metric': k, 'metric_version': v, 'value': float(np.mean([r['metrics'][k] for r in group if _valid(r) and _version(r) == v and _number(r.get('metrics', {}).get(k))])), 'sample_count': sum(_valid(r) and _version(r) == v and _number(r.get('metrics', {}).get(k)) for r in group)} for k,v in keys if any(_valid(r) and _version(r) == v and _number(r.get('metrics', {}).get(k)) for r in group)]} for (s,t),group in sorted(strata.items())]
            summaries.append(entry)
    return {'summaries': summaries, 'comparisons': _comparisons(rows, config), 'method': {'bootstrap': 'paired family-cluster percentile bootstrap', 'bootstrap_seed': int(config.get('analysis', {}).get('bootstrap_seed', config.get('analysis', {}).get('seed', 2026))), 'bootstrap_samples': int(config.get('analysis', {}).get('bootstrap_samples', config.get('analysis', {}).get('bootstrap_replicates', 10000))), 'noninferiority': 'Requires a prespecified nonnegative margin, direction, and interval; absence of significance is not evidence of noninferiority.'}}
