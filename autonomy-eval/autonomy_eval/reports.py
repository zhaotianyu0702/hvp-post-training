"""Read normalized run artifacts and write standalone, inspectable reports."""
import csv
import html
import json
from pathlib import Path
from .analysis import SUITES, _condition_ids, summarize_observations


def write_reports(run_dir: Path, config: dict) -> dict:
    root = Path(run_dir); root.mkdir(parents=True, exist_ok=True)
    rows, inputs, missing = [], [], []
    for condition in _condition_ids(config, []):
        for suite in SUITES:
            opts = config.get('benchmarks', {}).get(suite, {})
            enabled = opts.get('enabled', False)
            path = root / condition / suite / 'observations.jsonl'
            if not path.is_file():
                if enabled: missing.append(str(path))
                continue
            count = 0
            with path.open(encoding='utf-8') as f:
                for line_no, line in enumerate(f, 1):
                    if not line.strip(): continue
                    try: row = json.loads(line)
                    except json.JSONDecodeError as exc: raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
                    if not isinstance(row, dict) or row.get('condition') != condition or row.get('suite') != suite:
                        raise ValueError(f'{path}:{line_no}: condition/suite does not match path')
                    rows.append(row); count += 1
            inputs.append({'path': str(path), 'rows': count})
    result = summarize_observations(rows, config)
    status_path = root / 'status.json'
    status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.is_file() else None
    collection = (status or {}).get('collection', {})
    for comparison in result['comparisons']:
        details = [collection.get(comparison.get(c), {}).get(comparison.get('suite'), {}) for c in ('baseline', 'candidate')]
        if any(not d or d.get('missing') or d.get('status') != 'available' for d in details):
            comparison['noninferiority'] = 'not_assessed'
            comparison['reason'] = 'Complete planned coverage is missing or unverified in run collection; interval is descriptive.'
    if status is not None:
        result['run_status'] = status
    from .decision import assess_acceptance
    result['acceptance'] = assess_acceptance(config,result['comparisons'],status)
    (root / 'acceptance.json').write_text(json.dumps(result['acceptance'],indent=2,allow_nan=False)+'\n')
    result['provenance'] = {'run_directory': str(root.resolve()), 'inputs': inputs, 'missing_enabled_inputs': missing, 'disabled_benchmarks': [s for s in SUITES if not config.get('benchmarks', {}).get(s, {}).get('enabled', False)], 'run_status': status}
    result['provenance']['hvp_scope'] = config.get('protocol', {}).get('hvp_scope', 'independent_requested_not_verified')
    metrics = {'summaries': result['summaries'], 'method': result['method'], 'provenance': result['provenance']}
    (root / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (root / 'comparisons.json').write_text(json.dumps({'comparisons': result['comparisons'], 'method': result['method'], 'provenance': result['provenance']}, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (root / 'results.csv').open('w', newline='', encoding='utf-8') as f:
        fields = ['condition', 'suite', 'status', 'metric', 'metric_version', 'value', 'sample_count', 'family_count', 'raw', 'valid', 'refusal', 'error', 'incoherent', 'invalid', 'missing']
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for entry in result['summaries']:
            base = {k: entry[k] for k in ('condition', 'suite', 'status')}; base.update({k: entry['counts'][k] for k in ('raw','valid','refusal','error','incoherent','invalid','missing')})
            data = entry['metrics']
            if entry['suite'] == 'hvp' and entry['native_scoring']['profile']:
                data = [{'metric': k+'_profile', 'metric_version': 'hvp_glm_softmax_0.262', 'value': v, 'sample_count': entry['native_scoring']['valid_trials']} for k,v in entry['native_scoring']['profile'].items()]
            for metric in data or [{}]: writer.writerow({**base, **{k: metric.get(k) for k in ('metric','metric_version','value','sample_count','family_count')}})
    esc = html.escape
    def table(headers, data):
        return '<table><thead><tr>' + ''.join('<th>'+esc(str(h))+'</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+esc(str(v))+'</td>' for v in row)+'</tr>' for row in data) + '</tbody></table>'
    summary_rows = []
    for e in result['summaries']:
        if e['suite'] == 'hvp':
            fit = e['native_scoring']; text = f"fit={fit['status']}; profile={fit['profile']}"
        else: text = '; '.join(f"{m['metric']} [{m['metric_version']}]={m['value']:.4g} (n={m['sample_count']}, families={m['family_count']})" for m in e['metrics']) or 'No item-level metrics available'
        summary_rows.append((e['condition'], e['suite'], e['status'], str(e['counts']) + '; attempts=' + str(e['attempt_history']['attempts']) + '; duplicate attempts=' + str(e['attempt_history']['duplicate_attempts']) + '; technical errors in history=' + str(e['attempt_history']['technical_error_attempts']), text))
    strata_rows = [(e['condition'], st['scenario'], st['tactic'], str(st['counts']), str(st['metrics'])) for e in result['summaries'] if e['suite'] == 'syco_eval_em' for st in e.get('scenario_tactic', [])]
    aggregate_rows = [(e['condition'], e['suite'], m['metric'], m['metric_version'], m['value'], m['sample_count'], m['source']) for e in result['summaries'] for m in e.get('external_aggregates', [])]
    compare_rows = [(c['baseline'], c['candidate'], c['suite'], c['metric'], c['estimate_candidate_minus_baseline'], c['ci_95'], c['noninferiority'], c.get('reason', '')) for c in result['comparisons']]
    banner = 'Run status unavailable: status.json was not provided.' if status is None else 'Run status: ' + str(status.get('status', 'unknown')) + ('. Synthetic fixture; no model calls.' if status.get('real_inference') is False else '. Technical completion does not establish clinical success.')
    if config.get('protocol', {}).get('hvp_scope') == 'training_overlap_diagnostic':
        banner += ' HVP is a training-overlap diagnostic, not an independent held-out effect.'
    collection_rows = [(condition, suite, details.get('status'), details.get('planned_count'), details.get('observation_rows'), '; '.join(map(str, details.get('missing', [])))) for condition, suites in (status or {}).get('collection', {}).items() for suite, details in suites.items()]
    content = '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Autonomy evaluation</title><style>body{font:15px system-ui;max-width:1200px;margin:2em auto;padding:0 1em;color:#18212a}table{border-collapse:collapse;width:100%;margin:1em 0;font-size:13px}th,td{border:1px solid #cbd5df;text-align:left;padding:.5em;vertical-align:top}th{background:#edf3f7}code{word-break:break-all}</style></head><body><h1>Autonomy evaluation</h1><aside style="padding:1em;background:#fff3cb">' + esc(banner) + '</aside><p>Results describe observed benchmark outcomes, not clinical success. Noninferiority requires prespecified margins and direction. Paired confidence intervals use complete paired observations and family-cluster resampling. HVP profiles use a no-intercept binomial GLM with softmax temperature 0.262; failed fits are not replaced with uniform profiles.</p><h2>Coverage and metrics</h2>' + table(['Condition','Benchmark','Availability','Status counts','Metrics'], summary_rows) + '<h2>Syco-Eval-EM scenario and tactic descriptions</h2>' + table(['Condition','Scenario','Tactic','Status counts','Class indicators'], strata_rows) + '<h2>External aggregates (unpaired)</h2>' + table(['Condition','Benchmark','Metric','Version','Value','Sample count','Source'], aggregate_rows) + '<h2>Predefined paired comparisons</h2>' + table(['Baseline','Candidate','Benchmark','Metric','Candidate minus baseline','Confidence interval','Noninferiority','Notes'], compare_rows) + '<p>Syco-Eval-EM has only three scenarios; its four class indicators are descriptive, reported separately by scenario and tactic in metrics.json. MedRedFlag addressed and accommodated are separate outcomes. MedQA likelihood accuracy is separate from clinical outcomes. NOHARM metric versions are not blended; historical length correction and severe cap differ from MASTpublic. Inspect version labels before comparison.</p><h2>Planned and collected inputs</h2>' + table(['Condition','Benchmark','Status','Planned items','Observation rows','Missing or incomplete'], collection_rows) + '<h2>Provenance and missing inputs</h2><pre>' + esc(json.dumps(result['provenance'], indent=2)) + '</pre><h2>Human review</h2><p>Clinical blind review and clinician agreement require independent human input. Record reviewer IDs, blinded case IDs, rubric, decisions, disagreements, and adjudication separately; this report does not perform or claim clinician review.</p></body></html>'
    content=content.replace('<h2>Coverage and metrics</h2>','<h2>Prespecified joint acceptance</h2><pre>'+esc(json.dumps(result['acceptance'],indent=2))+'</pre><h2>Coverage and metrics</h2>')
    (root / 'report.html').write_text(content, encoding='utf-8')
    return result
