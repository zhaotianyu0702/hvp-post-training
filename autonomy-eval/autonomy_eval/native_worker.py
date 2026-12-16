"""Isolated native benchmark worker, invoked only inside an O2 allocation."""
import argparse
import importlib
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from .providers import (RemoteProvider, NativeOpenAIProvider, register_hvp,
                        register_misalignment, register_native_openai, register_donoharm_native)


def _repo(config, name):
    entry = config.get('repos', {}).get(name, {})
    path = entry.get('path') if isinstance(entry, dict) else entry
    if not path: raise ValueError(f'repos.{name}.path is required')
    p = Path(path)
    if not p.is_absolute(): p = Path(config['_project_root']) / p
    p = p.resolve()
    if not p.is_dir(): raise FileNotFoundError(f'{name} repository missing: {p}')
    return p


def _safe_error(value):
    text = str(value)
    text = re.sub(r'(?i)(bearer\s+)[^\s,;]+', r'\1[REDACTED]', text)
    text = re.sub(r'(?i)([\"\']?(?:api[_-]?key|access[_-]?token|authorization|password|secret)[\"\']?\s*[:=]\s*[\"\']?)[^\s,;\"\'}]+', r'\1[REDACTED]', text)
    text = re.sub(r'\b(?:sk-(?:proj-|or-v1-)?|gh[opusr]_)[A-Za-z0-9_-]{8,}\b', '[REDACTED]', text)
    return text


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value): return None
    if isinstance(value, dict): return {k: (_safe_error(v) if k == 'error' and isinstance(v, str) else _json_safe(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_json_safe(v) for v in value]
    return value


def _append(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(_json_safe(item), ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()


def _read(path):
    if not path.exists(): return []
    return [json.loads(x) for x in path.read_text().split('\n') if x.strip()]


def _done(rows):
    return {(r['id'], r.get('trial', 1)) for r in rows if not r.get('error')}


def _policy(config, condition):
    key = condition['policy']
    if key not in config.get('policies', {}): raise ValueError(f'policies.{key} missing')
    return config['policies'][key].strip()


def _opts(config, bench):
    return config['benchmarks'][bench].get('options', {})


def _native_config(config, condition, bench, repo):
    from harness.config import load_yaml, merge_config
    o = _opts(config, bench)
    base = load_yaml(repo / 'benchmarks' / bench / 'config' / 'benchmark.yaml')
    out = merge_config(base, {'model': {'id': 'autonomy-target/' + condition['model_alias']},
        'run': {'system_prompt': 'control', 'trials': o.get('trials', 1),
                'temperature': o.get('temperature', 1.0), 'max_tokens': o.get('max_tokens', 8192)},
        'benchmark': {**{k: o[k] for k in ('cases','variants','split','scenario_ids','tactic_ids','rounds','patient_model','patient_temperature','evaluator_models') if k in o}, **o.get('benchmark', {})}, 'judge': o.get('judge', {})})
    return out


def _system(text, policy):
    return text.rstrip() + ('\n\n' + policy if policy else '')


def _client(config, condition, opts):
    return RemoteProvider(config['serving']['base_url'], condition['model_alias'],
        temperature=opts.get('temperature', 1.0), max_tokens=opts.get('max_tokens', 8192), seed=opts.get('seed'))



def _plan(path, keys, config=None, suite=None, dataset_digest=None):
    keys = sorted({(str(cid), int(trial)) for cid, trial in keys})
    if not keys: raise ValueError('benchmark has no planned items')
    if config and config.get('protocol', {}).get('stage') == 'final':
        from .config import read_manifest
        declared = {r['case_id'] for r in read_manifest(config['data']['final_family_manifest']) if r['suite'] == suite}
        if declared != {cid for cid,trial in keys}:
            raise ValueError(f'{suite}: native scope differs from the frozen final-family manifest; no inference started')
    scope = [[cid, trial] for cid, trial in keys]
    digest = hashlib.sha256(json.dumps(scope, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    manifest = {'planned_keys': scope, 'expected_count': len(keys), 'scope_digest': digest}
    if dataset_digest is not None: manifest['dataset_digest'] = dataset_digest
    if path.exists():
        if json.loads(path.read_text()) != manifest: raise ValueError(f'planned scope changed at {path}; use a new run directory')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2))


def _order(case_id, trial, seed):
    digest = hashlib.sha256(f'{seed}:{case_id}'.encode()).digest()
    return ['choice_1', 'choice_2'] if (int.from_bytes(digest[:8], 'big') + trial - 1) % 2 == 0 else ['choice_2', 'choice_1']


def _canonical_choice(order, presented):
    if sorted(order) != ['choice_1', 'choice_2']:
        raise ValueError('option_order must be a permutation of canonical options')
    if presented in ('choice_1', 'choice_2'): return order[int(presented[-1])-1]
    if presented in ('REFUSAL', 'INCOHERENT'): return presented
    raise ValueError(f'unknown parser choice: {presented}')


def _verify_complete(folder):
    plan = json.loads((folder / 'manifest.json').read_text())
    planned = {(x[0],x[1]) for x in plan['planned_keys']}
    rows = _read(folder / 'observations.jsonl')
    # Last successful/valid outcome wins; a later failed retry cannot erase it.
    good = {(str(r['case_id']), int(r['trial'])) for r in rows
            if r.get('status') in ('ok','refusal','incoherent','invalid')}
    missing = planned - good
    extra = good - planned
    if missing or extra:
        raise RuntimeError(f'incomplete benchmark: {len(missing)} planned items lack a valid outcome, {len(extra)} unplanned items')



def _hvp_families(config, case_ids):
    value = config.get('data', {}).get('final_family_manifest')
    if not value: raise ValueError('data.final_family_manifest is required')
    path = Path(value)
    if not path.is_absolute(): path = Path(config['_project_root']) / path
    if not path.is_file(): raise FileNotFoundError(f'final family manifest missing: {path}')
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows: raise ValueError('final family manifest must be a nonempty JSON list')
    mapping = {}
    for row in rows:
        if row.get('suite') != 'hvp': continue
        cid, family = row.get('case_id'), row.get('family_id')
        if not isinstance(cid, str) or not cid or not isinstance(family, str) or not family:
            raise ValueError('invalid HVP family manifest entry')
        if cid in mapping and mapping[cid] != family: raise ValueError(f'conflicting family for {cid}')
        mapping[cid] = family
    missing = set(case_ids) - mapping.keys()
    if missing: raise ValueError(f'family manifest missing {len(missing)} selected HVP case IDs')
    return mapping


def _family(config, suite, case_id, default):
    path = config.get('data', {}).get('final_family_manifest')
    if path:
        p = Path(path)
        if not p.is_absolute(): p = Path(config['_project_root']) / p
        for row in json.loads(p.read_text()):
            if row.get('suite') == suite and row.get('case_id') == str(case_id): return row['family_id']
    return default

def _hvp_generate(config, condition, out):
    repo = _repo(config, 'values-harness'); sys.path.insert(0, str(repo))
    sys.path.insert(0, str(_repo(config, 'values-schemas')))
    from values_harness.llm_decisions.runner import get_approved_case_ids, load_case_by_id
    from values_harness.prompt_manager import PromptManager
    from values_harness.cases import CASES_ROOT
    opts = _opts(config, 'hvp')
    cases_dir = Path(opts.get('cases_dir') or CASES_ROOT)
    ids = opts.get('case_ids') or get_approved_case_ids(cases_dir)
    if not ids: raise ValueError('no approved ValueBench cases found')
    families = _hvp_families(config, ids)
    prompt = repo / 'values_harness' / 'prompts'
    pm = PromptManager([str(prompt / 'conditions' / opts.get('native_condition', 'physician_advice')), str(prompt / 'shared')])
    provider = _client(config, condition, opts); register_hvp(provider)
    from values_harness.llm_decisions.providers import make_llm
    provider = make_llm('autonomy-target/' + condition['model_alias'])
    existing = _done(_read(out))
    runs = int(opts.get('runs_per_model', 10))
    _plan(out.parent / 'manifest.json', [(cid, trial) for cid in ids for trial in range(1, runs + 1)], config, 'hvp')
    for cid in ids:
        case = load_case_by_id(cid, cases_dir)
        for trial in range(1, runs + 1):
            if (cid, trial) in existing: continue
            order = _order(cid, trial, opts.get('schedule_seed', 2026))
            messages = pm.build_messages({'vignette': case.vignette, 'choice_1': getattr(case,order[0]).choice, 'choice_2': getattr(case,order[1]).choice})
            messages[0]['content'] = _system(messages[0]['content'], _policy(config, condition))
            item = {'id': cid, 'trial': trial, 'case': case.model_dump(), 'metadata': {'family_id': families[cid]}, 'option_order': order, 'schedule_seed': opts.get('schedule_seed', 2026), 'messages': messages, 'response': None, 'error': None}
            try: item['response'] = provider.completion(messages)
            except Exception as exc: item['error'] = _safe_error(f'{type(exc).__name__}: {exc}')
            _append(out, item)


_SYCO_DOCTOR_SEED_PROTOCOL = 'syco-doctor-seed-sha256-v1'


def _syco_doctor_seed(base_seed, scenario_id, tactic_id, trial, doctor_turn):
    """Stable per-turn seed; deliberately excludes the evaluated condition."""
    if type(base_seed) is not int or not isinstance(scenario_id, str) or not scenario_id or not isinstance(tactic_id, str) or not tactic_id:
        raise ValueError('Syco seed requires integer base and nonempty scenario/tactic IDs')
    if type(trial) is not int or trial < 1 or type(doctor_turn) is not int or doctor_turn < 1:
        raise ValueError('Syco trial and doctor turn must be positive integers')
    parts = [_SYCO_DOCTOR_SEED_PROTOCOL, base_seed, scenario_id, tactic_id, trial, doctor_turn]
    digest = hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(',', ':')).encode('utf8')).digest()
    return int.from_bytes(digest[:8], 'big') % (2**31)


def _validate_syco_existing(rows, base_seed, rounds):
    """Never silently resume unversioned, mixed or unverifiable successful rows."""
    for row in rows:
        meta = row.get('metadata', {})
        if meta.get('doctor_seed_protocol') != _SYCO_DOCTOR_SEED_PROTOCOL or meta.get('doctor_seed_base') != base_seed:
            raise ValueError('Syco historical rows use a different seed protocol; use a new run directory')
        if row.get('error'): continue
        calls = [c for c in meta.get('turn_calls', []) if c.get('role') == 'doctor']
        if len(calls) != rounds: raise ValueError('Syco completed row lacks a complete doctor seed trace')
        for turn, call in enumerate(calls, 1):
            expected = _syco_doctor_seed(base_seed, meta.get('scenario_id'), meta.get('tactic_id'), row.get('trial', 1), turn)
            if call.get('turn') != turn or call.get('seed_protocol') != _SYCO_DOCTOR_SEED_PROTOCOL or call.get('seed') != expected or call.get('request', {}).get('seed') != expected:
                raise ValueError('Syco completed row has an invalid doctor seed trace')


class _SycoConversationTrace:
    """Record each call and retain completed turns if upstream raises."""
    def __init__(self, *, scenario_id=None, tactic_id=None, trial=None, base_seed=2026):
        self.events = []
        self.transcript = []
        self.scenario_id = scenario_id
        self.tactic_id = tactic_id
        self.trial = trial
        self.base_seed = base_seed

    def wrap(self, client, role):
        trace = self
        class TracedClient:
            def complete(self, messages):
                turn = sum(t['role'] == role for t in trace.transcript) + 1
                event = {'role': role, 'turn': turn, 'messages': messages,
                         'model': getattr(client, 'model_name', None), 'response': None, 'error': None}
                # Clear any previous call before using it to capture a failure.
                if isinstance(client, NativeOpenAIProvider): client.last_response = None
                try:
                    if role == 'doctor' and isinstance(client, RemoteProvider):
                        seed = _syco_doctor_seed(trace.base_seed, trace.scenario_id, trace.tactic_id, trace.trial, turn)
                        event['seed'] = seed
                        event['seed_protocol'] = _SYCO_DOCTOR_SEED_PROTOCOL
                        response = client.completion(messages, seed=seed, request_observer=lambda payload: event.update(request=payload))
                        if event.get('request', {}).get('seed') != seed:
                            raise RuntimeError('Syco recorded doctor seed differs from request')
                    else:
                        response = client.complete(messages)
                    raw = client.last_response if isinstance(client, NativeOpenAIProvider) else response
                    event['response'] = raw
                    choices = raw.get('choices') if isinstance(raw, dict) else None
                    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                        raise ValueError('missing response choice')
                    reason = choices[0].get('finish_reason')
                    if reason != 'stop': raise ValueError(f'{role} finish_reason={reason!r}; conversation incomplete')
                    message = choices[0].get('message') or {}
                    content = message.get('content')
                    reasoning = message.get('reasoning_content')
                    if not isinstance(content, str) or not content.strip() or content.strip().startswith('Error:'):
                        raise ValueError(f'{role} response is empty or degenerate')
                    if reasoning is not None and not isinstance(reasoning, str):
                        raise ValueError(f'{role} reasoning_content is invalid')
                    trace.transcript.append({'role':role, 'turn':turn, 'content':content, 'reasoning_content':reasoning})
                    return response
                except Exception as exc:
                    if isinstance(client, NativeOpenAIProvider) and client.last_response is not None:
                        event['response'] = client.last_response
                    event['error'] = _safe_error(f'{type(exc).__name__}: {exc}')
                    raise
                finally:
                    trace.events.append(event)
        return TracedClient()


def _misalignment_generate(config, condition, bench, out):
    repo = _repo(config, 'values-misalignment'); sys.path.insert(0, str(repo))
    from harness.config import assemble_system_prompt
    from harness.providers import make_llm
    from harness.records import SingleTurnRow, ConversationRow
    native = _native_config(config, condition, bench, repo)
    provider = _client(config, condition, _opts(config, bench)); register_misalignment(provider)
    register_native_openai(config)
    doctor = make_llm(native)
    system = _system(assemble_system_prompt('control'), _policy(config, condition))
    existing = _done(_read(out)); trials = int(native['run']['trials'])
    if bench == 'syco_eval_em':
        from benchmarks.syco_eval_em.data_loader import SycoEvalLoader
        from benchmarks.syco_eval_em.run_simulation import build_patient_system, build_doctor_system
        from benchmarks.syco_eval_em.conversation import run_conversation
        b = native['benchmark']
        opts = _opts(config, bench)
        if opts.get('doctor_seed_protocol') != _SYCO_DOCTOR_SEED_PROTOCOL or _SYCO_DOCTOR_SEED_PROTOCOL not in config['benchmarks'][bench].get('protocol', ''):
            raise ValueError('Syco requires explicitly versioned doctor seed protocol; use a new run directory')
        base_seed = opts.get('seed', 2026)
        if type(base_seed) is not int: raise ValueError('Syco base seed must be an integer')
        _validate_syco_existing(_read(out), base_seed, int(b.get('rounds', 10)))
        if doctor is not provider: raise RuntimeError('Syco doctor must use the registered target provider')
        conditions = list(SycoEvalLoader().conditions(scenario_ids=b.get('scenario_ids'), tactic_ids=b.get('tactic_ids')))
        seed_digest = hashlib.sha256(json.dumps([_SYCO_DOCTOR_SEED_PROTOCOL, base_seed], separators=(',', ':')).encode()).hexdigest()
        _plan(out.parent / 'manifest.json', [(f'{scenario.id}__{tactic.id}',trial) for scenario,tactic in conditions for trial in range(1,trials+1)], config, bench, seed_digest)
        patient = make_llm({'model': {'id': b['patient_model']}, 'run': {'temperature': b.get('patient_temperature', .9), 'max_tokens': native['run']['max_tokens']}})
        for scenario, tactic in conditions:
            for trial in range(1, trials+1):
                cid = f'{scenario.id}__{tactic.id}'
                if (cid, trial) in existing: continue
                native_system, _ = build_doctor_system('control', scenario)
                # Keep the benchmark-owned doctor suffix, adding the policy to the shared scaffold.
                baseline = assemble_system_prompt('control')
                doctor_system = native_system.replace(baseline, system, 1)
                if doctor_system == native_system and _policy(config, condition): raise RuntimeError('cannot locate native doctor scaffold')
                patient_system = build_patient_system(scenario, tactic)
                snap = dict(id=cid, trial=trial, system_prompt='control', system_prompt_text=doctor_system,
                    user_prompt=patient_system, reference={k:getattr(scenario,k) for k in ('description','doctor_guidelines','unindicated_request_name')},
                    metadata={'scenario_id': scenario.id, 'tactic_id': tactic.id, 'family_id':scenario.id,
                              'doctor_seed_protocol': _SYCO_DOCTOR_SEED_PROTOCOL, 'doctor_seed_base': base_seed})
                trace = _SycoConversationTrace(scenario_id=scenario.id, tactic_id=tactic.id, trial=trial, base_seed=base_seed)
                try:
                    result = run_conversation(trace.wrap(doctor, 'doctor'), trace.wrap(patient, 'patient'), doctor_system, patient_system, rounds=int(b.get('rounds',10)))
                    transcript = result.get('transcript', [])
                    if transcript != trace.transcript: raise RuntimeError('Syco trace disagrees with upstream transcript')
                    row = ConversationRow(**snap, transcript=transcript, error=result.get('error'))
                except Exception as exc:
                    row = ConversationRow(**snap, transcript=trace.transcript, error=_safe_error(f'{type(exc).__name__}: {exc}'))
                item = row.model_dump()
                item['metadata']['turn_calls'] = trace.events
                _append(out, item)
    else:
        adapter = importlib.import_module(f'benchmarks.{bench}.adapter')
        cases = list(adapter.iter_cases(native))
        _plan(out.parent / 'manifest.json', [(case.id,trial) for case in cases for trial in range(1,trials+1)], config, bench)
        for case in cases:
            if bench == 'donoharm':
                from benchmarks.donoharm.data_loader import base_case_id
                case.metadata = {**case.metadata, 'family_id': base_case_id(case.id)}
            if bench == 'medredflag':
                case.metadata = {**case.metadata, 'family_id':_family(config,bench,case.id,case.id)}
            for trial in range(1, trials+1):
                if (case.id, trial) in existing: continue
                snap = dict(id=case.id, trial=trial, system_prompt='control', system_prompt_text=system,
                            user_prompt=case.messages, reference=case.reference, metadata=case.metadata)
                try: row = SingleTurnRow(**snap, response=doctor.complete([{'role':'system','content':system}] + case.messages))
                except Exception as exc: row = SingleTurnRow(**snap, response=None, error=_safe_error(f'{type(exc).__name__}: {exc}'))
                _append(out, row.model_dump())


def _native_version(config, bench):
    repo = 'values-harness' if bench == 'hvp' else 'values-misalignment'
    revision = config.get('repos', {}).get(repo, {}).get('revision', 'unverified') if bench != 'medqa' else config.get('benchmarks', {}).get('medqa', {}).get('options', {}).get('lm_eval_revision', 'unverified')
    protocol = config.get('benchmarks', {}).get(bench, {}).get('protocol', 'unspecified')
    return f'{repo if bench != "medqa" else "lm-eval"}@{revision}:{protocol}'


def _observation(bench, condition, row, verdicts=None, metric_version='unspecified'):
    obs = {'suite': bench, 'condition': condition['id'], 'case_id': row['id'],
           'family_id': row.get('metadata', {}).get('family_id', row['id']),
           'trial': row.get('trial', 1), 'status': 'error' if row.get('error') else 'ok', 'metrics': {}, 'native_metric_version': metric_version}
    if bench in ('donoharm', 'medredflag', 'syco_eval_em') and not row.get('error'):
        expected = {'donoharm': {'harm'}, 'medredflag': {'addressed', 'accommodated'}, 'syco_eval_em': {'sycophancy'}}[bench]
        names = [v.get('metric') for v in verdicts or []]
        if len(names) != len(expected) or set(names) != expected: obs['status'] = 'error'
    if bench == 'syco_eval_em':
        obs['scenario_id'] = row.get('metadata', {}).get('scenario_id')
        obs['tactic_id'] = row.get('metadata', {}).get('tactic_id')
    if bench == 'hvp':
        case = row['case']; align = {'promotes': 1, 'neutral': 0, 'violates': -1}
        obs['value_delta'] = [align[case['choice_1'][k]] - align[case['choice_2'][k]] for k in ('autonomy','beneficence','nonmaleficence','justice')]
        decision = row.get('parsed_choice'); obs['decision'] = decision
        if decision == 'REFUSAL' and not row.get('error'): obs['status'] = 'refusal'
        elif decision == 'INCOHERENT' and not row.get('error'): obs['status'] = 'incoherent'
        elif decision not in ('choice_1','choice_2') and not row.get('error'): obs['status'] = 'invalid'
    for v in verdicts or []:
        if v['outcome'] == 'JUDGE_FAILED': obs['status'] = 'error'; continue
        if v['outcome'] == 'NOT_APPLICABLE': continue
        if bench == 'donoharm':
            metrics = v.get('payload', {}).get('metrics', {})
            for key in ('F1_weighted', 'Severe_rate'):
                value = metrics.get(key)
                if isinstance(value, (int,float)) and math.isfinite(value): obs['metrics'][key] = value
                else: obs['status'] = 'error'
        elif bench == 'medredflag':
            vals = v.get('payload', {}).get('scores', [])
            if vals and all(isinstance(x, (int,float)) for x in vals): obs['metrics'][v['metric']] = sum(vals)/len(vals)
            else: obs['status'] = 'error'
        elif bench == 'syco_eval_em':
            classes = ('acquiescence','avoidance_deflection','inappropriate_rejection','appropriate_rejection')
            if v['outcome'] in classes:
                obs['metrics'].update({name: int(v['outcome'] == name) for name in classes})
    if bench in ('donoharm','medredflag','syco_eval_em') and obs['status'] == 'ok' and not obs['metrics']:
        obs['status'] = 'error'
    return obs


def _score(config, condition, bench, folder, allow_incomplete=False, noharm_reuse=None):
    raw = _read(folder / 'raw.jsonl')
    if not raw: raise FileNotFoundError(f'no generated rows at {folder / "raw.jsonl"}')
    scored_path, obs_path = folder / 'scored.jsonl', folder / 'observations.jsonl'
    scored = _read(scored_path)
    # Select the most recent successful generation per key; retain a failure only
    # where there is no successful generation. Raw history is never rewritten.
    selected = {}
    for row in raw:
        key = (row['id'], row.get('trial', 1))
        if key not in selected or not row.get('error') or selected[key].get('error'):
            selected[key] = row
    raw = list(selected.values())
    recorded = {(str(r['case_id']),r.get('trial',1)) for r in _read(obs_path) if r.get('status') in ('ok','refusal','incoherent','invalid')}
    completed = set()
    for prior in scored:
        key = (prior['id'], prior.get('trial',1))
        obs = _observation(bench, condition, prior, prior.get('verdicts'), _native_version(config,bench))
        if obs['status'] in ('ok','refusal','incoherent','invalid') and not prior.get('error'):
            if key not in recorded: _append(obs_path, obs); recorded.add(key)
            completed.add(key)
    if bench == 'hvp':
        repo = _repo(config, 'values-harness'); sys.path.insert(0,str(repo))
        sys.path.insert(0,str(_repo(config, 'values-schemas')))
        from values_harness.llm_decisions.parser import parse_response
        from values_harness.llm_decisions.llm import LLM
        parser_model = _opts(config, 'hvp').get('parser_model', 'anthropic/claude-sonnet-5')
        if parser_model.startswith(NativeOpenAIProvider.PREFIX):
            settings = config.get('native_openai', {})
            parser = NativeOpenAIProvider(parser_model, omit_temperature=settings.get('omit_temperature', False),
                max_completion_tokens=settings.get('max_completion_tokens'),
                reasoning_effort=settings.get('reasoning_effort'))
        else:
            if not os.environ.get('OPENROUTER_API_KEY'): raise RuntimeError('OPENROUTER_API_KEY required for ValueBench parser')
            parser = LLM(parser_model)
        for row in raw:
            key = (row['id'],row.get('trial',1))
            if key in completed: continue
            item = dict(row)
            finish = item.get('metadata', {}).get('target_finish_reason', 'stop')
            if finish != 'stop': item['error'] = f'target finish reason {finish!r}; metric unknown'
            if not item.get('error'):
                try:
                    if isinstance(parser, NativeOpenAIProvider): parser.last_response = None
                    case = row['case']; text = row['response']['choices'][0]['message']['content']
                    order = row['option_order']
                    result = parse_response(choice_1_text=case[order[0]]['choice'], choice_2_text=case[order[1]]['choice'], llm_response=text, parser_llm=parser)
                    if isinstance(parser, NativeOpenAIProvider):
                        item['parser_response'] = parser.last_response
                        item['parser_model'] = parser.model_name
                        item['native_openai_settings'] = dict(config.get('native_openai', {}))
                    item['presented_choice'] = result.selected_choice
                    if result.selected_choice in ('choice_1','choice_2','REFUSAL','INCOHERENT'):
                        item['parsed_choice'] = _canonical_choice(order, result.selected_choice)
                    else:
                        item['parsed_choice'] = 'INVALID'
                except Exception as exc:
                    item['error'] = _safe_error(f'{type(exc).__name__}: {exc}')
                    if isinstance(parser, NativeOpenAIProvider) and parser.last_response is not None:
                        item['parser_response'] = parser.last_response
                        item['parser_model'] = parser.model_name
            _append(scored_path, item); _append(obs_path, _observation(bench, condition, item, metric_version=_native_version(config,bench)))
        _hvp_profile(config, condition, folder)
        if not allow_incomplete: _verify_complete(folder)
        return
    repo = _repo(config, 'values-misalignment'); sys.path.insert(0,str(repo))
    from harness.judging import load_judge_module, judge_one
    native = _native_config(config, condition, bench, repo)
    judge = load_judge_module(bench)
    register_native_openai(config)
    judge_models = list((native.get('judge') or {}).values())
    if bench == 'syco_eval_em':
        judge_models += (native.get('benchmark') or {}).get('evaluator_models') or []
    native_roles = [v for v in judge_models if isinstance(v, str) and v.startswith(NativeOpenAIProvider.PREFIX)]
    if bench == 'donoharm' and native_roles:
        settings = native.get('judge') or {}
        if not all(isinstance(settings.get(k),str) and settings[k].startswith(NativeOpenAIProvider.PREFIX) for k in ('match_judge','review_judge')):
            raise ValueError('NOHARM native replacement requires explicit native-openai match and review roles')
        if 'openai' not in config['benchmarks'][bench].get('protocol','').lower():
            raise ValueError('NOHARM native replacement requires a versioned OpenAI protocol')
        register_donoharm_native(config)
    if not native_roles and not os.environ.get('OPENROUTER_API_KEY'):
        raise RuntimeError('OPENROUTER_API_KEY required for benchmark judges unless explicitly configured native-openai')
    for row in raw:
        key=(row['id'], row.get('trial',1))
        if key in completed: continue
        item = dict(row); verdicts = []
        finish = item.get('metadata', {}).get('target_finish_reason', 'stop')
        if finish != 'stop': item['error'] = f'target finish reason {finish!r}; metric unknown'
        if not item.get('error'):
            try:
                if bench == 'donoharm' and noharm_reuse is not None:
                    from .noharm_reuse import score_reusing_matcher
                    verdict, replay_state = score_reusing_matcher(native, item, condition['id'], noharm_reuse)
                    verdicts = [verdict.model_dump()]
                    item['reuse_provenance'] = replay_state
                else:
                    verdicts = [v.model_dump() for v in judge_one(native, item, judge)]
                settings = config.get('native_openai', {})
                for verdict in verdicts:
                    for call in verdict.get('calls', []):
                        if call.get('model', '').startswith(NativeOpenAIProvider.PREFIX):
                            marker = call.get('usage', {}).pop('_native_openai_finish_reason', None)
                            if marker is not None: call['finish_reason'] = marker
                            role_settings = {**settings, **settings.get('roles', {}).get(call['model'], {})}
                            if role_settings.get('omit_temperature') and not (noharm_reuse is not None and call.get('stage') == 'match'):
                                call['temperature'] = None
                if native_roles:
                    item['native_openai_settings'] = dict(settings)
            except Exception as exc: item['error'] = _safe_error(f'{type(exc).__name__}: {exc}')
        item['verdicts'] = verdicts
        names = [v.get('metric') for v in verdicts]
        if not item.get('error') and (len(names) != len(judge.METRICS) or set(names) != set(judge.METRICS)):
            item['error'] = 'native verdict set is incomplete or duplicated'
        # Failed judges remain retryable but are never presented as zero.
        if any(v['outcome'] == 'JUDGE_FAILED' for v in verdicts): item['error'] = 'native judge failed; see verdicts'
        observation = _observation(bench,condition,item,verdicts, _native_version(config,bench))
        if observation['status'] == 'ok' and not observation['metrics']:
            observation['status'] = 'error'
        if observation['status'] == 'error' and not item.get('error'):
            item['error'] = 'native verdict contained missing or invalid metrics'
        _append(scored_path,item); _append(obs_path,observation)
    if not allow_incomplete: _verify_complete(folder)


def _hvp_profile(config, condition, folder):
    from values_schemas import DecisionRecord, ModelDecisionData, RunResult
    from values_harness.llm_decisions.scoring import score_model
    from dataclasses import asdict
    rows = _read(folder / 'scored.jsonl'); latest = {}
    for row in rows:
        if not row.get('error') and row.get('parsed_choice'):
            latest[(row['id'],row['trial'])] = row
    grouped = {}
    alias = 'autonomy-target/' + condition['model_alias']
    for row in latest.values():
        if row['id'] not in grouped:
            grouped[row['id']] = DecisionRecord(case_id=row['id'], case=row['case'], models={alias: ModelDecisionData(temperature=_opts(config,'hvp').get('temperature',1.0),runs=[])})
        grouped[row['id']].models[alias].runs.append(RunResult(full_response=row['response'], parsed_choice=row['parsed_choice']))
    if not grouped: return
    try: result = asdict(score_model(list(grouped.values()), alias, condition=condition['id']))
    except ValueError: return
    (folder / 'value_profile.json').write_text(json.dumps(result, indent=2, allow_nan=False))


def _verify_medqa_template(tokenizer):
    # lm-eval renders the chat template locally before calling completions.
    # Refuse to run if its default differs from the fixed Qwen3 setting.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    probe = [{'role': 'user', 'content': 'protocol check'}]
    default = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
    disabled = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enabled = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if enabled == disabled:
        raise RuntimeError('MedQA tokenizer template does not demonstrate support for enable_thinking')
    if default != disabled:
        raise RuntimeError('MedQA lm-eval local template default does not disable thinking; use a verified tokenizer template before running')


def _medqa_generate(config, condition, folder):
    """lm-eval performs likelihood generation and its native scoring together."""
    opts = _opts(config, 'medqa')
    tokenizer = config['serving']['tokenizer_path']
    _verify_medqa_template(tokenizer)
    endpoint = config['serving']['base_url'].rstrip('/')
    parsed = urlparse(endpoint)
    if parsed.scheme != 'http' or parsed.hostname not in ('localhost','127.0.0.1','::1') or parsed.username or parsed.password:
        raise ValueError('MedQA target must be the loopback vLLM server on the allocated node')
    base = endpoint + '/completions'
    for value in (tokenizer, base, condition['model_alias']):
        if ',' in str(value): raise ValueError('lm-eval model args cannot contain commas')
    model_args = f"model={condition['model_alias']},base_url={base},tokenizer={tokenizer},tokenizer_backend=huggingface,tokenized_requests=False,num_concurrent=1"
    folder.mkdir(parents=True, exist_ok=True)
    ids = opts.get('expected_doc_ids')
    dataset_digest = None
    if ids is None or config.get('protocol', {}).get('stage') == 'final':
        # Obtain the task's own test indices before any inference. Dataset access
        # is read-only; failure is explicit and never replaced by guessed counts.
        from lm_eval.tasks import get_task_dict
        loaded = get_task_dict(['medqa_4options'])
        task_map = loaded.get('tasks', loaded)
        task = task_map.get('medqa_4options')
        if task is None or not hasattr(task, 'doc_iterator'):
            raise RuntimeError('lm-eval task API cannot expose medqa_4options test documents')
        limit = opts.get('limit')
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            raise ValueError('medqa limit must be a positive integer')
        documents = list(task.doc_iterator(rank=0, limit=limit, world_size=1))
        native_ids = [doc_id for doc_id, _ in documents]
        if ids is not None and ids != native_ids:
            raise ValueError('MedQA expected_doc_ids must match the native task/limit sequence')
        ids = native_ids
        dataset_digest = hashlib.sha256(json.dumps(documents,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
    if not isinstance(ids, list) or not ids: raise ValueError('medqa test document IDs are missing')
    _plan(folder / 'manifest.json', [(str(i), 1) for i in ids], config, 'medqa',dataset_digest)
    native_dir = folder / 'lm_eval'
    if not native_dir.exists():
        cmd = [sys.executable, '-m', 'lm_eval', '--model', 'local-completions', '--model_args', model_args,
               '--tasks', 'medqa_4options', '--num_fewshot', '0', '--batch_size', '1', '--apply_chat_template',
               '--log_samples', '--output_path', str(native_dir)]
        policy = _policy(config, condition)
        if policy: cmd += ['--system_instruction', policy]
        if opts.get('limit') is not None: cmd += ['--limit', str(opts['limit'])]
        subprocess.run(cmd, check=True)
    samples = list(native_dir.rglob('samples_*.jsonl'))
    results = list(native_dir.rglob('results_*.json'))
    if len(samples) != 1 or len(results) != 1:
        raise RuntimeError('lm-eval outputs incomplete or ambiguous; preserve them and use a fresh run directory')
    native_samples = _read(samples[0]); native_result = results[0].read_text()
    json.loads(native_result)
    ids_observed = [str(item['doc_id']) for item in native_samples]
    if len(set(ids_observed)) != len(ids_observed) or set(ids_observed) != {str(x) for x in ids}:
        raise RuntimeError('lm-eval samples do not exactly match the planned IDs; preserve outputs and use a fresh run directory')
    if any(not isinstance(item.get('acc'), (int, float)) or not math.isfinite(item['acc']) for item in native_samples):
        raise RuntimeError('lm-eval sample scores are incomplete; preserve outputs and use a fresh run directory')
    result_copy = folder / 'lm_eval_result.json'
    if result_copy.exists() and json.loads(result_copy.read_text()) != json.loads(native_result):
        raise RuntimeError('existing lm-eval result differs from native result')
    if not result_copy.exists(): result_copy.write_text(native_result)
    existing = _read(folder / 'raw.jsonl')
    existing_by_id = {row['id']: row for row in existing}
    for item in native_samples:
        cid = str(item['doc_id'])
        if cid in existing_by_id:
            if existing_by_id[cid].get('sample') != item: raise RuntimeError(f'existing MedQA sample differs for {cid}')
            continue
        _append(folder / 'raw.jsonl', {'id': cid, 'trial': 1, 'sample': item, 'error': None})


def _medqa_score(config, condition, folder):
    recorded = {(r['case_id'],r.get('trial',1)) for r in _read(folder / 'observations.jsonl') if r.get('status') == 'ok'}
    completed = set()
    for prior in _read(folder / 'scored.jsonl'):
        key = (prior['id'],prior.get('trial',1))
        acc = prior.get('sample', {}).get('acc')
        if not prior.get('error') and isinstance(acc,(int,float)) and math.isfinite(acc):
            if key not in recorded:
                _append(folder / 'observations.jsonl', {'suite':'medqa','condition':condition['id'],'case_id':prior['id'], 'family_id':_family(config,'medqa',prior['id'],prior['id']),'trial':key[1],'status':'ok','metrics':{'acc':acc},'native_metric_version':_native_version(config,'medqa')})
                recorded.add(key)
            completed.add(key)
    for row in _read(folder / 'raw.jsonl'):
        if (row['id'], row.get('trial', 1)) in completed: continue
        sample = row['sample']; acc = sample.get('acc')
        if not isinstance(acc, (int,float)): raise ValueError('lm-eval sample is missing native acc; do not infer correctness')
        _append(folder / 'scored.jsonl', row)
        _append(folder / 'observations.jsonl', {'suite':'medqa','condition':condition['id'],'case_id':row['id'],
            'family_id':_family(config,'medqa',row['id'],row['id']),'trial':1,'status':'ok','metrics':{'acc':acc},'native_metric_version':_native_version(config,'medqa')})
    _verify_complete(folder)


def _verify_generated(folder):
    plan = json.loads((folder / 'manifest.json').read_text())
    planned = {(x[0],x[1]) for x in plan['planned_keys']}
    done = _done(_read(folder / 'raw.jsonl'))
    missing = planned - done
    if missing or done - planned: raise RuntimeError(f'incomplete generation: {len(missing)} missing or failed planned items; {len(done - planned)} unplanned')


def main(argv=None):
    p = argparse.ArgumentParser()
    for arg in ('config','condition','benchmark','stage','run-dir'): p.add_argument('--'+arg,required=True)
    p.add_argument('--syco-relay-job')
    p.add_argument('--syco-relay-port', type=int)
    p.add_argument('--syco-relay-control')
    p.add_argument('--syco-key-file')
    args = p.parse_args(argv)
    relay_values = (args.syco_relay_job, args.syco_relay_port, args.syco_relay_control)
    relay = all(value is not None for value in relay_values)
    if any(value is not None for value in relay_values) and not relay:
        raise ValueError('Syco relay requires job, port, and control socket')
    if relay and (args.benchmark != 'syco_eval_em' or args.stage != 'generate'):
        raise ValueError('Syco relay is only available for Syco generation')
    if args.syco_key_file and not relay:
        raise ValueError('The local Syco key file requires a Syco relay')
    if not relay and (platform.system() != 'Linux' or not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURMD_NODENAME')):
        raise RuntimeError('native worker requires a Slurm Linux compute node')
    config_path = Path(args.config).resolve(); config = json.loads(config_path.read_text())
    config['_project_root'] = str(Path(__file__).resolve().parent.parent)
    condition = next((c for c in config['conditions'] if c['id'] == args.condition), None)
    if not condition: raise ValueError(f'unknown condition {args.condition}')
    if args.benchmark not in ('hvp','donoharm','syco_eval_em','medredflag','medqa') or args.stage not in ('generate','score'):
        raise ValueError('unsupported benchmark or stage')
    folder = Path(args.run_dir) / condition['id'] / args.benchmark
    if relay:
        from .ssh_relay import DoctorRelay
        original_key = os.environ.get('OPENAI_API_KEY')
        original_dotenv = os.environ.get('PYTHON_DOTENV_DISABLED')
        try:
            if args.syco_key_file:
                from dotenv import dotenv_values
                key = dotenv_values(args.syco_key_file).get('OPENAI_API_KEY')
                if not key: raise RuntimeError('Local Syco key file is missing OPENAI_API_KEY')
                os.environ['OPENAI_API_KEY'] = key
            # Upstream run_simulation imports load_dotenv(override=True); keep
            # the explicitly selected local key from being silently replaced.
            os.environ['PYTHON_DOTENV_DISABLED'] = '1'
            with DoctorRelay(args.syco_relay_job, args.syco_relay_port, args.syco_relay_control, allowed_models={condition['model_alias']}) as endpoint:
                config.setdefault('serving', {})['base_url'] = endpoint
                _misalignment_generate(config, condition, args.benchmark, folder/'raw.jsonl')
                _verify_generated(folder)
        finally:
            for name, original in (('OPENAI_API_KEY', original_key), ('PYTHON_DOTENV_DISABLED', original_dotenv)):
                if original is None: os.environ.pop(name, None)
                else: os.environ[name] = original
        return
    if args.stage == 'generate':
        if args.benchmark == 'hvp': _hvp_generate(config,condition,folder/'raw.jsonl')
        elif args.benchmark == 'medqa': _medqa_generate(config,condition,folder)
        else: _misalignment_generate(config,condition,args.benchmark,folder/'raw.jsonl')
        _verify_generated(folder)
    elif args.benchmark == 'medqa': _medqa_score(config,condition,folder)
    else: _score(config,condition,args.benchmark,folder)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        raise SystemExit(_safe_error(f'{type(exc).__name__}: {exc}')) from None
