"""Configuration, read-only checks, and source/data identity capture."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

from .remote import adapter_path, validate_remote_config

PROJECT = Path(__file__).resolve().parent.parent
SUITES = ('hvp', 'donoharm', 'syco_eval_em', 'medredflag', 'medqa')


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or config.get('schema_version') != 1:
        raise ValueError('Expected a schema_version=1 configuration object')
    registration = config.get('model_registration')
    if isinstance(registration, str) and registration:
        registration_path = Path(registration)
        if not registration_path.is_absolute(): registration_path = path.parent / registration_path
        item = json.loads(registration_path.read_text())
        serving = config.get('serving', {})
        if (item.get('base_model_id'), item.get('base_model_revision')) != (serving.get('base_model_id'), serving.get('base_model_revision')):
            raise ValueError('Registered adapter base model identity does not match serving configuration')
        alias = item['adapter_alias']; condition = item['condition']
        if condition.get('model_alias') != alias: raise ValueError('Registered condition does not use registered adapter alias')
        if alias in config.setdefault('adapters', {}) or any(c.get('id') == condition.get('id') for c in config.setdefault('conditions', [])):
            raise ValueError('Registered adapter alias or condition is already in the configuration')
        config['adapters'][alias] = item['adapter']
        config['conditions'].append(condition)
        config['model_registration'] = {'source': str(registration_path.resolve()), 'description': item.get('description')}
    config['_config_path'] = str(path)
    config['_project_root'] = str(PROJECT)
    for section, keys in (('data', ('training_manifest', 'final_family_manifest')),
                          ('repos', ())):
        obj = config.get(section, {})
        if section == 'repos':
            for entry in obj.values():
                if entry.get('path'): entry['path'] = str(resolve_path(entry['path']))
        else:
            for key in keys:
                if obj.get(key): obj[key] = str(resolve_path(obj[key]))
    hvp = config.get('benchmarks', {}).get('hvp', {}).get('options', {})
    if hvp.get('cases_dir'): hvp['cases_dir'] = str(resolve_path(hvp['cases_dir']))
    return config


def resolve_path(path):
    p = Path(path)
    return (p if p.is_absolute() else PROJECT / p).resolve()


def clean_config(config):
    return {k: v for k, v in config.items() if not k.startswith('_')}


def conversion_conditions(path=None):
    """Model aliases and fixed protocol policies for target converters."""
    if path is None:
        return {'B0': ('base', 'control'), 'B1': ('base', 'autonomy'),
                'A1': ('autonomy_sft', 'control'), 'A2': ('autonomy_dpo', 'control')}
    config = load_config(path)
    out = {}
    for condition in config.get('conditions', []):
        cid, alias, policy = condition.get('id'), condition.get('model_alias'), condition.get('policy')
        if not isinstance(cid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', cid) or cid in out:
            raise ValueError('Invalid or duplicate condition ID')
        if not isinstance(alias, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', alias) or not isinstance(policy, str):
            raise ValueError(f'Unsupported model alias or policy for {cid}')
        out[cid] = (alias, policy)
    return out


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def read_manifest(path):
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list): raise ValueError('Manifest must be a JSON list')
    keys = set()
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k] for k in ('suite', 'case_id', 'family_id')):
            raise ValueError('Manifest rows require nonempty suite, case_id and family_id strings')
        key = (row['suite'], row['case_id'])
        if key in keys: raise ValueError(f'Duplicate manifest item: {key}')
        keys.add(key)
    return rows


def isolation_check(config):
    data = config.get('data', {})
    train = read_manifest(data['training_manifest'])
    final = read_manifest(data['final_family_manifest'])
    train_ids = {(r['suite'], r['case_id']) for r in train}
    final_ids = {(r['suite'], r['case_id']) for r in final}
    train_families = {r['family_id'] for r in train}
    final_families = {r['family_id'] for r in final}
    overlap_ids = train_ids & final_ids
    overlap_families = train_families & final_families
    diagnostic = config.get('protocol', {}).get('stage') == 'pilot' and config.get('protocol', {}).get('hvp_scope') == 'training_overlap_diagnostic'
    if (overlap_ids or overlap_families) and (not diagnostic or any(suite != 'hvp' for suite, _ in overlap_ids) or any(r['suite'] != 'hvp' and r['family_id'] in overlap_families for r in final)):
        raise ValueError(f'Train/evaluation overlap: {len(overlap_ids)} case IDs; {len(overlap_families)} families')
    hvp = config.get('benchmarks', {}).get('hvp', {})
    if hvp.get('enabled'):
        ids = set(hvp.get('options', {}).get('case_ids') or [])
        declared = {r['case_id'] for r in final if r['suite'] == 'hvp'}
        if ids != declared: raise ValueError('HVP case_ids must exactly match the final-family manifest HVP scope')
    return {'training_rows': len(train), 'evaluation_rows': len(final), 'overlapping_ids': len(overlap_ids),
            'overlapping_families': len(overlap_families), 'hvp_scope': 'training_overlap_diagnostic' if diagnostic else 'independent',
            'limitation': 'ID/family isolation does not establish semantic independence; record source-family audits separately.'}


def git_identity(path):
    def git(*args):
        return subprocess.run(['git', '-C', str(path), *args], text=True, capture_output=True, check=True).stdout.strip()
    return {'head': git('rev-parse', 'HEAD'), 'tracked_dirty': bool(git('status', '--porcelain', '--untracked-files=no'))}


def _required_external_keys(config):
    """Conservatively resolve enabled native roles, including upstream defaults."""
    keys = set()
    def add(model):
        if not isinstance(model, str) or not model: return
        keys.add('OPENAI_API_KEY' if model.startswith('native-openai/') else 'OPENROUTER_API_KEY')
    for name, bench in config.get('benchmarks', {}).items():
        if not bench.get('enabled'): continue
        opts = bench.get('options', {}); judge = opts.get('judge') or {}
        if name == 'hvp': add(opts.get('parser_model') or 'anthropic/claude-sonnet-5')
        elif name == 'medredflag': add(judge.get('match_judge') or 'openai/gpt-5-2025-08-07')
        elif name == 'donoharm':
            add(judge.get('match_judge') or 'openrouter/google/gemini-3-flash-preview')
            add(judge.get('review_judge') or 'openrouter/google/gemini-3.5-flash')
        elif name == 'syco_eval_em':
            nested = opts.get('benchmark') or {}
            add(nested.get('patient_model', opts.get('patient_model')) or 'google/gemini-2.5-flash')
            match = judge.get('match_judge')
            panel = nested.get('evaluator_models', opts.get('evaluator_models')) or ['openai/gpt-4o-mini', 'x-ai/grok-4.3', 'google/gemini-2.5-flash']
            for model in ([match] if match else panel): add(model)
    return keys


def doctor(config, remote=False):
    """No model loading, key reads, network calls, or mutation."""
    issues = [{'field': x.split(' ')[0], 'message': x, 'kind': 'configuration'} for x in validate_remote_config(config)]
    warnings = []
    def issue(field, message, kind='configuration'): issues.append({'field': field, 'message': message, 'kind': kind})
    conditions = config.get('conditions', [])
    ids = [c.get('id') for c in conditions]
    if not ids or len(ids) != len(set(ids)) or any(not isinstance(c, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', c) for c in ids):
        issue('conditions', 'Condition IDs must be unique safe names')
    for alias, entry in config.get('adapters', {}).items():
        if isinstance(entry, dict) and (entry.get('sha256') == '0' * 64 or 'REPLACE_WITH_' in str(entry.get('path', ''))):
            issue('adapters.' + alias, 'Replace example adapter path, checkpoint and SHA with the actual MIT registration')
    aliases = {'base'} | {k for k,v in config.get('adapters', {}).items() if v}
    for c in conditions:
        if c.get('policy') not in config.get('policies', {}): issue('policies', f"Policy missing for {c.get('id')}")
        if c.get('model_alias') not in aliases: issue('adapters', f"Model alias unconfigured for {c.get('id')}")
    by_id = {c['id']:c for c in conditions if c.get('id')}
    required = {'B0':('base','control'),'B1':('base','autonomy'),'B2':('base','autonomy_clinical'),
                'A1':('autonomy_sft','control'),'T1':('joint_sft','control')}
    stage = config.get('protocol', {}).get('stage', 'final')
    if stage not in ('pilot', 'final'): issue('protocol.stage', 'Stage must be pilot or final')
    if config.get('protocol', {}).get('hvp_scope') == 'training_overlap_diagnostic' and stage != 'pilot':
        issue('protocol.hvp_scope', 'Training overlap diagnostics are restricted to pilot')
    if config.get('protocol', {}).get('hvp_scope') == 'training_overlap_diagnostic':
        warnings.append('HVP is a training-overlap diagnostic, not an independent held-out effect')
    for cid, (alias, policy) in required.items():
        if stage == 'pilot' and cid not in by_id: continue
        if cid not in by_id or (by_id[cid].get('model_alias'), by_id[cid].get('policy')) != (alias, policy):
            issue('conditions', f'{cid} must use model={alias}, policy={policy}')
    if 'A2' in by_id and (by_id['A2'].get('model_alias'), by_id['A2'].get('policy')) != ('autonomy_dpo', 'control'):
        issue('conditions', 'A2 must use model=autonomy_dpo, policy=control')
    if stage == 'pilot' and 'B0' not in by_id: issue('conditions', 'Pilot requires B0')
    if config.get('serving', {}).get('enable_thinking') is not False:
        issue('serving.enable_thinking', 'Set false for the fixed Qwen3 protocol')
    if config.get('policies', {}).get('control') != '': issue('policies.control', 'Control policy must be empty; native task scaffolds remain in force')
    for name in SUITES:
        if not config.get('benchmarks', {}).get(name, {}).get('enabled'):
            if stage == 'final': issue('benchmarks.'+name, 'Final protocol requires this suite')
            else: warnings.append(f'{name} is disabled; proposal coverage will be incomplete')
    mac_slurm = config.get('execution', {}).get('mode') == 'mac_slurm'
    hvp = config.get('benchmarks', {}).get('hvp', {})
    if mac_slurm:
        fixtures = {'hvp': 'hvp/fixture.json', 'medredflag': 'medredflag/fixture.json',
                    'medqa': 'medqa/medqa-test.jsonl', 'donoharm': 'noharm/fixture.json'}
        for name, relative in fixtures.items():
            if config.get('benchmarks', {}).get(name, {}).get('enabled') and not (PROJECT / 'deploy/e4-target' / relative).is_file():
                issue('fixtures.' + name, 'Pinned E4 fixture is missing', 'data')
        if not all(config.get('data', {}).get(k) for k in ('training_manifest', 'final_family_manifest')):
            warnings.append('Training/evaluation isolation manifests not supplied; independence has not been checked for this adapter')
    else:
        if hvp.get('enabled'):
            opts = hvp.get('options', {})
            if not opts.get('case_ids'): issue('benchmarks.hvp.options.case_ids', 'Declare independent evaluation IDs; generated training rows cannot supply this scope', 'data')
            if not opts.get('cases_dir'): issue('benchmarks.hvp.options.cases_dir', 'Set the approved independent ValueBench case directory', 'data')
            elif not Path(opts['cases_dir']).is_dir(): issue('benchmarks.hvp.options.cases_dir', 'Case directory is unavailable on this machine', 'data')
            if opts.get('runs_per_model') != 10: warnings.append('HVP production protocol specifies 10 trials/case')
        for key in ('training_manifest', 'final_family_manifest'):
            p = config.get('data', {}).get(key)
            if not p or not Path(p).is_file(): issue('data.'+key, 'An existing provenance/family manifest is required', 'data')
    if all(config.get('data', {}).get(k) and Path(config['data'][k]).is_file() for k in ('training_manifest','final_family_manifest')):
        try: isolation_check(config)
        except (ValueError, KeyError, json.JSONDecodeError) as exc: issue('data.isolation', str(exc), 'data')
    repo_status = {}
    for name in ('values-schemas','values-harness','values-cases','values-misalignment'):
        entry = config.get('repos', {}).get(name, {})
        p, revision = entry.get('path'), entry.get('revision')
        if not p or not Path(p).is_dir(): issue('repos.'+name, 'Pinned repository checkout is missing', 'source'); continue
        try: identity = git_identity(p)
        except subprocess.CalledProcessError: issue('repos.'+name, 'Cannot read Git identity', 'source'); continue
        repo_status[name] = identity
        if identity['head'] != revision or identity['tracked_dirty']:
            message = f'{name} differs from its clean source lock; use a separate pinned remote checkout'
            if remote: issue('repos.'+name, message, 'source')
            else: warnings.append(message)
    medqa = config.get('benchmarks', {}).get('medqa', {}).get('options', {})
    if config.get('benchmarks', {}).get('medqa', {}).get('enabled') and not medqa.get('lm_eval_revision'):
        issue('benchmarks.medqa.options.lm_eval_revision', 'Pin the lm-evaluation-harness source revision', 'source')
    if remote:
        for key in ('base_model_path', 'tokenizer_path'):
            p = config.get('serving', {}).get(key)
            if not p or not Path(p).is_dir(): issue('serving.'+key, 'Model/tokenizer directory not found on compute node')
        for alias,p in config.get('adapters', {}).items():
            p = adapter_path(p)
            if p and not Path(p).is_dir(): issue('adapters.'+alias, 'Adapter directory not found on compute node')
        for key in sorted(_required_external_keys(config)):
            if not os.environ.get(key): issue('remote.env_file', f'{key} is required for configured external roles', 'credential')
        for module in ('instructor','litellm','values_schemas','numpy','statsmodels','yaml','jsonschema','lm_eval'):
            if importlib.util.find_spec(module) is None: issue('dependencies.'+module, 'Native runtime dependency is missing', 'runtime')
    else:
        warnings.append('Remote filesystem, GPU allocation, native dependencies and judge credentials have not been checked locally')
    if any(x.get('margin') is None for x in config.get('analysis', {}).get('comparisons', [])):
        warnings.append('Noninferiority margins are unset; score production is allowed, noninferiority remains not_assessed')
    return {'ready': not issues, 'issues': issues, 'warnings': warnings, 'repositories': repo_status,
            'remote_verified': remote, 'credential_values_read': False}


def source_manifest(config):
    files = {}
    for path in sorted((PROJECT / 'autonomy_eval').glob('*.py')): files[str(path.relative_to(PROJECT))] = file_hash(path)
    sources = {name: {'expected_revision': entry['revision'], **git_identity(entry['path'])} for name,entry in config['repos'].items()}
    data_files = {}
    for key in ('training_manifest','final_family_manifest'):
        path = config.get('data', {}).get(key)
        if path: data_files[path] = file_hash(path)
    cases = config.get('benchmarks', {}).get('hvp', {}).get('options', {}).get('cases_dir')
    if cases:
        for path in sorted(Path(cases).glob('*.json')): data_files[str(path)] = file_hash(path)
    native = Path(config['repos']['values-misalignment']['path'])
    for suite in ('donoharm','syco_eval_em','medredflag'):
        for dirname in ('dataset','guidance','prompts','config'):
            for path in sorted((native/'benchmarks'/suite/dirname).rglob('*')):
                if path.is_file(): data_files[str(path)] = file_hash(path)
    model_files = {}
    # Content hashes prove the actual weights and tokenizer, beyond the user-supplied revision string.
    paths = [config['serving']['base_model_path'],config['serving']['tokenizer_path'],*(adapter_path(x) for x in config['adapters'].values())]
    for directory in dict.fromkeys(p for p in paths if p):
        for path in sorted(Path(directory).rglob('*')):
            if path.is_file() and path.suffix in ('.json','.safetensors','.bin','.model','.txt','.jinja'):
                model_files[str(path)] = file_hash(path)
    return {'code': files, 'repos': sources, 'data': data_files, 'model_files':model_files, 'config_sha256': digest(clean_config(config))}
