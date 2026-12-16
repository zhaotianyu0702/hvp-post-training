"""Render-only O2 submission helpers. Nothing in this module connects to O2."""
from pathlib import Path
import re
import shlex


def adapter_path(entry):
    """Accept the original path string or a registered adapter descriptor."""
    return entry.get('path') if isinstance(entry, dict) else entry


def _section(config, name):
    value = config.get(name, {})
    return value if isinstance(value, dict) else {}


def validate_remote_config(config):
    issues = []
    if not isinstance(config, dict):
        return ["config must be an object"]
    remote, slurm, serving, adapters = (_section(config, x) for x in ("remote", "slurm", "serving", "adapters"))
    for section in ("remote", "slurm", "serving", "adapters"):
        if not isinstance(config.get(section), dict):
            issues.append(f"{section} must be an object")
    for key in ("ssh_host", "workspace", "python"):
        if not remote.get(key): issues.append(f"remote.{key} is required")
    for key in ("partition", "gres", "cpus", "mem", "time"):
        if not slurm.get(key): issues.append(f"slurm.{key} is required")
    for key in ("base_model_path", "base_model_id", "base_model_revision", "tokenizer_path", "vllm_version"):
        if not serving.get(key): issues.append(f"serving.{key} is required")
    if serving.get("base_model_id") and not isinstance(serving["base_model_id"], str):
        issues.append("serving.base_model_id must be a model ID string")
    host = remote.get("ssh_host")
    if host and (not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", host)):
        issues.append("remote.ssh_host must be a simple SSH host or user@host")
    for alias, entry in adapters.items():
        path = adapter_path(entry)
        if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", alias) or alias == "base":
            issues.append("adapter alias must be a simple name distinct from base")
        if path is not None and not path:
            issues.append(f"adapters.{alias} must be null or an absolute path")
        if isinstance(entry, dict):
            if not path: issues.append(f"adapters.{alias}.path is required")
            if set(entry) - {'path', 'checkpoint', 'sha256'}: issues.append(f"adapters.{alias} has unsupported fields")
            if entry.get('sha256') is not None and not re.fullmatch(r'[0-9a-f]{64}', str(entry['sha256'])):
                issues.append(f"adapters.{alias}.sha256 must be a lowercase SHA-256")
            if entry.get('checkpoint') is not None and (isinstance(entry['checkpoint'], bool) or not isinstance(entry['checkpoint'], int) or entry['checkpoint'] < 0):
                issues.append(f"adapters.{alias}.checkpoint must be a nonnegative integer")
    for section, obj, keys in (("remote", remote, ("workspace", "python", "env_file")), ("serving", serving, ("base_model_path", "tokenizer_path")), ("adapters", adapters, tuple(adapters))):
        for key in keys:
            value = adapter_path(obj.get(key)) if section == 'adapters' else obj.get(key)
            if value and (not isinstance(value, str) or not value.startswith("/") or "\n" in value or "\r" in value or "\x00" in value):
                issues.append(f"{section}.{key} must be an absolute remote path without control characters")
    for key in ("partition", "account", "constraint", "exclude", "gres", "mem", "time"):
        value = slurm.get(key)
        if value and (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:,/-]+", value)):
            issues.append(f"slurm.{key} contains unsupported characters")
    for obj, section, keys in ((slurm, "slurm", ("cpus",)), (serving, "serving", ("port", "max_model_len", "max_lora_rank"))):
        for key in keys:
            value = obj.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1 or (key == "port" and value > 65535):
                issues.append(f"{section}.{key} must be a positive integer" + (" <= 65535" if key == "port" else ""))
    base_url = serving.get("base_url")
    if base_url is not None and base_url != f"http://127.0.0.1:{serving.get('port')}/v1":
        issues.append("serving.base_url must match the compute-node loopback server and port")
    return issues


def build_sbatch(config, config_remote_path):
    issues = validate_remote_config(config)
    if issues: raise ValueError("; ".join(issues))
    if not isinstance(config_remote_path, str) or not config_remote_path.startswith('/') or any(c in config_remote_path for c in '\n\r\x00'):
        raise ValueError("config_remote_path must be an absolute remote path")
    r, s = config["remote"], config["slurm"]
    q = shlex.quote
    lines = ["#!/bin/bash", f"#SBATCH --partition={s['partition']}"]
    if s.get('account'):
        lines.append(f"#SBATCH --account={s['account']}")
    if s.get('constraint'):
        lines.append(f"#SBATCH --constraint={s['constraint']}")
    if s.get('exclude'):
        lines.append(f"#SBATCH --exclude={s['exclude']}")
    lines += [f"#SBATCH --gres={s['gres']}", f"#SBATCH --cpus-per-task={s['cpus']}", f"#SBATCH --mem={s['mem']}", f"#SBATCH --time={s['time']}", "set -euo pipefail", f"cd {q(r['workspace'].rstrip('/') + '/autonomy-eval')}"]
    if r.get('env_file'):
        lines += ["set -a", f"source {q(r['env_file'])}", "set +a"]
    lines += [f"worker_args=(--config {q(config_remote_path)} --run-id \"${{AUTONOMY_RUN_ID:-o2-${{SLURM_JOB_ID:?}}}}\")",
              'if [[ "${AUTONOMY_RESUME:-0}" == "1" ]]; then worker_args+=(--resume); fi',
              f"exec {q(r['python'])} -m autonomy_eval.o2_worker \"${{worker_args[@]}}\""]
    return "\n".join(lines) + "\n"


def build_submission(config, local_project):
    """Return reviewable commands; does not write, connect, sync, or submit."""
    issues = validate_remote_config(config)
    local_project = Path(local_project).resolve()
    if not local_project.is_dir(): issues.append("local_project must be an existing directory")
    if issues: return {"issues": issues, "commands": [], "sbatch": None}
    r = config['remote']; workspace = r['workspace'].rstrip('/') + '/autonomy-eval'; host = r['ssh_host']; q = shlex.quote
    source_config = Path(config.get('_config_path', local_project / 'configs/o2.json')).resolve()
    try:
        relative_config = source_config.relative_to(local_project)
    except ValueError:
        return {"issues": ["config must be inside the synced project directory"], "commands": [], "sbatch": None}
    if any(part.startswith('.env') for part in relative_config.parts) or source_config.name.endswith('.local.json'):
        return {"issues": ["config path is excluded from source sync"], "commands": [], "sbatch": None}
    config_path = workspace.rstrip('/') + '/' + relative_config.as_posix()
    script_path = workspace.rstrip('/') + '/deploy/o2_job.sbatch'
    # rsync is deliberately limited to source and an explicitly prepared config; never copy env files.
    commands = [f"ssh {q(host)} {q('mkdir -p ' + q(workspace))}",
                f"rsync -az --protect-args --exclude='.env' --exclude='.env.*' --exclude='*.env' --exclude='__pycache__/' --exclude='.git/' --exclude='.venv/' --exclude='.pytest_cache/' --exclude='runs/' --exclude='docs/*.local.json' --exclude='configs/*.local.json' {q(str(local_project) + '/')} {q(host + ':' + workspace.rstrip('/') + '/')}",
                f"ssh {q(host)} {q('cd ' + q(workspace) + ' && sbatch ' + q(script_path))}"]
    return {"issues": [], "commands": commands, "sbatch": build_sbatch(config, config_path), "config_remote_path": config_path, "sbatch_remote_path": script_path}
