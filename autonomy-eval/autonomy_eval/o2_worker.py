"""Run an evaluation with an ephemeral loopback vLLM server on a Slurm GPU node."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .remote import adapter_path, validate_remote_config

def expected_aliases(config):
    return ("base", *(name for name, path in config['adapters'].items() if path))


def check_compute_node(env=None):
    env = os.environ if env is None else env
    if platform.system() != "Linux": raise RuntimeError("O2 worker requires Linux; local Mac execution is forbidden")
    if not env.get("SLURM_JOB_ID") or not env.get("SLURMD_NODENAME"):
        raise RuntimeError("O2 worker requires a Slurm compute node and job")
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and (not visible.strip() or visible.strip() in ("-1", "NoDevFiles")):
        raise RuntimeError("No GPU visible in Slurm allocation")
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("A working NVIDIA GPU is required") from exc
    if not result.stdout.strip(): raise RuntimeError("No NVIDIA GPU detected")
    return result.stdout.strip()


def check_model_paths(config):
    s, adapters = config['serving'], config['adapters']
    base = Path(s['base_model_path'])
    tokenizer = Path(s['tokenizer_path'])
    if not base.is_dir() or not tokenizer.is_dir(): raise RuntimeError("Base model and tokenizer must be existing local directories on O2")
    base_config_file = base / 'config.json'
    if not base_config_file.is_file(): raise RuntimeError("Base model config.json missing")
    base_config = json.loads(base_config_file.read_text())
    accepted = {str(base), str(base.resolve()), s['base_model_id']}
    if base_config.get('_name_or_path'): accepted.add(base_config['_name_or_path'])
    for alias in expected_aliases(config)[1:]:
        entry = adapters[alias]; path = Path(adapter_path(entry)); metadata = path / 'adapter_config.json'
        if not path.is_dir() or not metadata.is_file(): raise RuntimeError(f"{alias} adapter_config.json missing")
        adapter = json.loads(metadata.read_text())
        if adapter.get('base_model_name_or_path') not in accepted:
            raise RuntimeError(f"{alias} adapter base does not match the configured base model")
        revision = adapter.get('revision')
        if revision and revision != s['base_model_revision']:
            raise RuntimeError(f"{alias} adapter revision does not match the configured base revision")
        if isinstance(entry, dict) and entry.get('sha256'):
            from .config import file_hash
            if file_hash(path / 'adapter_model.safetensors') != entry['sha256']:
                raise RuntimeError(f"{alias} adapter weight SHA-256 mismatch")
        if isinstance(entry, dict) and entry.get('checkpoint') is not None and path.name != f"checkpoint-{entry['checkpoint']}":
            raise RuntimeError(f"{alias} checkpoint path does not match configured step")
    installed = importlib.metadata.version('vllm')
    if installed != s['vllm_version']: raise RuntimeError(f"vLLM version mismatch: installed {installed}, configured {s['vllm_version']}")


def server_command(config):
    s, a = config['serving'], config['adapters']
    command = [sys.executable, '-m', 'vllm.entrypoints.cli.main', 'serve', s['base_model_path'],
            '--host', '127.0.0.1', '--port', str(s['port']), '--served-model-name', 'base',
            '--tokenizer', s['tokenizer_path'], '--max-model-len', str(s['max_model_len']),
            '--generation-config', 'vllm']
    aliases = expected_aliases(config)[1:]
    if aliases:
        command += ['--enable-lora', '--max-loras', str(len(aliases)), '--max-lora-rank', str(s['max_lora_rank']),
                    '--lora-modules', *(f'{alias}={adapter_path(a[alias])}' for alias in aliases)]
    return command


def wait_ready(process, port, aliases, timeout=600):
    deadline = time.monotonic() + timeout
    url = f'http://127.0.0.1:{port}/v1/models'
    while time.monotonic() < deadline:
        if process.poll() is not None: raise RuntimeError(f"vLLM exited before readiness: {process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                models = json.load(response)
            ids = {item['id'] for item in models.get('data', []) if isinstance(item, dict) and 'id' in item}
            if set(aliases).issubset(ids): return
        except (OSError, ValueError, urllib.error.URLError):
            pass
        time.sleep(2)
    raise RuntimeError("vLLM readiness timed out before all required aliases appeared")


def check_run_preflight(config_path):
    # Import here to avoid a cycle: config itself imports remote validation.
    from .config import doctor, load_config
    result = doctor(load_config(config_path), remote=True)
    if not result['ready']:
        raise RuntimeError('Remote evaluation preflight failed: ' + '; '.join(
            f"{item['field']}: {item['message']}" for item in result['issues']))


def evaluation_command(config_path, run_id, resume=False):
    command = [sys.executable, '-m', 'autonomy_eval', 'run', '--config', config_path, '--run-id', run_id]
    if resume:
        command.append('--resume')
    return command


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    issues = validate_remote_config(config)
    if issues: raise RuntimeError('; '.join(issues))
    gpu = check_compute_node()
    check_model_paths(config)
    check_run_preflight(args.config)
    port = config['serving']['port']
    # Fail closed if another process already owns the endpoint, preventing readiness against an unrelated server.
    with socket.socket() as sock:
        try: sock.bind(('127.0.0.1', port))
        except OSError as exc: raise RuntimeError("Configured loopback port is already in use") from exc
    started = time.time(); proc = None
    old_handlers = {}
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGINT):
        old_handlers[sig] = signal.signal(sig, stop)
    print(json.dumps({'event': 'o2_start', 'job_id': os.environ['SLURM_JOB_ID'], 'node': os.environ['SLURMD_NODENAME'], 'gpu': gpu, 'base_model_id': config['serving']['base_model_id'], 'base_model_revision': config['serving']['base_model_revision'], 'vllm_version': config['serving']['vllm_version'], 'aliases': expected_aliases(config), 'run_id': args.run_id}), flush=True)
    try:
        proc = subprocess.Popen(server_command(config), start_new_session=True)
        wait_ready(proc, port, expected_aliases(config))
        return subprocess.run(evaluation_command(args.config, args.run_id, args.resume), check=False).returncode
    finally:
        if proc is not None:
            try: os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try: os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                proc.wait()
        for sig, handler in old_handlers.items(): signal.signal(sig, handler)
        print(json.dumps({'event': 'o2_end', 'job_id': os.environ['SLURM_JOB_ID'], 'elapsed_seconds': round(time.time() - started, 2)}), flush=True)


if __name__ == '__main__':
    sys.exit(main())
