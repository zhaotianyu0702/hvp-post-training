#!/usr/bin/env bash
set -euo pipefail

# Start inside an already allocated GPU job; this script never requests one.
if [[ $# != 5 ]]; then
  echo 'Usage: serve-target.sh INSTALL_DIR MODEL_DIR NONTHINKING_TOKENIZER_DIR PORT RUN_DIR' >&2
  exit 2
fi
install_root=$1 model_dir=$2 tokenizer_dir=$3 port=$4 run_dir=$5
for path in "$install_root" "$model_dir" "$tokenizer_dir" "$run_dir"; do
  [[ $path == /* ]] || { echo 'All directory paths must be absolute.' >&2; exit 2; }
done
[[ -n ${SLURM_JOB_ID:-} ]] || { echo 'Run inside a GPU allocation, not on a login node.' >&2; exit 1; }
[[ -n ${CUDA_VISIBLE_DEVICES:-} && ${CUDA_VISIBLE_DEVICES} != -1 ]] || { echo 'CUDA_VISIBLE_DEVICES must identify the allocated GPU.' >&2; exit 1; }
[[ -f $install_root/install.status && $(cat "$install_root/install.status") == complete ]] || { echo 'Installation is not complete.' >&2; exit 1; }
[[ -f $model_dir/config.json && -f $tokenizer_dir/tokenizer_config.json && -f $tokenizer_dir/template-provenance.json ]] || { echo 'Missing model config or derived tokenizer/provenance.' >&2; exit 1; }
[[ $port =~ ^[0-9]+$ ]] && (( port >= 1024 && port <= 65535 )) || { echo 'Port must be 1024–65535.' >&2; exit 2; }
mkdir -p "$run_dir"
[[ ! -e $run_dir/target-provenance.json ]] || { echo 'Use a new run directory.' >&2; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$install_root/cache/huggingface" VLLM_CACHE_ROOT="$install_root/cache/vllm"
[[ $SLURM_JOB_ID =~ ^[0-9]+$ ]] || { echo "Invalid Slurm job ID" >&2; exit 1; }
job_tmp="/tmp/capstone-eval-$SLURM_JOB_ID"
umask 077
mkdir -p -m 700 "$job_tmp"
chmod 700 "$job_tmp"
export TMPDIR="$job_tmp" VLLM_RPC_BASE_PATH="$job_tmp"
"$install_root/venv/bin/python" - "$model_dir" "$tokenizer_dir" "$port" "$run_dir/target-provenance.json" <<'PY'
import datetime, hashlib, importlib.metadata, json, os, pathlib, sys
model, tokenizer, port, out = sys.argv[1:]
config = json.loads((pathlib.Path(model)/'config.json').read_text())
if config.get('max_position_embeddings', 0) < 32768 or config.get('rope_scaling') is not None or config.get('torch_dtype') != 'bfloat16':
    raise SystemExit('Pinned model native context, rope scaling or dtype does not match 32k protocol.')
def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
tokenizer_config = json.loads((pathlib.Path(tokenizer)/'tokenizer_config.json').read_text())
template_provenance = json.loads((pathlib.Path(tokenizer)/'template-provenance.json').read_text())
template = tokenizer_config.get('chat_template')
if not isinstance(template, str) or hashlib.sha256(template.encode()).hexdigest() != template_provenance.get('derived_template_sha256'):
    raise SystemExit('Derived tokenizer chat template does not match its provenance.')
if template_provenance.get('source_metadata', {}).get('revision') != 'b968826d9c46dd6066d109eabc6255188de91218':
    raise SystemExit('Tokenizer source revision differs from the target revision.')
metadata = {'base_model_id': 'Qwen/Qwen3-8B',
    'expected_revision': 'b968826d9c46dd6066d109eabc6255188de91218',
    'revision_note': 'Expected revision; verify the local model directory provenance separately.',
    'model_dir': model, 'model_config_sha256': sha(pathlib.Path(model)/'config.json'),
    'tokenizer_dir': tokenizer, 'tokenizer_config_sha256': sha(pathlib.Path(tokenizer)/'tokenizer_config.json'),
    'template_provenance': template_provenance,
    'vllm_version': importlib.metadata.version('vllm'), 'served_model_name': 'base',
    'max_model_len': 32768, 'native_max_position_embeddings': config['max_position_embeddings'],
    'model_rope_scaling': config.get('rope_scaling'), 'model_config_torch_dtype': config.get('torch_dtype'),
    'gpu_memory_utilization': 0.8, 'context_protocol': 'syco-luna-medium-native-ctx32768-v1',
    'host': '127.0.0.1', 'port': int(port), 'slurm_job_id': os.environ['SLURM_JOB_ID'],
    'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'thinking': 'derived tokenizer default false; chat requests must also set enable_thinking=false'}
pathlib.Path(out).write_text(json.dumps(metadata, indent=2)+'\n')
PY
lora_args=(--enable-lora --max-loras 2 --max-lora-rank 16 --lora-modules
  "autonomy_sft=/path/to/remote/workspace/runs/ce-v2/adapter" "autonomy_dpo=/path/to/remote/workspace/runs/dpo-v2/adapter")
if [[ -n ${AUTONOMY_MODEL_CONFIG:-} ]]; then
  mapfile -t configured_loras < <("$install_root/venv/bin/python" - "$AUTONOMY_MODEL_CONFIG" <<'PY'
import json,sys
c=json.load(open(sys.argv[1])); by_id={x['id']:x for x in c['conditions']}
aliases=sorted({by_id[x]['model_alias'] for x in c['target_conditions']}-{'base'})
for alias in aliases: print(alias+'='+c['adapters'][alias]['path'])
PY
  )
  lora_args=()
  if (( ${#configured_loras[@]} )); then
    lora_args=(--enable-lora --max-loras "${#configured_loras[@]}" --max-lora-rank 16 --lora-modules "${configured_loras[@]}")
  fi
fi
exec "$install_root/venv/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$model_dir" --tokenizer "$tokenizer_dir" --served-model-name base \
  --host 127.0.0.1 --port "$port" --max-model-len 32768 --enforce-eager --generation-config vllm --gpu-memory-utilization 0.8 \
  "${lora_args[@]}"
