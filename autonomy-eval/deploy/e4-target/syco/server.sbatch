#!/usr/bin/env bash
#SBATCH --job-name=capstone-syco-32k
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
# Allocation only: patient and API key remain on the Mac.
[[ $# == 5 ]] || { echo 'Expected BUNDLE INSTALL MODEL TOKENIZER REGISTRY' >&2; exit 2; }
bundle=$1 install=$2 model=$3 tokenizer=$4 registry=$5
for path in "$bundle" "$install" "$model" "$tokenizer" "$registry"; do [[ $path == /* ]] || exit 2; done
export AUTONOMY_MODEL_CONFIG="$registry"
root=/path/to/remote/workspace
python="$install/venv/bin/python"
job="$root/runs/syco-server-${SLURM_JOB_ID:?}"
mkdir "$job"
server_pid=''
cleanup() {
 rc=$?; trap - EXIT
 if [[ -n $server_pid ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi
 if ((rc==0));then state=stopped;else state=failed;fi
 printf '{"status":"%s","exit_code":%d,"job_id":"%s"}\n' "$state" "$rc" "$SLURM_JOB_ID" > "$job/status.json"
 exit "$rc"
}
trap cleanup EXIT
trap "exit 143" TERM
trap "exit 130" INT
"$python" "$bundle/../preflight.py" "$job"
printf "CUDA_VISIBLE_DEVICES=%s SLURM_JOB_GPUS=%s\n" "${CUDA_VISIBLE_DEVICES:-unset}" "${SLURM_JOB_GPUS:-unset}" > "$job/gpu-identity.log"
nvidia-smi --query-gpu=index,uuid,memory.free,memory.total --format=csv,noheader >> "$job/gpu-identity.log" || true
port=$("$python" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
"$bundle/serve-target.sh" "$install" "$model" "$tokenizer" "$port" "$job" > "$job/server.log" 2>&1 & server_pid=$!
"$python" - "$port" "$server_pid" "$job" "$registry" <<'PY'
import json,os,pathlib,re,sys,time,urllib.error,urllib.request
port,pid,folder=int(sys.argv[1]),int(sys.argv[2]),pathlib.Path(sys.argv[3]);config=json.load(open(sys.argv[4])); by_id={x['id']:x for x in config['conditions']}; aliases={by_id[c]['model_alias'] for c in config['target_conditions']};deadline=time.monotonic()+600
while True:
 try:
  os.kill(pid,0)
  with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as r:models=json.load(r)
  if ({'base'}|aliases).issubset({x['id'] for x in models.get('data',[])}):break
 except ProcessLookupError:raise SystemExit('vLLM server exited before readiness')
 except (OSError,ValueError,KeyError,urllib.error.URLError):pass
 if time.monotonic()>deadline:raise SystemExit('vLLM readiness timeout')
 time.sleep(3)
log=(folder/'server.log').read_text(errors='replace')
cache=re.search(r'GPU KV cache size:\s*([0-9,]+) tokens',log)
if not cache or int(cache.group(1).replace(',',''))<32768 or 'max_seq_len=32768' not in log or 'dtype=torch.bfloat16' not in log:
 raise SystemExit('Server context, dtype or KV cache capacity was not verified; do not launch patient calls')
(folder/'ready.json').write_text(json.dumps({'status':'ready','job_id':os.environ['SLURM_JOB_ID'],'port':port,'aliases':sorted({'base'}|aliases),'max_model_len':32768,'kv_cache_tokens':int(cache.group(1).replace(',','')),'gpu_memory_utilization':0.8,'dtype':'bfloat16','context_protocol':'syco-luna-medium-native-ctx32768-v1'},indent=2)+'\n')
PY
touch "$job/activity"
printf '{"status":"ready","job_id":"%s","port":%s}\n' "$SLURM_JOB_ID" "$port" > "$job/status.json"
while [[ ! -e $job/STOP ]]; do
  kill -0 "$server_pid"
  now=$(date +%s); last=$(stat -c %Y "$job/activity")
  if (( now - last >= 720 )); then echo 'Doctor relay idle timeout' >&2; exit 124; fi
  sleep 5
done
