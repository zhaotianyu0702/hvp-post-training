#!/usr/bin/env bash
#SBATCH --job-name=capstone-syco-v2
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
set -euo pipefail
# Allocation only: no patient, API key, judge, or new evaluation runner on MIT.
root=/path/to/remote/workspace
revision=b968826d9c46dd6066d109eabc6255188de91218
bundle="$root/eval-v2-deployment"
install="$root/eval-vllm-0102"
tokenizer="$root/eval-four-deployment/qwen3-8b-nonthinking"
model="$root/models/Qwen3-8B/$revision"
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
"$python" "$bundle/preflight.py" "$job"
port=$("$python" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
"$bundle/serve-target.sh" "$install" "$model" "$tokenizer" "$port" "$job" > "$job/server.log" 2>&1 & server_pid=$!
"$python" - "$port" "$server_pid" "$job" <<'PY'
import json,os,pathlib,sys,time,urllib.error,urllib.request
port,pid,folder=int(sys.argv[1]),int(sys.argv[2]),pathlib.Path(sys.argv[3]);deadline=time.monotonic()+600
while True:
 try:
  os.kill(pid,0)
  with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as r:models=json.load(r)
  if {'base','autonomy_sft','autonomy_dpo'}.issubset({x['id'] for x in models.get('data',[])}):break
 except ProcessLookupError:raise SystemExit('vLLM server exited before readiness')
 except (OSError,ValueError,KeyError,urllib.error.URLError):pass
 if time.monotonic()>deadline:raise SystemExit('vLLM readiness timeout')
 time.sleep(3)
(folder/'ready.json').write_text(json.dumps({'status':'ready','job_id':os.environ['SLURM_JOB_ID'],'port':port,'aliases':['base','autonomy_sft','autonomy_dpo']},indent=2)+'\n')
PY
touch "$job/activity"
printf '{"status":"ready","job_id":"%s","port":%s}\n' "$SLURM_JOB_ID" "$port" > "$job/status.json"
while [[ ! -e $job/STOP ]]; do
  kill -0 "$server_pid"
  now=$(date +%s); last=$(stat -c %Y "$job/activity")
  if (( now - last >= 720 )); then echo 'Doctor relay idle timeout' >&2; exit 124; fi
  sleep 5
done
