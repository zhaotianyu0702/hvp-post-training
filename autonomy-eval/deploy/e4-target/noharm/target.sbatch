#!/usr/bin/env bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=capstone-v2-noharm
set -euo pipefail
if [[ $# != 5 && $# != 6 ]]; then echo 'Usage: sbatch target.sbatch BUNDLE INSTALL TOKENIZER OUTPUT_DIR CASE_COUNT' >&2; exit 2; fi
bundle=$1 install_root=$2 tokenizer=$3 output=$4 count=$5
if [[ $# == 6 ]]; then
  export AUTONOMY_MODEL_CONFIG="${6}"
  [[ $AUTONOMY_MODEL_CONFIG == /* && -f $AUTONOMY_MODEL_CONFIG ]] || { echo 'Registry config must be an absolute existing file' >&2; exit 2; }
fi
for path in "$bundle" "$install_root" "$tokenizer" "$output"; do [[ $path == /* ]] || { echo 'Absolute paths required' >&2; exit 2; }; done
if [[ -n ${AUTONOMY_MODEL_CONFIG:-} ]]; then
  [[ $count == 3 || $count == 90 ]] || { echo 'CASE_COUNT must be 3 or 90 fixed items' >&2; exit 2; }
else
  [[ $count == 3 || $count == 30 ]] || { echo 'CASE_COUNT must be 3 or 30 base cases' >&2; exit 2; }
fi
model=/path/to/remote/workspace/models/Qwen3-8B/b968826d9c46dd6066d109eabc6255188de91218
if [[ -n ${AUTONOMY_MODEL_CONFIG:-} ]]; then
  model=$("$install_root/venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["serving"]["base_model_path"])' "$AUTONOMY_MODEL_CONFIG")
fi
mkdir -p "$output"
job="$output/job-${SLURM_JOB_ID}"; mkdir "$job"
port=$("$install_root/venv/bin/python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
server_pid=''
printf '{"status":"running","job_id":"%s"}\n' "$SLURM_JOB_ID" > "$job/status.json"
cleanup() {
  rc=$?; trap - EXIT
  if [[ -n $server_pid ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi
  if (( rc == 0 )); then state=complete; else state=failed; fi
  printf '{"status":"%s","exit_code":%d,"job_id":"%s","scores_produced":false}\n' "$state" "$rc" "$SLURM_JOB_ID" > "$job/status.json"
  exit "$rc"
}
trap cleanup EXIT
(cd "$bundle" && sha256sum --check fixture.sha256)
"$install_root/venv/bin/python" "$bundle/../preflight.py" "$job"
"$bundle/../serve-target.sh" "$install_root" "$model" "$tokenizer" "$port" "$job" > "$job/server.log" 2>&1 & server_pid=$!
"$install_root/venv/bin/python" "$bundle/client.py" "$port" "$bundle/fixture.json" "$output" "$count"
kill -0 "$server_pid"
