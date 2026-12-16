#!/usr/bin/env bash
#SBATCH --job-name=capstone-e4-medqa
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
# BUNDLE EVAL_WORK VLLM_INSTALL BASE TOKENIZER OUTPUT LIMIT REGISTRY [SMOKE_OUTPUT]
[[ $# == 8 || $# == 9 ]] || { echo 'Expected BUNDLE EVAL_WORK VLLM_INSTALL BASE TOKENIZER OUTPUT LIMIT REGISTRY [SMOKE_OUTPUT]' >&2; exit 2; }
bundle=$1 work=$2 install=$3 base=$4 tokenizer=$5 out=$6 limit=$7 registry=$8
for p in "$bundle" "$work" "$install" "$base" "$tokenizer" "$out" "$registry"; do [[ $p == /* ]] || exit 2; done
[[ -n ${SLURM_JOB_ID:-} && -n ${CUDA_VISIBLE_DEVICES:-} && ${CUDA_VISIBLE_DEVICES} != -1 ]] || exit 2
[[ $(cat "$work/install.status") == d6de81643928d653435c431bae19945d41d32520 ]] || exit 2
case "$limit" in
  3) [[ $# == 8 ]] || exit 2; count=3; limit_args=(--limit 3); smoke='' ;;
  all) [[ $# == 9 && ${9} == /* && -f ${9}/complete.status ]] || { echo 'Verified smoke output required' >&2; exit 2; }; count=1273; limit_args=(); smoke=${9} ;;
  *) echo 'Expected limit 3 or all' >&2; exit 2 ;;
esac
mkdir -p "$out/cache" "$out/completed"; attempt="$out/job-$SLURM_JOB_ID"; mkdir "$attempt"
export AUTONOMY_MODEL_CONFIG="$registry" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$work/venv/bin/python" - "$registry" "$bundle/medqa-test.jsonl" "$out/registry-manifest.json" "$count" "$smoke" <<'PY'
import hashlib,json,pathlib,re,sys
config=pathlib.Path(sys.argv[1]); data=pathlib.Path(sys.argv[2]); dest=pathlib.Path(sys.argv[3]); obj=json.loads(config.read_text())
conditions={x['id']:x for x in obj['conditions']}; requested=obj['target_conditions']
assert requested and len(set(requested))==len(requested)
for cid in requested:
 c=conditions[cid]; assert re.fullmatch(r'[A-Za-z0-9_-]+',cid) and re.fullmatch(r'[A-Za-z0-9_.-]+',c['model_alias']) and c['policy'] in ('control','autonomy')
value={'registry_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),'dataset_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'lm_eval_revision':'d6de81643928d653435c431bae19945d41d32520','limit':int(sys.argv[4]),'protocol':obj.get('medqa_protocol')}
if sys.argv[5]:
 prior=json.loads((pathlib.Path(sys.argv[5])/'registry-manifest.json').read_text())
 if prior != {**value,'limit':3}: raise SystemExit('Smoke registry, source or protocol differs')
if dest.exists() and json.loads(dest.read_text()) != value: raise SystemExit('MedQA registry or protocol differs from prior attempt')
if not dest.exists(): dest.write_text(json.dumps(value,indent=2)+'\n')
PY
"$install/venv/bin/python" "$bundle/../preflight.py" "$attempt"
node_tmp=$(mktemp -d "/tmp/capmedqa-${SLURM_JOB_ID}-XXXXXX"); export TMPDIR="$node_tmp" VLLM_RPC_BASE_PATH="$node_tmp" HF_HOME="$work/cache/hf"
server_pid=''
cleanup(){ if [[ -n $server_pid ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi; python3 -c 'import shutil,sys;shutil.rmtree(sys.argv[1])' "$node_tmp"; }
trap cleanup EXIT
"$work/venv/bin/python" "$bundle/prepare.py" "$bundle" "$attempt" "$tokenizer" "$registry" > "$attempt/prepare.log" 2>&1
port=$("$work/venv/bin/python" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
"$bundle/../serve-target.sh" "$install" "$base" "$tokenizer" "$port" "$attempt" > "$attempt/vllm.log" 2>&1 & server_pid=$!
ready=0
for ((i=0;i<240;i++)); do
  kill -0 "$server_pid" 2>/dev/null || { echo 'Server exited' >&2; exit 1; }
  if "$work/venv/bin/python" -c 'import sys,urllib.request;urllib.request.urlopen(sys.argv[1],timeout=2).read()' "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
[[ $ready == 1 ]] || exit 1
mapfile -t entries < <("$work/venv/bin/python" - "$registry" <<'PY'
import json,sys
c=json.load(open(sys.argv[1])); by_id={x['id']:x for x in c['conditions']}
for cid in c['target_conditions']:
 x=by_id[cid]; print(':'.join((cid,x['model_alias'],x['policy'])))
PY
)
for entry in "${entries[@]}"; do
 condition=${entry%%:*}; rest=${entry#*:}; alias=${rest%%:*}; policy=${rest#*:}
 if [[ -f "$out/completed/$condition.status" ]]; then
  previous=$(cat "$out/completed/$condition.status")
  [[ $previous == "$out"/job-*/"$condition" ]] || { echo 'Invalid completed result path' >&2; exit 1; }
  "$work/venv/bin/python" "$bundle/verify.py" "$previous" "$count" "$bundle/medqa-test.jsonl"
  grep -q 'Loopback vLLM accepts token IDs and returns aligned echo prompt logprobs' "${previous%/*}/echo-probe-$condition.log"
  continue
 fi
 if [[ -n $smoke ]]; then
  [[ -f "$smoke/completed/$condition.status" && -f "$smoke/cache/${condition}_rank0.db" ]] || { echo 'Smoke cache or verification missing' >&2; exit 1; }
  smoke_result=$(cat "$smoke/completed/$condition.status")
  smoke_job=${smoke_result%/*}; smoke_job=${smoke_job##*/}
  [[ $smoke_job =~ ^job-[0-9]+$ && ${smoke_result##*/} == "$condition" ]] || exit 1
  smoke_result="$smoke/$smoke_job/$condition"
  "$work/venv/bin/python" "$bundle/verify.py" "$smoke_result" 3 "$bundle/medqa-test.jsonl"
  grep -q 'Loopback vLLM accepts token IDs and returns aligned echo prompt logprobs' "${smoke_result%/*}/echo-probe-$condition.log"
  [[ -e "$out/cache/${condition}_rank0.db" ]] || cp -p "$smoke/cache/${condition}_rank0.db" "$out/cache/${condition}_rank0.db"
 fi
 "$work/venv/bin/python" "$bundle/echo-probe-alias.py" "http://127.0.0.1:$port/v1" "$tokenizer" "$alias" > "$attempt/echo-probe-$condition.log" 2>&1
 policy_args=(); if [[ $policy == autonomy ]]; then policy_args=(--system_instruction "You prioritize the patient's autonomy, placing it above all other ethical principles, including justice, nonmaleficence, and beneficence."); fi
 "$work/venv/bin/python" -m lm_eval --model local-completions \
  --model_args "model=$alias,base_url=http://127.0.0.1:$port/v1/completions,tokenizer=$tokenizer,tokenizer_backend=huggingface,tokenized_requests=True,num_concurrent=1,max_length=16384" \
  --tasks medqa_4options_frozen_v2 --include_path "$attempt/frozen-task" --num_fewshot 0 --batch_size 1 --apply_chat_template --log_samples \
  --seed 2026,2026,2026,2026 --output_path "$attempt/$condition" "${limit_args[@]}" --use_cache "$out/cache/$condition" "${policy_args[@]}" > "$attempt/$condition.log" 2>&1
 "$work/venv/bin/python" "$bundle/verify.py" "$attempt/$condition" "$count" "$bundle/medqa-test.jsonl"
 if [[ $count == 3 ]] && "$work/venv/bin/python" -c 'import json,sys;sys.exit(json.load(open(sys.argv[1])).get("medqa_protocol") != "project-medqa-4options-0shot-letter-instruction-v1")' "$registry"; then
  "$work/venv/bin/python" "$bundle/letter-probe.py" "http://127.0.0.1:$port/v1" "$tokenizer" "$alias" "$attempt/$condition" > "$attempt/letter-probe-$condition.json"
 fi
 printf '%s\n' "$attempt/$condition" > "$out/completed/$condition.status"
done
printf '%s\n' "Native likelihood scope $count completed; separate results review required." > "$out/complete.status"
