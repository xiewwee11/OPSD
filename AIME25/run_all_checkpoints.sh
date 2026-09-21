#!/usr/bin/env bash
set -Eeuo pipefail

# Merge and evaluate every saved Qwen3-4B FSDP checkpoint on AIME 2025.
#
# Default outputs:
#   merged models: <checkpoint root>/merged_hf/global_step_<N>
#   eval results:  AIME25/outputs/qwen3_4b_continuation_fixed/global_step_<N>
#   logs:          AIME25/logs/qwen3_4b_continuation_fixed
#
# Useful overrides:
#   DRY_RUN=1 bash run_all_checkpoints.sh
#   STEPS="22 44" N=1 CONCURRENCY=8 bash run_all_checkpoints.sh
#   OVERWRITE=1 bash run_all_checkpoints.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OPSD_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
VERL_DIR="${VERL_DIR:-${OPSD_ROOT}/verl}"

CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/dutianyi/data/OPSD_checkpoints/qwen3_4b_continuation_fixed}"
MERGED_ROOT="${MERGED_ROOT:-${CHECKPOINT_ROOT}/merged_hf}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs/qwen3_4b_continuation_fixed}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs/qwen3_4b_continuation_fixed}"
DATASET="${DATASET:-${SCRIPT_DIR}/aime_2025.jsonl}"

START_SCRIPT="${START_SCRIPT:-${OPSD_ROOT}/start_vllm.sh}"
EVAL_SCRIPT="${EVAL_SCRIPT:-${SCRIPT_DIR}/run_aime25.sh}"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"

STEPS="${STEPS:-22 44 66 88 110}"
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen3_4b_continuation_fixed_step}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
TP_SIZE="${TP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-8}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16580}"
NATIVE_MAX_MODEL_LEN="${NATIVE_MAX_MODEL_LEN:-16580}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-240}"
USE_SHM="${USE_SHM:-false}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
API_BASE="${API_BASE:-http://127.0.0.1:${PORT}}"
API_KEY="${API_KEY:-EMPTY}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-900}"

CONCURRENCY="${CONCURRENCY:-24}"
MAX_TOKENS="${MAX_TOKENS:-12288}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-1}"
SEED="${SEED:-42}"
N="${N:-8}"
PASS_K="${PASS_K:-${N}}"
TIMEOUT="${TIMEOUT:-900}"
RETRIES="${RETRIES:-3}"
OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"

launcher_pid=""
pid_file=""

die() {
  echo "ERROR: $*" >&2
  exit 1
}

print_command() {
  printf '  '
  printf '%q ' "$@"
  printf '\n'
}

merged_model_is_complete() {
  local model_dir="$1"
  [[ -f "${model_dir}/config.json" ]] || return 1
  find "${model_dir}" -maxdepth 1 -type f \
    \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \) \
    -print -quit | grep -q .
}

stop_current_server() {
  local server_pgid=""

  if [[ -n "${launcher_pid}" ]] && kill -0 "${launcher_pid}" 2>/dev/null; then
    kill -TERM "${launcher_pid}" 2>/dev/null || true
    wait "${launcher_pid}" 2>/dev/null || true
  fi

  # This also covers the unlikely case where the launcher died but left vLLM alive.
  if [[ -n "${pid_file}" && -f "${pid_file}" ]]; then
    server_pgid="$(<"${pid_file}")"
    if [[ "${server_pgid}" =~ ^[1-9][0-9]*$ ]] && kill -0 -- "-${server_pgid}" 2>/dev/null; then
      kill -TERM -- "-${server_pgid}" 2>/dev/null || true
      for _ in {1..20}; do
        kill -0 -- "-${server_pgid}" 2>/dev/null || break
        sleep 1
      done
      if kill -0 -- "-${server_pgid}" 2>/dev/null; then
        kill -KILL -- "-${server_pgid}" 2>/dev/null || true
      fi
    fi
    rm -f -- "${pid_file}"
  fi

  launcher_pid=""
  pid_file=""
}

cleanup() {
  local status=$?
  trap - EXIT
  stop_current_server
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

server_is_ready() {
  local served_model="$1"
  "${PYTHON_BIN}" -c '
import json
import sys
import urllib.request

url, expected_model, api_key = sys.argv[1:]
headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
request = urllib.request.Request(url, headers=headers)
try:
    with urllib.request.urlopen(request, timeout=2) as response:
        payload = json.load(response)
except Exception:
    raise SystemExit(1)

model_ids = {str(item.get("id")) for item in payload.get("data", [])}
raise SystemExit(0 if expected_model in model_ids else 1)
' "${API_BASE}/v1/models" "${served_model}" "${API_KEY}" >/dev/null 2>&1
}

wait_until_ready() {
  local served_model="$1"
  local log_file="$2"
  local deadline=$((SECONDS + STARTUP_TIMEOUT))

  echo "Waiting for vLLM at ${API_BASE} (timeout ${STARTUP_TIMEOUT}s)..."
  while (( SECONDS < deadline )); do
    if server_is_ready "${served_model}"; then
      echo "vLLM is ready: ${served_model}"
      return 0
    fi
    if ! kill -0 "${launcher_pid}" 2>/dev/null; then
      echo "ERROR: vLLM exited during startup. Last log lines:" >&2
      tail -n 80 "${log_file}" >&2 || true
      return 1
    fi
    sleep 2
  done

  echo "ERROR: vLLM did not become ready within ${STARTUP_TIMEOUT}s." >&2
  tail -n 80 "${log_file}" >&2 || true
  return 1
}

merge_checkpoint() {
  local actor_dir="$1"
  local merged_dir="$2"
  local merge_log="$3"

  if merged_model_is_complete "${merged_dir}"; then
    echo "Reusing merged model: ${merged_dir}"
    return 0
  fi
  if [[ -e "${merged_dir}" ]]; then
    die "Incomplete merged directory already exists: ${merged_dir}"
  fi

  echo "Merging FSDP checkpoint into ${merged_dir}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    print_command "${PYTHON_BIN}" -m verl.model_merger merge \
      --backend fsdp --local_dir "${actor_dir}" --target_dir "${merged_dir}"
    return 0
  fi

  (
    cd "${VERL_DIR}"
    "${PYTHON_BIN}" -m verl.model_merger merge \
      --backend fsdp \
      --local_dir "${actor_dir}" \
      --target_dir "${merged_dir}"
  ) 2>&1 | tee "${merge_log}"

  merged_model_is_complete "${merged_dir}" || die "Merged model validation failed: ${merged_dir}"
}

run_one_step() {
  local step="$1"
  local checkpoint_dir="${CHECKPOINT_ROOT}/global_step_${step}"
  local actor_dir="${checkpoint_dir}/actor"
  local merged_dir="${MERGED_ROOT}/global_step_${step}"
  local served_model="${MODEL_NAME_PREFIX}_${step}"
  local step_output="${OUTPUT_ROOT}/global_step_${step}"
  local merge_log="${LOG_DIR}/merge_step_${step}.log"
  local vllm_log="${LOG_DIR}/vllm_step_${step}.log"

  pid_file="${LOG_DIR}/vllm_step_${step}.pid"

  echo
  echo "============================================================"
  echo "AIME25 evaluation: global_step_${step}"
  echo "  actor:   ${actor_dir}"
  echo "  merged:  ${merged_dir}"
  echo "  results: ${step_output}"
  echo "============================================================"

  merge_checkpoint "${actor_dir}" "${merged_dir}" "${merge_log}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "Start vLLM:"
    print_command env \
      "PATH=$(dirname "${PYTHON_BIN}"):${PATH}" \
      "MODEL_PATH=${merged_dir}" \
      "SERVED_MODEL_NAME=${served_model}" \
      "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" \
      "VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER}" \
      "TP_SIZE=${TP_SIZE}" \
      "DP_SIZE=${DP_SIZE}" \
      "PORT=${PORT}" \
      bash "${START_SCRIPT}"
    echo "Run evaluator:"
    print_command env \
      "MODEL=${served_model}" \
      "DATASET=${DATASET}" \
      "OUTPUT_DIR=${step_output}" \
      "N=${N}" \
      "PASS_K=${PASS_K}" \
      bash "${EVAL_SCRIPT}"
    return 0
  fi

  PATH="$(dirname "${PYTHON_BIN}"):${PATH}" \
  MODEL_PATH="${merged_dir}" \
  SERVED_MODEL_NAME="${served_model}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER}" \
  TP_SIZE="${TP_SIZE}" \
  DP_SIZE="${DP_SIZE}" \
  GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION}" \
  MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
  NATIVE_MAX_MODEL_LEN="${NATIVE_MAX_MODEL_LEN}" \
  MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
  MAX_NEW_TOKENS="${MAX_TOKENS}" \
  USE_SHM="${USE_SHM}" \
  HOST="${HOST}" \
  PORT="${PORT}" \
  API_KEY="${API_KEY}" \
  PID_FILE="${pid_file}" \
    bash "${START_SCRIPT}" >"${vllm_log}" 2>&1 &
  launcher_pid=$!

  wait_until_ready "${served_model}" "${vllm_log}"

  eval_env=(
    "PYTHON_BIN=${PYTHON_BIN}"
    "MODEL=${served_model}"
    "DATASET=${DATASET}"
    "OUTPUT_DIR=${step_output}"
    "BASE_URL=${API_BASE}/v1"
    "API_KEY=${API_KEY}"
    "CONCURRENCY=${CONCURRENCY}"
    "MAX_TOKENS=${MAX_TOKENS}"
    "TEMPERATURE=${TEMPERATURE}"
    "TOP_P=${TOP_P}"
    "SEED=${SEED}"
    "N=${N}"
    "PASS_K=${PASS_K}"
    "TIMEOUT=${TIMEOUT}"
    "RETRIES=${RETRIES}"
  )
  if [[ "${OVERWRITE}" == "1" ]]; then
    eval_env+=("OVERWRITE=1")
  fi

  env "${eval_env[@]}" bash "${EVAL_SCRIPT}"
  stop_current_server
  echo "Finished global_step_${step}; summary: ${step_output}/summary.json"
}

[[ "${DRY_RUN}" == "0" || "${DRY_RUN}" == "1" ]] || die "DRY_RUN must be 0 or 1"
[[ "${OVERWRITE}" == "0" || "${OVERWRITE}" == "1" ]] || die "OVERWRITE must be 0 or 1"
[[ "${STARTUP_TIMEOUT}" =~ ^[1-9][0-9]*$ ]] || die "STARTUP_TIMEOUT must be a positive integer"
[[ -x "${PYTHON_BIN}" ]] || die "Python executable not found: ${PYTHON_BIN}"
[[ -d "${VERL_DIR}/verl/model_merger" ]] || die "verl model merger not found under ${VERL_DIR}"
[[ -f "${START_SCRIPT}" ]] || die "vLLM start script not found: ${START_SCRIPT}"
[[ -f "${EVAL_SCRIPT}" ]] || die "AIME evaluator launcher not found: ${EVAL_SCRIPT}"
[[ -f "${DATASET}" ]] || die "AIME dataset not found: ${DATASET}"

read -r -a step_list <<< "${STEPS}"
(( ${#step_list[@]} > 0 )) || die "STEPS is empty"
for step in "${step_list[@]}"; do
  [[ "${step}" =~ ^[1-9][0-9]*$ ]] || die "Invalid checkpoint step: ${step}"
  actor_dir="${CHECKPOINT_ROOT}/global_step_${step}/actor"
  [[ -d "${actor_dir}/huggingface" ]] || die "Missing checkpoint metadata: ${actor_dir}/huggingface"
  shard_count="$(find "${actor_dir}" -maxdepth 1 -type f -name 'model_world_size_*_rank_*.pt' -printf '.' | wc -c)"
  (( shard_count > 0 )) || die "No model .pt shards found under ${actor_dir}"
done

if [[ "${DRY_RUN}" == "0" ]]; then
  mkdir -p "${MERGED_ROOT}" "${OUTPUT_ROOT}" "${LOG_DIR}"
  PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
  export PATH
  command -v vllm >/dev/null 2>&1 || die "vllm not found in the verl environment"
fi

for step in "${step_list[@]}"; do
  run_one_step "${step}"
done

echo
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "Dry run completed for ${#step_list[@]} checkpoints."
else
  echo "All ${#step_list[@]} AIME25 checkpoint evaluations completed."
  echo "Results: ${OUTPUT_ROOT}"
fi
