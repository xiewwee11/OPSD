#!/usr/bin/env bash
set -Eeuo pipefail

# Run several 4B progressive checkpoints concurrently.  Each checkpoint gets
# one physical GPU and its own vLLM server, port, PID file, logs, and outputs.
#
# Default mapping:
#   global_step_24_ck  -> GPU 0, port 8000
#   global_step_48_ck  -> GPU 1, port 8001
#   ...
#   global_step_144_ck -> GPU 5, port 8005
#
# Example:
#   bash AIME25/run_progressive_aime25_parallel_single_gpu.sh
#   GPU_IDS="2 3 4 5 6 7" STEPS="24 48 72 96 120 144" \
#     bash AIME25/run_progressive_aime25_parallel_single_gpu.sh

WORKSPACE="${WORKSPACE:-/mnt/data/user_workspace/xieweiwei}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${WORKSPACE}/OPD/verl/output/qwen3_4b_continuation_fixed_dynamic_nll_2_token_mean}"
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen3_4b_continuation_fixed_dynamic_nll_2_token_mean}"

START_SCRIPT="${START_SCRIPT:-${WORKSPACE}/inference/start_vllm.sh}"
STOP_SCRIPT="${STOP_SCRIPT:-${WORKSPACE}/inference/stop_vllm.sh}"
AIME_SCRIPT="${AIME_SCRIPT:-${WORKSPACE}/AIME25/run_aime25.sh}"

STEPS="${STEPS:-24 48 72 96 120 144}"
GPU_IDS="${GPU_IDS:-0 1 2 3 4 5}"
BASE_PORT="${BASE_PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-360}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# One 4B replica has the same per-GPU capacity as one replica of the old
# DP=8 setup.  There is no benefit in sending all 240 requests to one replica:
# vLLM can execute only MAX_NUM_SEQS live sequences at once.
CONCURRENCY="${CONCURRENCY:-32}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
USE_SHM="${USE_SHM:-true}"
ENFORCE_EAGER="${ENFORCE_EAGER:-false}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"

AIME_OUTPUT_ROOT="${AIME_OUTPUT_ROOT:-${WORKSPACE}/AIME25/outputs}"
LOG_DIR="${LOG_DIR:-${WORKSPACE}/AIME25/logs/qwen3_4b_continuation_epoch_dynamic_single_gpu}"

# Declare these before installing the EXIT trap so early argument validation
# failures can still clean up safely.
declare -a served_models api_bases output_dirs log_files pid_files launcher_pids eval_pids

die() {
  echo "ERROR: $*" >&2
  exit 1
}

server_is_ready() {
  local api_base="$1"
  local served_model="$2"

  "${PYTHON_BIN}" -c '
import json
import sys
import urllib.request

url, expected_model, api_key = sys.argv[1:]
try:
    request = urllib.request.Request(url)
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(request, timeout=2) as response:
        payload = json.load(response)
except Exception:
    raise SystemExit(1)

model_ids = {str(item.get("id")) for item in payload.get("data", [])}
raise SystemExit(0 if expected_model in model_ids else 1)
' "${api_base}/v1/models" "${served_model}" "${API_KEY:-}" >/dev/null 2>&1
}

wait_until_ready() {
  local index="$1"
  local deadline=$((SECONDS + STARTUP_TIMEOUT))
  local elapsed

  echo "Waiting for step ${steps[index]} on GPU ${gpu_ids[index]} at ${api_bases[index]}..."
  while (( SECONDS < deadline )); do
    if server_is_ready "${api_bases[index]}" "${served_models[index]}"; then
      echo "vLLM ready: step ${steps[index]} (GPU ${gpu_ids[index]})"
      return 0
    fi
    if ! kill -0 "${launcher_pids[index]}" 2>/dev/null; then
      echo "ERROR: step ${steps[index]} exited during startup. Last log lines:" >&2
      tail -n 80 "${log_files[index]}" >&2 || true
      return 1
    fi
    elapsed=$((SECONDS - (deadline - STARTUP_TIMEOUT)))
    if (( elapsed > 0 && elapsed % 30 == 0 )); then
      echo "  step ${steps[index]} still starting (${elapsed}s; log: ${log_files[index]})"
    fi
    sleep 2
  done

  echo "ERROR: step ${steps[index]} did not become ready within ${STARTUP_TIMEOUT}s." >&2
  tail -n 80 "${log_files[index]}" >&2 || true
  return 1
}

stop_all_servers() {
  local index
  for index in "${!pid_files[@]}"; do
    if [[ -f "${pid_files[index]}" ]]; then
      PID_FILE="${pid_files[index]}" bash "${STOP_SCRIPT}" || true
    elif [[ -n "${launcher_pids[index]:-}" ]] && kill -0 "${launcher_pids[index]}" 2>/dev/null; then
      kill -TERM "${launcher_pids[index]}" 2>/dev/null || true
    fi
  done
  for index in "${!launcher_pids[@]}"; do
    [[ -n "${launcher_pids[index]:-}" ]] && wait "${launcher_pids[index]}" 2>/dev/null || true
  done
}

cleanup() {
  local status=$?
  trap - EXIT
  stop_all_servers
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

[[ "${STARTUP_TIMEOUT}" =~ ^[1-9][0-9]*$ ]] || die "STARTUP_TIMEOUT must be a positive integer"
[[ "${CONCURRENCY}" =~ ^[1-9][0-9]*$ ]] || die "CONCURRENCY must be a positive integer"
[[ "${MAX_NUM_SEQS}" =~ ^[1-9][0-9]*$ ]] || die "MAX_NUM_SEQS must be a positive integer"
[[ "${BASE_PORT}" =~ ^[0-9]+$ ]] || die "BASE_PORT must be an integer"
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "Python not found: ${PYTHON_BIN}"
[[ -f "${START_SCRIPT}" ]] || die "Missing start script: ${START_SCRIPT}"
[[ -f "${STOP_SCRIPT}" ]] || die "Missing stop script: ${STOP_SCRIPT}"
[[ -f "${AIME_SCRIPT}" ]] || die "Missing AIME25 script: ${AIME_SCRIPT}"

read -r -a steps <<<"${STEPS}"
read -r -a gpu_ids <<<"${GPU_IDS}"
(( ${#steps[@]} > 0 )) || die "STEPS must not be empty"
(( ${#gpu_ids[@]} >= ${#steps[@]} )) || die "Need at least one GPU_ID per step"
for step in "${steps[@]}"; do
  [[ "${step}" =~ ^[0-9]+$ ]] || die "Invalid checkpoint step: ${step}"
  [[ -f "${CHECKPOINT_ROOT}/global_step_${step}_ck/config.json" ]] || \
    die "Not a merged HF checkpoint: ${CHECKPOINT_ROOT}/global_step_${step}_ck"
done

mkdir -p "${AIME_OUTPUT_ROOT}" "${LOG_DIR}"

for index in "${!steps[@]}"; do
  step="${steps[index]}"
  gpu="${gpu_ids[index]}"
  port=$((BASE_PORT + index))
  model_path="${CHECKPOINT_ROOT}/global_step_${step}_ck"
  served_models[index]="${MODEL_NAME_PREFIX}_${step}"
  api_bases[index]="http://127.0.0.1:${port}"
  output_dirs[index]="${AIME_OUTPUT_ROOT}/${served_models[index]}"
  log_files[index]="${LOG_DIR}/vllm_step_${step}_gpu_${gpu}.log"
  pid_files[index]="${LOG_DIR}/vllm_step_${step}_gpu_${gpu}.pid"

  echo "Launching step ${step}: GPU ${gpu}, port ${port}, model ${served_models[index]}"
  # A shared MODEL_PATH_ALIAS is unsafe here: six concurrent launchers would
  # replace the same symlink. Leave it empty; each server loads its own model.
  CUDA_VISIBLE_DEVICES="${gpu}" \
  MODEL_PATH="${model_path}" \
  MODEL_PATH_ALIAS="" \
  SERVED_MODEL_NAME="${served_models[index]}" \
  HOST="${HOST}" \
  PORT="${port}" \
  TP_SIZE=1 \
  DP_SIZE=1 \
  MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
  GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION}" \
  USE_SHM="${USE_SHM}" \
  ENFORCE_EAGER="${ENFORCE_EAGER}" \
  PID_FILE="${pid_files[index]}" \
    bash "${START_SCRIPT}" >"${log_files[index]}" 2>&1 &
  launcher_pids[index]=$!
done

for index in "${!steps[@]}"; do
  wait_until_ready "${index}"
done

echo "All vLLM servers are ready; starting six AIME25 evaluations in parallel."
for index in "${!steps[@]}"; do
  (
    MODEL="${served_models[index]}" \
    BASE_URL="${api_bases[index]}/v1" \
    OUTPUT_DIR="${output_dirs[index]}" \
    CONCURRENCY="${CONCURRENCY}" \
      bash "${AIME_SCRIPT}"
  ) >"${LOG_DIR}/aime_step_${steps[index]}_gpu_${gpu_ids[index]}.log" 2>&1 &
  eval_pids[index]=$!
done

failed=0
for index in "${!eval_pids[@]}"; do
  if ! wait "${eval_pids[index]}"; then
    echo "ERROR: AIME25 evaluation failed for step ${steps[index]}; see ${LOG_DIR}/aime_step_${steps[index]}_gpu_${gpu_ids[index]}.log" >&2
    failed=1
  else
    echo "AIME25 evaluation finished: step ${steps[index]} (GPU ${gpu_ids[index]})"
  fi
done
(( failed == 0 )) || exit 1

echo "All requested AIME25 evaluations finished successfully."
