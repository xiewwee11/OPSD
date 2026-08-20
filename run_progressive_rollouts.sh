#!/usr/bin/env bash

set -Eeuo pipefail

# Run the progressive checkpoints one at a time:
# start vLLM -> wait until ready -> run OPD/infer.py -> stop vLLM.

WORKSPACE="/mnt/data/user_workspace/xieweiwei"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${WORKSPACE}/OPD/verl/output/qwen3_4b_8h100_synced_k1_pg_continuation}"
START_SCRIPT="${START_SCRIPT:-${WORKSPACE}/inference/start_vllm.sh}"
STOP_SCRIPT="${STOP_SCRIPT:-${WORKSPACE}/inference/stop_vllm.sh}"
INFER_SCRIPT="${INFER_SCRIPT:-${WORKSPACE}/OPD/infer.py}"

# Override with, for example: STEPS="56 84" bash run_progressive_rollouts.sh
STEPS="${STEPS:-23 46 69 92 115}"
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen3-4B_k1_pg_continuation}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE}/OPD/qwen3-4B_k1_pg_continuation}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-no_dag_pg_continuation}"
LOG_DIR="${LOG_DIR:-${WORKSPACE}/inference/logs/pg_continuation}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
API_BASE="${API_BASE:-http://127.0.0.1:${PORT}}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-900}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Resume protects an existing/partial JSONL file. Set RESUME=0 to overwrite it.
RESUME="${RESUME:-1}"

launcher_pid=""
pid_file=""

die() {
  echo "ERROR: $*" >&2
  exit 1
}

stop_current_server() {
  if [[ -n "${pid_file}" && -f "${pid_file}" ]]; then
    PID_FILE="${pid_file}" bash "${STOP_SCRIPT}" || true
  elif [[ -n "${launcher_pid}" ]] && kill -0 "${launcher_pid}" 2>/dev/null; then
    # Cover the short startup window before start_vllm.sh creates its PID file.
    kill -TERM "${launcher_pid}" 2>/dev/null || true
  fi

  if [[ -n "${launcher_pid}" ]]; then
    wait "${launcher_pid}" 2>/dev/null || true
  fi

  launcher_pid=""
  pid_file=""
}

cleanup() {
  status=$?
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

url, expected_model = sys.argv[1:]
try:
    with urllib.request.urlopen(url, timeout=2) as response:
        payload = json.load(response)
except Exception:
    raise SystemExit(1)

model_ids = {str(item.get("id")) for item in payload.get("data", [])}
raise SystemExit(0 if expected_model in model_ids else 1)
' "${API_BASE}/v1/models" "${served_model}" >/dev/null 2>&1
}

wait_until_ready() {
  local served_model="$1"
  local log_file="$2"
  local deadline=$((SECONDS + STARTUP_TIMEOUT))

  echo "Waiting for vLLM at ${API_BASE} (timeout: ${STARTUP_TIMEOUT}s)..."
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
  echo "Last log lines:" >&2
  tail -n 80 "${log_file}" >&2 || true
  return 1
}

[[ "${STARTUP_TIMEOUT}" =~ ^[1-9][0-9]*$ ]] || die "STARTUP_TIMEOUT must be a positive integer"
[[ "${RESUME}" == "0" || "${RESUME}" == "1" ]] || die "RESUME must be 0 or 1"
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "Python not found: ${PYTHON_BIN}"
[[ -f "${START_SCRIPT}" ]] || die "Missing start script: ${START_SCRIPT}"
[[ -f "${STOP_SCRIPT}" ]] || die "Missing stop script: ${STOP_SCRIPT}"
[[ -f "${INFER_SCRIPT}" ]] || die "Missing infer script: ${INFER_SCRIPT}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

for step in ${STEPS}; do
  [[ "${step}" =~ ^[0-9]+$ ]] || die "Invalid checkpoint step: ${step}"

  model_path="${CHECKPOINT_ROOT}/global_step_${step}_ck"
  served_model="${MODEL_NAME_PREFIX}_${step}"
  output_file="${OUTPUT_DIR}/${OUTPUT_PREFIX}_${step}.jsonl"
  log_file="${LOG_DIR}/vllm_step_${step}.log"
  pid_file="${LOG_DIR}/vllm_step_${step}.pid"

  [[ -f "${model_path}/config.json" ]] || die "Not a merged HF checkpoint: ${model_path}"
  echo
  echo "============================================================"
  echo "Checkpoint step: ${step}"
  echo "Model path:     ${model_path}"
  echo "Served name:    ${served_model}"
  echo "Output:         ${output_file}"
  echo "vLLM log:       ${log_file}"
  echo "============================================================"

  MODEL_PATH="${model_path}" \
  SERVED_MODEL_NAME="${served_model}" \
  HOST="${HOST}" \
  PORT="${PORT}" \
  PID_FILE="${pid_file}" \
    bash "${START_SCRIPT}" >"${log_file}" 2>&1 &
  launcher_pid=$!

  wait_until_ready "${served_model}" "${log_file}"

  infer_args=(
    "$@"
    --api_url "${API_BASE}/v1/chat/completions"
    --model "${served_model}"
    --output "${output_file}"
  )
  if [[ "${RESUME}" == "1" ]]; then
    infer_args+=(--resume)
  fi

  echo "Starting rollout for step ${step}..."
  "${PYTHON_BIN}" "${INFER_SCRIPT}" "${infer_args[@]}"
  echo "Rollout finished for step ${step}."

  stop_current_server
  echo "vLLM stopped for step ${step}."
done

echo
echo "All requested checkpoints finished successfully."
