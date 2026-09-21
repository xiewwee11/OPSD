#!/usr/bin/env bash
set -Eeuo pipefail

# Load each checkpoint once on one GPU, then evaluate all requested benchmarks
# before stopping that vLLM server. At most one checkpoint runs per GPU; when a
# GPU finishes, its worker claims the next checkpoint from the shared queue.

SUITE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-/mnt/data/user_workspace/xieweiwei}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${WORKSPACE}/OPD/verl/output/qwen3_8b_opsd_think}"
STEPS="${STEPS:-24 48 72 96}"
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen3_8b_opsd_think}"
MODEL_PATHS_FILE="${MODEL_PATHS_FILE:-}"

GPU_IDS="${GPU_IDS:-0 1 2 3 4 5 6 7}"
BENCHMARKS="${BENCHMARKS:-MATH500 HMMT25 AIME24 AIME25}"
BASE_PORT="${BASE_PORT:-8000}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-360}"
PYTHON_BIN="${PYTHON_BIN:-python}"
START_SCRIPT="${START_SCRIPT:-${WORKSPACE}/inference/start_vllm.sh}"
STOP_SCRIPT="${STOP_SCRIPT:-${WORKSPACE}/inference/stop_vllm.sh}"
RUNTIME_DIR="${RUNTIME_DIR:-${SUITE_ROOT}/runtime}"
RESULTS_ROOT="${RESULTS_ROOT:-${SUITE_ROOT}}"
AUTO_PREPARE="${AUTO_PREPARE:-true}"
DRY_RUN="${DRY_RUN:-false}"

CONCURRENCY="${CONCURRENCY:-36}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-36}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
USE_SHM="${USE_SHM:-false}"
ENFORCE_EAGER="${ENFORCE_EAGER:-false}"
# Total vLLM context window: prompt tokens + generated tokens.  Keep the
# native guard in sync unless the model is configured for a different limit.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20384}"
NATIVE_MAX_MODEL_LEN="${NATIVE_MAX_MODEL_LEN:-20384}"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

case "${DRY_RUN}" in true|false) ;; *) die "DRY_RUN must be true or false" ;; esac
case "${AUTO_PREPARE}" in true|false) ;; *) die "AUTO_PREPARE must be true or false" ;; esac
[[ "${BASE_PORT}" =~ ^[0-9]+$ ]] || die "BASE_PORT must be an integer"
[[ "${STARTUP_TIMEOUT}" =~ ^[1-9][0-9]*$ ]] || die "STARTUP_TIMEOUT must be positive"

read -r -a gpu_ids <<<"${GPU_IDS}"
read -r -a benchmarks <<<"${BENCHMARKS}"
(( ${#gpu_ids[@]} > 0 )) || die "GPU_IDS must not be empty"
(( ${#benchmarks[@]} > 0 )) || die "BENCHMARKS must not be empty"

declare -a model_paths model_names worker_pids
if [[ -n "${MODEL_PATHS_FILE}" ]]; then
  [[ -f "${MODEL_PATHS_FILE}" ]] || die "MODEL_PATHS_FILE not found: ${MODEL_PATHS_FILE}"
  while IFS= read -r model_path || [[ -n "${model_path}" ]]; do
    [[ -z "${model_path}" || "${model_path}" == \#* ]] && continue
    model_paths+=("${model_path}")
    model_name="$(basename -- "$(dirname -- "${model_path}")")_$(basename -- "${model_path}")"
    model_names+=("${model_name//[^A-Za-z0-9._-]/_}")
  done <"${MODEL_PATHS_FILE}"
else
  read -r -a steps <<<"${STEPS}"
  for step in "${steps[@]}"; do
    [[ "${step}" =~ ^[0-9]+$ ]] || die "Invalid checkpoint step: ${step}"
    model_paths+=("${CHECKPOINT_ROOT}/global_step_${step}_ck")
    model_names+=("${MODEL_NAME_PREFIX}_${step}")
  done
fi

(( ${#model_paths[@]} > 0 )) || die "No checkpoint paths were configured"

for benchmark in "${benchmarks[@]}"; do
  [[ -f "${SUITE_ROOT}/${benchmark}/run_eval.sh" ]] || die "Unknown benchmark directory: ${benchmark}"
done

if [[ "${DRY_RUN}" == "false" ]]; then
  command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "Python not found: ${PYTHON_BIN}"
  command -v flock >/dev/null 2>&1 || die "flock is required for GPU worker scheduling"
  [[ -f "${START_SCRIPT}" ]] || die "Missing vLLM start script: ${START_SCRIPT}"
  [[ -f "${STOP_SCRIPT}" ]] || die "Missing vLLM stop script: ${STOP_SCRIPT}"
  for model_path in "${model_paths[@]}"; do
    [[ -f "${model_path}/config.json" ]] || die "Not a merged HF checkpoint: ${model_path}"
  done
fi

dataset_file() {
  case "$1" in
    MATH500) echo "${SUITE_ROOT}/MATH500/data/math500.jsonl" ;;
    HMMT25) echo "${SUITE_ROOT}/HMMT25/data/hmmt_2025.jsonl" ;;
    AIME24) echo "${SUITE_ROOT}/AIME24/data/aime_2024.jsonl" ;;
    AIME25) echo "${SUITE_ROOT}/AIME25/data/aime_2025.jsonl" ;;
    *) return 1 ;;
  esac
}

benchmark_output_dir() {
  local benchmark="$1"
  local model_name="$2"
  echo "${RESULTS_ROOT}/${benchmark}/outputs/${model_name}"
}

if [[ "${DRY_RUN}" == "false" ]]; then
  for benchmark in "${benchmarks[@]}"; do
    data_path="$(dataset_file "${benchmark}")"
    if [[ ! -f "${data_path}" ]]; then
      [[ "${AUTO_PREPARE}" == "true" ]] || die "Missing dataset: ${data_path}"
      echo "Preparing ${benchmark} dataset..."
      "${PYTHON_BIN}" "${SUITE_ROOT}/${benchmark}/prepare_dataset.py"
    fi
  done
fi

mkdir -p "${RUNTIME_DIR}/logs" "${RUNTIME_DIR}/pids"

server_ready() {
  local api_base="$1"
  local served_model="$2"
  "${PYTHON_BIN}" -c '
import json, sys, urllib.request
url, model = sys.argv[1:]
try:
    with urllib.request.urlopen(url + "/v1/models", timeout=2) as response:
        ids = {str(x.get("id")) for x in json.load(response).get("data", [])}
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if model in ids else 1)
' "${api_base}" "${served_model}" >/dev/null 2>&1
}

run_one_model() {
  local index="$1"
  local gpu="$2"
  local worker_slot="$3"
  local model_path="${model_paths[index]}"
  local model_name="${model_names[index]}"
  local port=$((BASE_PORT + worker_slot))
  local api_base="http://127.0.0.1:${port}"
  # These must remain worker-process variables, not function locals: the EXIT
  # trap runs after run_one_model returns and still needs them to stop vLLM.
  pid_file="${RUNTIME_DIR}/pids/${model_name}_gpu${gpu}.pid"
  local server_log="${RUNTIME_DIR}/logs/${model_name}_gpu${gpu}_vllm.log"
  launcher_pid=""
  local deadline
  local output_dir

  stop_server() {
    local status=$?
    trap - EXIT INT TERM
    if [[ -f "${pid_file}" ]]; then
      PID_FILE="${pid_file}" bash "${STOP_SCRIPT}" || true
    elif [[ -n "${launcher_pid}" ]] && kill -0 "${launcher_pid}" 2>/dev/null; then
      kill -TERM "${launcher_pid}" 2>/dev/null || true
    fi
    [[ -n "${launcher_pid}" ]] && wait "${launcher_pid}" 2>/dev/null || true
    return "${status}"
  }
  trap stop_server EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  echo "[${model_name}] GPU=${gpu} port=${port} path=${model_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
  MODEL_PATH="${model_path}" \
  MODEL_PATH_ALIAS="" \
  SERVED_MODEL_NAME="${model_name}" \
  PORT="${port}" \
  TP_SIZE=1 \
  DP_SIZE=1 \
  MAX_NUM_SEQS="${MAX_NUM_SEQS}" \
  GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION}" \
  MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
  NATIVE_MAX_MODEL_LEN="${NATIVE_MAX_MODEL_LEN}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-${MAX_TOKENS:-12288}}" \
  USE_SHM="${USE_SHM}" \
  ENFORCE_EAGER="${ENFORCE_EAGER}" \
  PID_FILE="${pid_file}" \
    bash "${START_SCRIPT}" >"${server_log}" 2>&1 &
  launcher_pid=$!

  deadline=$((SECONDS + STARTUP_TIMEOUT))
  until server_ready "${api_base}" "${model_name}"; do
    if ! kill -0 "${launcher_pid}" 2>/dev/null; then
      echo "ERROR: ${model_name} vLLM exited during startup; see ${server_log}" >&2
      tail -n 80 "${server_log}" >&2 || true
      return 1
    fi
    if (( SECONDS >= deadline )); then
      echo "ERROR: ${model_name} was not ready within ${STARTUP_TIMEOUT}s; see ${server_log}" >&2
      tail -n 80 "${server_log}" >&2 || true
      return 1
    fi
    sleep 2
  done

  for benchmark in "${benchmarks[@]}"; do
    echo "[${model_name}] starting ${benchmark}"
    output_dir="$(benchmark_output_dir "${benchmark}" "${model_name}")"
    MODEL="${model_name}" \
    BASE_URL="${api_base}/v1" \
    OUTPUT_DIR="${output_dir}" \
    CONCURRENCY="${CONCURRENCY}" \
    N="${N:-8}" \
    PASS_K="${PASS_K:-${N:-8}}" \
    MAX_TOKENS="${MAX_TOKENS:-16384}" \
    TEMPERATURE="${TEMPERATURE:-0.6}" \
    TOP_P="${TOP_P:-1.0}" \
    TOP_K="${TOP_K:--1}" \
    MIN_P="${MIN_P:-0.0}" \
    THINKING="${THINKING:-default}" \
    SEED="${SEED:-42}" \
    TIMEOUT="${TIMEOUT:-900}" \
    RETRIES="${RETRIES:-3}" \
    API_KEY="${API_KEY:-EMPTY}" \
    OVERWRITE="${OVERWRITE:-}" \
    ALLOW_HF_FALLBACK="${ALLOW_HF_FALLBACK:-false}" \
    ALLOW_ANSWER_FALLBACK="${ALLOW_ANSWER_FALLBACK:-false}" \
    PYTHON_BIN="${PYTHON_BIN}" \
      bash "${SUITE_ROOT}/${benchmark}/run_eval.sh" \
      >"${RUNTIME_DIR}/logs/${model_name}_${benchmark}.log" 2>&1
    echo "[${model_name}] finished ${benchmark}"
  done
}

run_gpu_worker() {
  local worker_slot="$1"
  local gpu="$2"
  local index
  local next_index
  local checkpoint_count="${#model_paths[@]}"
  local queue_file="${RUNTIME_DIR}/next_checkpoint_index"
  local lock_file="${RUNTIME_DIR}/checkpoint_queue.lock"

  # Each worker has its own file descriptor, so flock serializes only the
  # brief claim operation while evaluations continue in parallel.
  exec 9>"${lock_file}"
  while true; do
    flock 9
    next_index="$(<"${queue_file}")"
    if (( next_index < checkpoint_count )); then
      index="${next_index}"
      printf '%s\n' "$((next_index + 1))" >"${queue_file}"
    else
      index=-1
    fi
    flock -u 9

    (( index >= 0 )) || break
    # Keep each checkpoint in its own subshell: run_one_model's EXIT trap then
    # stops its vLLM server before this worker claims another checkpoint.
    ( run_one_model "${index}" "${gpu}" "${worker_slot}" )
  done
  exec 9>&-
}

cleanup_all() {
  local status=$?
  trap - EXIT INT TERM
  if [[ "${DRY_RUN}" == "true" ]]; then
    exit "${status}"
  fi
  for worker_pid in "${worker_pids[@]:-}"; do
    [[ -n "${worker_pid}" ]] && kill -TERM "${worker_pid}" 2>/dev/null || true
  done
  shopt -s nullglob
  for pid_file in "${RUNTIME_DIR}"/pids/*.pid; do
    PID_FILE="${pid_file}" bash "${STOP_SCRIPT}" || true
  done
  wait 2>/dev/null || true
  exit "${status}"
}
trap cleanup_all EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Checkpoints: ${#model_paths[@]}; GPUs available: ${gpu_ids[*]}; benchmarks: ${benchmarks[*]}"
echo "Scheduling up to ${#gpu_ids[@]} checkpoint evaluations concurrently."

if [[ "${DRY_RUN}" == "true" ]]; then
  for index in "${!model_paths[@]}"; do
    echo "DRY_RUN model=${model_names[index]} gpu_pool=${gpu_ids[*]} port_pool=${BASE_PORT}-$((BASE_PORT + ${#gpu_ids[@]} - 1)) path=${model_paths[index]}"
  done
  exit 0
fi

printf '%s\n' 0 >"${RUNTIME_DIR}/next_checkpoint_index"
: >"${RUNTIME_DIR}/checkpoint_queue.lock"
for worker_slot in "${!gpu_ids[@]}"; do
  run_gpu_worker "${worker_slot}" "${gpu_ids[worker_slot]}" &
  worker_pids[worker_slot]=$!
done

failed=0
for worker_slot in "${!worker_pids[@]}"; do
  if ! wait "${worker_pids[worker_slot]}"; then
    echo "ERROR: GPU worker ${gpu_ids[worker_slot]} failed" >&2
    failed=1
  fi
done
(( failed == 0 )) || exit 1
echo "All checkpoint evaluations completed successfully."
