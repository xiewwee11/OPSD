#!/usr/bin/env bash
set -Eeuo pipefail

# 使用 verl 环境中安装的原生 vLLM。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

# 注意：这里应指向 verl.model_merger 得到的 Hugging Face 格式目录，
# 不要直接指向包含 actor、critic、optimizer 的 global_step_xxx 根目录。
MODEL_PATH="${MODEL_PATH:-/Qwen3-8B}"
USE_SHM="${USE_SHM:-true}"

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-8B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# 2 张 GPU，每张 GPU 部署一份完整模型。
TP_SIZE="${TP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-8}"

GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"

# max-model-len 是 prompt token + output token 的总长度。
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16580}"
NATIVE_MAX_MODEL_LEN="${NATIVE_MAX_MODEL_LEN:-16580}"

MAX_NUM_SEQS="${MAX_NUM_SEQS:-240}"

# 原生 vllm serve 没有直接的 --max-new-tokens 参数。
# 这里通过 generation config 设置服务端输出上限。
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-12288}"

API_KEY="${API_KEY:-}"
PID_FILE="${PID_FILE:-./vllm.pid}"

###############################################################################
# 基础检查
###############################################################################

if ! command -v vllm >/dev/null 2>&1; then
  echo "ERROR: vllm command was not found in the current environment." >&2
  echo "Please activate the same Python environment used by verl." >&2
  exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "ERROR: model directory does not exist: ${MODEL_PATH}" >&2
  exit 2
fi

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "ERROR: ${MODEL_PATH}/config.json was not found." >&2
  echo "This does not appear to be a merged Hugging Face model." >&2
  echo "Merge the verl checkpoint with:" >&2
  echo "  python -m verl.model_merger merge \\" >&2
  echo "    --backend fsdp \\" >&2
  echo "    --local_dir /path/to/global_step_xxx/actor \\" >&2
  echo "    --target_dir ${MODEL_PATH}" >&2
  exit 2
fi

if (( MAX_MODEL_LEN > NATIVE_MAX_MODEL_LEN )); then
  echo "ERROR: MAX_MODEL_LEN=${MAX_MODEL_LEN} exceeds the configured native limit" \
       "(${NATIVE_MAX_MODEL_LEN})." >&2
  echo "Do not force a longer context without a valid RoPE/YaRN configuration." >&2
  exit 3
fi

if (( MAX_NEW_TOKENS > MAX_MODEL_LEN )); then
  echo "ERROR: MAX_NEW_TOKENS=${MAX_NEW_TOKENS} cannot exceed" \
       "MAX_MODEL_LEN=${MAX_MODEL_LEN}." >&2
  exit 3
fi

IFS=',' read -r -a visible_devices <<<"${CUDA_VISIBLE_DEVICES}"
required_devices=$((TP_SIZE * DP_SIZE))

if (( ${#visible_devices[@]} != required_devices )); then
  echo "ERROR: visible GPU count (${#visible_devices[@]}) must equal" \
       "TP_SIZE*DP_SIZE (${TP_SIZE}*${DP_SIZE}=${required_devices})." >&2
  exit 4
fi


###############################################################################
# 检查旧进程
###############################################################################

if [[ -f "${PID_FILE}" ]]; then
  old_pgid="$(cat "${PID_FILE}" 2>/dev/null || true)"

  if [[ -n "${old_pgid}" ]] &&
     kill -0 -- "-${old_pgid}" 2>/dev/null; then
    echo "ERROR: an existing vLLM process group (${old_pgid}) is still running." >&2
    echo "Run ./stop_vllm.sh before starting another instance." >&2
    exit 6
  fi

  rm -f "${PID_FILE}"
fi

if [[ "${USE_SHM}" == "true" ]]; then
  MODEL_PATH="$(python -c 'from verl.utils.fs import copy_to_shm; import sys; print(copy_to_shm(sys.argv[1]))' "${MODEL_PATH}" | tail -n 1)"
fi

###############################################################################
# 构造原生 vLLM 命令
###############################################################################

args=(
  vllm serve "${MODEL_PATH}"

  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"

  --tensor-parallel-size "${TP_SIZE}"
  --data-parallel-size "${DP_SIZE}"

  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"

  # 不读取模型目录中可能残留的 temperature、top_p 等默认采样参数。
  --generation-config vllm

  # 设置服务端最大生成长度。
  --override-generation-config "{\"max_new_tokens\":${MAX_NEW_TOKENS}}"
)

if [[ -n "${API_KEY}" ]]; then
  args+=(--api-key "${API_KEY}")
fi

echo "Starting native vLLM server"
echo "  model: ${MODEL_PATH}"
echo "  name:  ${SERVED_MODEL_NAME}"
echo "  api:   http://${HOST}:${PORT}"
echo "  GPU:   ${CUDA_VISIBLE_DEVICES}"
echo "  TP:    ${TP_SIZE}"
echo "  DP:    ${DP_SIZE}"
echo "  max model length: ${MAX_MODEL_LEN}"
echo "  max new tokens:   ${MAX_NEW_TOKENS}"

###############################################################################
# 启动并管理整个进程组
###############################################################################

setsid "${args[@]}" &
server_pgid=$!

printf '%s\n' "${server_pgid}" >"${PID_FILE}"

cleanup() {
  trap - EXIT INT TERM

  if kill -0 -- "-${server_pgid}" 2>/dev/null; then
    echo "Stopping vLLM process group ${server_pgid}..."

    kill -TERM -- "-${server_pgid}" 2>/dev/null || true

    for _ in {1..20}; do
      kill -0 -- "-${server_pgid}" 2>/dev/null || break
      sleep 1
    done

    if kill -0 -- "-${server_pgid}" 2>/dev/null; then
      echo "vLLM did not stop in 20 seconds; sending SIGKILL."
      kill -KILL -- "-${server_pgid}" 2>/dev/null || true
    fi
  fi

  rm -f "${PID_FILE}"
}

trap cleanup EXIT INT TERM

wait "${server_pgid}"
