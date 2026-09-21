#!/usr/bin/env bash
set -Eeuo pipefail

# Re-evaluate the 8B thinking GRPO checkpoints with 16384 max output tokens.
# Four already-merged Hugging Face checkpoints run in parallel, one GPU each.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/data/dutianyi/OPSD_runs/grpo_thinking_20260907-161843/merged_hf_math_eval}"
STEPS="${STEPS:-30 60 90 120}"
RESULTS_ROOT="${RESULTS_ROOT:-/data/dutianyi/OPSD_eval/math_grpo_thinking_20260907-161843_max16k}"
RUNTIME_DIR="${RUNTIME_DIR:-${RESULTS_ROOT}/runtime}"
JOB_LOG="${JOB_LOG:-/data/dutianyi/OPSD_eval/logs/math_grpo_thinking_20260907-161843_max16k/clusterx_eval.log}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-/data/dutianyi/OPSD_eval/logs/math_grpo_thinking_20260907-161843_max16k/preflight_eval.log}"
EXPECTED_GPUS="${EXPECTED_GPUS:-4}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-${MAX_TOKENS}}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
NATIVE_MAX_MODEL_LEN="${NATIVE_MAX_MODEL_LEN:-${MAX_MODEL_LEN}}"

mkdir -p "${RESULTS_ROOT}" "${RUNTIME_DIR}" "$(dirname -- "${JOB_LOG}")" "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${JOB_LOG}") 2>&1

echo "GRPO 8B 4-GPU 16k evaluation started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"
echo "CHECKPOINT_ROOT=${CHECKPOINT_ROOT}"
echo "STEPS=${STEPS}"
echo "MAX_TOKENS=${MAX_TOKENS} MAX_NEW_TOKENS=${MAX_NEW_TOKENS} MAX_MODEL_LEN=${MAX_MODEL_LEN}"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
[[ "${gpu_count}" == "${EXPECTED_GPUS}" ]] || {
  echo "ERROR: expected ${EXPECTED_GPUS} GPU(s), found ${gpu_count}" >&2
  exit 1
}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "${PREFLIGHT_LOG}"

read -r -a step_list <<< "${STEPS}"
for step in "${step_list[@]}"; do
  model_path="${CHECKPOINT_ROOT}/global_step_${step}_ck"
  [[ -f "${model_path}/config.json" ]] || {
    echo "ERROR: missing merged checkpoint: ${model_path}" >&2
    exit 1
  }
done

for required_path in \
    "${PYTHON_BIN}" \
    "${SCRIPT_DIR}/run_math_benchmarks_8B.sh" \
    "/dutianyi/OPSD/start_vllm.sh" \
    "${SCRIPT_DIR}/stop_vllm.sh"; do
  [[ -e "${required_path}" ]] || {
    echo "ERROR: required path is missing: ${required_path}" >&2
    exit 1
  }
done

bash -n "${SCRIPT_DIR}/run_math_benchmarks_8B.sh" "${SCRIPT_DIR}/stop_vllm.sh"
export PATH="$(dirname -- "${PYTHON_BIN}"):${PATH}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<'PY'
import math_verify
import torch
import transformers
import vllm
print("imports: torch=%s transformers=%s vllm=%s" % (
    torch.__version__, transformers.__version__, vllm.__version__
))
print("cuda_devices:", torch.cuda.device_count())
print("math_verify:", math_verify.__file__)
PY
echo "GRPO_8B_4GPU_16K_EVAL_PREFLIGHT_OK"

CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" \
STEPS="${STEPS}" \
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen3_8b_grpo_thinking}" \
BENCHMARKS="${BENCHMARKS:-MATH500 HMMT25 AIME24 AIME25}" \
GPU_IDS="0 1 2 3" \
PYTHON_BIN="${PYTHON_BIN}" \
START_SCRIPT=/dutianyi/OPSD/start_vllm.sh \
STOP_SCRIPT="${SCRIPT_DIR}/stop_vllm.sh" \
RESULTS_ROOT="${RESULTS_ROOT}" \
RUNTIME_DIR="${RUNTIME_DIR}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}" \
MAX_NUM_SEQS="${MAX_NUM_SEQS:-24}" \
CONCURRENCY="${CONCURRENCY:-24}" \
MAX_TOKENS="${MAX_TOKENS}" \
MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
NATIVE_MAX_MODEL_LEN="${NATIVE_MAX_MODEL_LEN}" \
TIMEOUT="${TIMEOUT:-1800}" \
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-480}" \
VLLM_USE_FLASHINFER_SAMPLER=0 \
AUTO_PREPARE=true \
  bash "${SCRIPT_DIR}/run_math_benchmarks_8B.sh"

echo "GRPO_8B_4GPU_16K_EVAL_OK"
