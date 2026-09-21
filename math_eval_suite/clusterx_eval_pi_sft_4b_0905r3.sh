#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
MODEL_PATHS_FILE="${MODEL_PATHS_FILE:-${SCRIPT_DIR}/model_paths_qwen3_4b_pi_sft_0905r3.txt}"
RESULTS_ROOT="${RESULTS_ROOT:-/data/dutianyi/OPSD_eval/math_4b_pi_sft_0905r3}"
RUNTIME_DIR="${RUNTIME_DIR:-${RESULTS_ROOT}/runtime}"
JOB_LOG="${JOB_LOG:-${RESULTS_ROOT}/clusterx_eval.log}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-${RESULTS_ROOT}/preflight.log}"

mkdir -p "$(dirname -- "${JOB_LOG}")" "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${JOB_LOG}") 2>&1

echo "OPSD PI-SFT 4B math evaluation started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
[[ "${gpu_count}" == "8" ]] || {
  echo "ERROR: expected 8 GPUs, found ${gpu_count}" >&2
  exit 1
}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "${PREFLIGHT_LOG}"

MODEL_PATH="$(grep -vE '^[[:space:]]*(#|$)' "${MODEL_PATHS_FILE}" | head -n 1)"
for required_path in \
    "${PYTHON_BIN}" \
    "${MODEL_PATHS_FILE}" \
    "${MODEL_PATH}/config.json" \
    "${SCRIPT_DIR}/run_math_benchmarks_4B.sh" \
    "/dutianyi/OPSD/start_vllm.sh" \
    "${SCRIPT_DIR}/stop_vllm.sh"; do
  [[ -e "${required_path}" ]] || {
    echo "ERROR: required path is missing: ${required_path}" >&2
    exit 1
  }
done

bash -n "${SCRIPT_DIR}/run_math_benchmarks_4B.sh" "${SCRIPT_DIR}/stop_vllm.sh"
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
echo "MODEL_PATH=${MODEL_PATH}"
echo "OPSD_PI_SFT_MATH_EVAL_PREFLIGHT_OK"

MODEL_PATHS_FILE="${MODEL_PATHS_FILE}" \
BENCHMARKS="${BENCHMARKS:-MATH500 HMMT25 AIME24 AIME25}" \
GPU_IDS="0" \
PYTHON_BIN="${PYTHON_BIN}" \
START_SCRIPT=/dutianyi/OPSD/start_vllm.sh \
STOP_SCRIPT="${SCRIPT_DIR}/stop_vllm.sh" \
RESULTS_ROOT="${RESULTS_ROOT}" \
RUNTIME_DIR="${RUNTIME_DIR}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}" \
MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}" \
CONCURRENCY="${CONCURRENCY:-32}" \
VLLM_USE_FLASHINFER_SAMPLER=0 \
AUTO_PREPARE=true \
  bash "${SCRIPT_DIR}/run_math_benchmarks_4B.sh"

echo "OPSD_PI_SFT_MATH_EVAL_OK"
