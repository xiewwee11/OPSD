#!/usr/bin/env bash
set -Eeuo pipefail

# Evaluate one PI-SFT 4B checkpoint on a single GPU. Intended to run as
# independent ClusterX jobs so epoch checkpoints can be scored in parallel.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a merged Hugging Face checkpoint}"
RESULTS_ROOT="${RESULTS_ROOT:-/data/dutianyi/OPSD_eval/math_4b_pi_sft_0905r3}"
STEP_TAG="${STEP_TAG:-$(basename -- "$(dirname -- "${MODEL_PATH}")")}"
RUNTIME_DIR="${RUNTIME_DIR:-/data/dutianyi/OPSD_eval/runtime/math_4b_pi_sft_0905r3_${STEP_TAG}}"
JOB_LOG="${JOB_LOG:-/data/dutianyi/OPSD_eval/logs/math_4b_pi_sft_0905r3/clusterx_eval_${STEP_TAG}.log}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-/data/dutianyi/OPSD_eval/logs/math_4b_pi_sft_0905r3/preflight_${STEP_TAG}.log}"
EXPECTED_GPUS="${EXPECTED_GPUS:-1}"

mkdir -p "${RUNTIME_DIR}" "$(dirname -- "${JOB_LOG}")" "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${JOB_LOG}") 2>&1

echo "OPSD PI-SFT 4B 1-GPU evaluation started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"
echo "MODEL_PATH=${MODEL_PATH}"
echo "STEP_TAG=${STEP_TAG}"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
[[ "${gpu_count}" == "${EXPECTED_GPUS}" ]] || {
  echo "ERROR: expected ${EXPECTED_GPUS} GPU(s), found ${gpu_count}" >&2
  exit 1
}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "${PREFLIGHT_LOG}"

MODEL_PATHS_FILE="${RUNTIME_DIR}/model_path.txt"
printf '%s\n' "${MODEL_PATH}" > "${MODEL_PATHS_FILE}"

for required_path in \
    "${PYTHON_BIN}" \
    "${MODEL_PATH}/config.json" \
    "${MODEL_PATH}/model.safetensors.index.json" \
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
echo "OPSD_PI_SFT_4B_1GPU_EVAL_PREFLIGHT_OK"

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

echo "OPSD_PI_SFT_4B_1GPU_EVAL_OK"
