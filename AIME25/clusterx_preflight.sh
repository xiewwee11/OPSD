#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
EXPECTED_GPUS="${EXPECTED_GPUS:-8}"
VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/clusterx_preflight_latest.log}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/dutianyi/data/OPSD_checkpoints/qwen3_4b_continuation_fixed}"

exec > >(tee "${LOG_FILE}") 2>&1
echo "Preflight started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"

echo "Checking GPU allocation..."
gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
if [[ "${gpu_count}" != "${EXPECTED_GPUS}" ]]; then
  echo "ERROR: expected ${EXPECTED_GPUS} GPUs, found ${gpu_count}" >&2
  exit 1
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
[[ "${VLLM_USE_FLASHINFER_SAMPLER}" == "0" ]] || {
  echo "ERROR: VLLM_USE_FLASHINFER_SAMPLER must be 0 for this image" >&2
  exit 1
}
echo "FlashInfer sampler disabled: OK"

echo "Checking mounted workspace and runtime..."
[[ -x "${PYTHON_BIN}" ]] || { echo "ERROR: missing ${PYTHON_BIN}" >&2; exit 1; }
[[ -d "${CHECKPOINT_ROOT}" ]] || {
  echo "ERROR: checkpoint root is not mounted: ${CHECKPOINT_ROOT}" >&2
  exit 1
}
"${PYTHON_BIN}" --version
PATH="$(dirname "${PYTHON_BIN}"):${PATH}" vllm --version

echo "Checking all five evaluation commands..."
CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" DRY_RUN=1 bash "${SCRIPT_DIR}/run_all_checkpoints.sh"

echo "ClusterX preflight passed."
