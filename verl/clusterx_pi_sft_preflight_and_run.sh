#!/usr/bin/env bash
set -Eeuo pipefail

PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
TARGET_SCRIPT="${TARGET_SCRIPT:-/dutianyi/OPSD/verl/run_pi_sft.sh}"
TRAIN_FILE="${TRAIN_FILE:-/dutianyi/OPSD/sft.parquet}"
MODEL_PATH="${MODEL_PATH:-/Qwen3-4B}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-/data/dutianyi/OPSD_train_logs/pi_sft_4b_0905/preflight.log}"

mkdir -p "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${PREFLIGHT_LOG}") 2>&1

echo "OPSD PI SFT preflight started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"

expected_gpus="${NGPUS_PER_NODE:-8}"
gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
[[ "${gpu_count}" == "${expected_gpus}" ]] || {
  echo "ERROR: expected ${expected_gpus} GPUs, found ${gpu_count}" >&2
  exit 1
}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

for required_path in "${PYTHON_BIN}" "${TARGET_SCRIPT}" "${TRAIN_FILE}" "${MODEL_PATH}"; do
  [[ -e "${required_path}" ]] || {
    echo "ERROR: required path is missing: ${required_path}" >&2
    exit 1
  }
done

bash -n "${TARGET_SCRIPT}"
export PATH="$(dirname -- "${PYTHON_BIN}"):${PATH}"
echo "python: $(command -v python)"
echo "torchrun: $(command -v torchrun)"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<'PY'
import torch
import transformers
print("imports: torch=%s transformers=%s" % (torch.__version__, transformers.__version__))
print("cuda_available:", torch.cuda.is_available())
print("cuda_devices:", torch.cuda.device_count())
PY

echo "OPSD_PI_SFT_PREFLIGHT_OK"
exec bash "${TARGET_SCRIPT}"
