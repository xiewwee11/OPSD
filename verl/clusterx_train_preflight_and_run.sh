#!/usr/bin/env bash
set -Eeuo pipefail

# Shared ClusterX guard for the OPSD 4B/8B training launchers.
# The expensive launcher is started only after the final mounted paths,
# allocation, interpreter, and core imports have been checked in-container.

TARGET_SCRIPT="${TARGET_SCRIPT:?TARGET_SCRIPT must point to the OPSD training script}"
EXPECTED_GPUS="${EXPECTED_GPUS:-8}"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
TRAIN_FILE="${TRAIN_FILE:-/dutianyi/OPSD/limo_sparse.parquet}"
VAL_FILE="${VAL_FILE:-/dutianyi/OPSD/limo_val.parquet}"
STUDENT_MODEL="${STUDENT_MODEL:-/Qwen3-4B}"
TEACHER_MODEL="${TEACHER_MODEL:-${STUDENT_MODEL}}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-/data/dutianyi/OPSD_train_logs/preflight-$(basename -- "${TARGET_SCRIPT}")-$(date '+%Y%m%d-%H%M%S').log}"

# The launchers invoke `python3`; put the validated verl environment first so
# the actual training process uses the same interpreter as the preflight.
export PATH="$(dirname -- "${PYTHON_BIN}"):${PATH}"

mkdir -p "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${PREFLIGHT_LOG}") 2>&1

echo "OPSD training preflight started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
if [[ "${gpu_count}" != "${EXPECTED_GPUS}" ]]; then
    echo "ERROR: expected ${EXPECTED_GPUS} GPUs, found ${gpu_count}" >&2
    exit 1
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

for required_path in "${PYTHON_BIN}" "${TARGET_SCRIPT}" "${TRAIN_FILE}" "${VAL_FILE}" "${STUDENT_MODEL}" "${TEACHER_MODEL}"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "ERROR: required path is missing: ${required_path}" >&2
        exit 1
    fi
done

bash -n "${TARGET_SCRIPT}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<'PY'
import torch
import transformers
import vllm
import ray

print("imports: torch=%s transformers=%s vllm=%s ray=%s" % (
    torch.__version__, transformers.__version__, vllm.__version__, ray.__version__
))
print("cuda_available:", torch.cuda.is_available())
print("cuda_devices:", torch.cuda.device_count())
PY

echo "Preflight paths and imports: OK"
echo "8B safety profile (set by submission when applicable): student vLLM 0.35, teacher vLLM 0.60, PPO token cap 28000"
echo "OPSD_TRAIN_PREFLIGHT_OK"

exec bash "${TARGET_SCRIPT}"
