#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="${SCRIPT_DIR}/run_dag_continuation_metrics_8gpu.sh"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
EXPECTED_GPUS="${EXPECTED_GPUS:-8}"
INPUT="${INPUT:-/dutianyi/OPSD/data/limo_sparse_bootstrap.parquet}"
MODEL="${MODEL:-/dutianyi/data/safety_verifier/models/Qwen3-4B-Instruct}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/dutianyi/data/dutianyi/OPSD_checkpoints/dag_continuation_metrics}"
LOG_DIR="${OUTPUT_ROOT}/logs"
LOG_FILE="${LOG_DIR}/clusterx_preflight_latest.log"

mkdir -p "${LOG_DIR}"
exec > >(tee "${LOG_FILE}") 2>&1

echo "Preflight started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
if [[ "${gpu_count}" != "${EXPECTED_GPUS}" ]]; then
    echo "ERROR: expected ${EXPECTED_GPUS} GPUs, found ${gpu_count}" >&2
    exit 1
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

for required_path in "${PYTHON_BIN}" "${INPUT}" "${MODEL}" "${LAUNCHER}"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "ERROR: required path is missing: ${required_path}" >&2
        exit 1
    fi
done

if [[ ! -w "${OUTPUT_ROOT}" ]]; then
    echo "ERROR: output root is not writable: ${OUTPUT_ROOT}" >&2
    exit 1
fi

available_kib="$(df -Pk "${OUTPUT_ROOT}" | awk 'NR == 2 {print $4}')"
required_kib=$((300 * 1024 * 1024))
if (( available_kib < required_kib )); then
    echo "ERROR: output root has less than 300 GiB available" >&2
    exit 1
fi
echo "output storage: OK (at least 300 GiB available)"

"${PYTHON_BIN}" - "${EXPECTED_GPUS}" <<'PY'
import sys
import pandas
import pyarrow
import torch
import transformers
import vllm

print("python imports: OK")
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda devices:", torch.cuda.device_count())
print("vllm:", vllm.__version__)
expected_gpus = int(sys.argv[1])
if torch.cuda.device_count() != expected_gpus:
    raise SystemExit(f"expected torch to see {expected_gpus} GPUs")
PY

bash -n "${LAUNCHER}"
DRY_RUN=true bash "${LAUNCHER}"

echo "CLUSTERX_DAG_CONTINUATION_METRICS_PREFLIGHT_OK"
