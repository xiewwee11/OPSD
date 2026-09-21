#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONUNBUFFERED=1
export PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"

MODEL_PATH="${MODEL_PATH:-/data/safety_verifier/models/Qwen3-8B}"
TRAIN_FILE="${TRAIN_FILE:-/dutianyi/OPSD/limo_sparse.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/dutianyi/OPSD_runs/qwen3_8b_thinking_grpo_clusterx}"
MODEL_TAG="${MODEL_TAG:-qwen3_8b_thinking_grpo_clusterx}"
LOG_PATH="${LOG_PATH:-/data/dutianyi/OPSD_train_logs/qwen3_8b_thinking_grpo_clusterx.log}"

mkdir -p "${OUTPUT_DIR}" "$(dirname "${LOG_PATH}")"

for required in "${MODEL_PATH}" "${TRAIN_FILE}"; do
  if [[ ! -e "${required}" ]]; then
    echo "ERROR: required path is missing: ${required}" >&2
    exit 1
  fi
done

"${PYTHON_BIN}" -c "import torch; import transformers; import vllm; import ray; print('imports ok', torch.__version__)"

echo "[clusterx] preflight passed at $(date -u '+%Y-%m-%dT%H:%M:%SZ')" | tee -a "${LOG_PATH}"

MODEL_PATH="${MODEL_PATH}" \
TRAIN_FILE="${TRAIN_FILE}" \
OUTPUT_DIR="${OUTPUT_DIR}" \
MODEL_TAG="${MODEL_TAG}" \
bash /dutianyi/OPSD/verl/run_grpo_qwen3_8b_thinking.sh "$@" 2>&1 | tee -a "${LOG_PATH}"
