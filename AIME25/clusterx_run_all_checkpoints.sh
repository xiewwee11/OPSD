#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

: "${CHECKPOINT_ROOT:?CHECKPOINT_ROOT must point to the FSDP checkpoint root}"

STEPS="${STEPS:-24 48 72 96 115}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs/$(basename -- "${CHECKPOINT_ROOT}")}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs/$(basename -- "${CHECKPOINT_ROOT}")}"
JOB_LOG="${JOB_LOG:-${LOG_DIR}/clusterx_eval.log}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-${LOG_DIR}/clusterx_preflight.log}"
EXPECTED_GPUS="${EXPECTED_GPUS:-8}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
DP_SIZE="${DP_SIZE:-8}"
VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-$(basename -- "${CHECKPOINT_ROOT}")_step}"

export EXPECTED_GPUS CUDA_VISIBLE_DEVICES DP_SIZE VLLM_USE_FLASHINFER_SAMPLER MODEL_NAME_PREFIX

mkdir -p "$(dirname -- "${JOB_LOG}")" "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${JOB_LOG}") 2>&1

echo "ClusterX evaluation started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"

CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" \
LOG_FILE="${PREFLIGHT_LOG}" \
STEPS="${STEPS:-}" \
  bash "${SCRIPT_DIR}/clusterx_preflight.sh"

echo "Preflight passed; starting AIME25 evaluation."

CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" \
OUTPUT_ROOT="${OUTPUT_ROOT}" \
LOG_DIR="${LOG_DIR}" \
STEPS="${STEPS:-}" \
  bash "${SCRIPT_DIR}/run_all_checkpoints.sh"

echo "CLUSTERX_AIME25_EVALUATION_OK"
