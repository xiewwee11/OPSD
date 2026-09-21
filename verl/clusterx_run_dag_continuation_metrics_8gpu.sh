#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

INPUT="${INPUT:-/dutianyi/OPSD/data/limo_sparse_full_725.parquet}"
MODEL="${MODEL:-/dutianyi/data/safety_verifier/models/Qwen3-4B-Instruct}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/dutianyi/data/dutianyi/OPSD_checkpoints/dag_continuation_metrics_725}"
OUTPUT="${OUTPUT:-${OUTPUT_ROOT}/metrics.jsonl}"
NUM_GPUS="${NUM_GPUS:-8}"
EXPECTED_GPUS="${EXPECTED_GPUS:-${NUM_GPUS}}"

mkdir -p "${OUTPUT_ROOT}"

INPUT="${INPUT}" \
MODEL="${MODEL}" \
OUTPUT_ROOT="${OUTPUT_ROOT}" \
NUM_GPUS="${NUM_GPUS}" \
EXPECTED_GPUS="${EXPECTED_GPUS}" \
  bash "${SCRIPT_DIR}/clusterx_preflight_dag_continuation_metrics_8gpu.sh"

echo "Preflight passed; starting full DAG continuation metrics run."

INPUT="${INPUT}" \
MODEL="${MODEL}" \
OUTPUT="${OUTPUT}" \
NUM_GPUS="${NUM_GPUS}" \
  bash "${SCRIPT_DIR}/run_dag_continuation_metrics_8gpu.sh"

echo "CLUSTERX_DAG_CONTINUATION_METRICS_OK"
