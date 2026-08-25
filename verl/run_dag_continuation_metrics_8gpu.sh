#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH=.

PYTHON_BIN=${PYTHON_BIN:-python}
INPUT=/mnt/data/user_workspace/xieweiwei/OPD/verl/limo_sparse.parquet
OUTPUT=/mnt/data/user_workspace/xieweiwei/OPD/verl/output/dag_continuation_metrics/metrics.jsonl
MODEL=/Qwen3-4B

"${PYTHON_BIN}" -c "import vllm" || { echo "vLLM is not installed in ${PYTHON_BIN}"; exit 1; }

"${PYTHON_BIN}" examples/on_policy_distillation_trainer/compute_dag_continuation_metrics.py \
    --input "${INPUT}" \
    --output "${OUTPUT}" \
    --student-model "${MODEL}" \
    --teacher-model "${MODEL}" \
    --num-gpus 8 \
    --student-tensor-parallel-size 1 \
    --student-gpu-memory-utilization 0.8 \
    --max-model-len 12200 \
    --max-response-tokens 8192 \
    --temperature 0.6 \
    --top-p 1.0 \
    --selected-logit-chunk-size 256 \
    --trigger-raw-disagreement-threshold 2 \
    --continuation-max-tokens 8 \
    --max-num-seqs 32 \
    --batch-size 32 \
    --dtype bfloat16
