#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#GPU_IDS[@]} != 8 )); then
    echo "Error: this script requires exactly 8 visible GPUs; got CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
    exit 2
fi

INPUT_FILE="${INPUT_FILE:-${SCRIPT_DIR}/limo_sparse.parquet}"
TEACHER_MODEL="${TEACHER_MODEL:-/Qwen3-4B}"
BASE_STUDENT_MODEL="${BASE_STUDENT_MODEL:-/Qwen3-4B}"
STEP19_STUDENT_MODEL="${STEP19_STUDENT_MODEL:-${SCRIPT_DIR}/output/qwen3_4b_8h100_reverse_k1_pg_sparse/global_step_19_ck}"

OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/output/dag_pg_opd_metrics}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

NUM_GPUS="${NUM_GPUS:-8}"
TOPK="${TOPK:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-12480}"
MAX_RESPONSE_TOKENS="${MAX_RESPONSE_TOKENS:-8192}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.6}"
KL_TEMPERATURE="${KL_TEMPERATURE:-1.0}"
LOG_PROB_MIN_CLAMP="${LOG_PROB_MIN_CLAMP:--10}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
BATCH_SIZE="${BATCH_SIZE:-64}"
SELECTED_LOGIT_CHUNK_SIZE="${SELECTED_LOGIT_CHUNK_SIZE:-256}"

run_evaluation() {
    local run_name="$1"
    local student_model="$2"
    local output_file="${OUTPUT_DIR}/${run_name}.jsonl"
    local log_file="${LOG_DIR}/${run_name}.log"

    echo "Starting ${run_name}"
    echo "Student: ${student_model}"
    echo "Teacher: ${TEACHER_MODEL}"
    echo "Output:  ${output_file}"

    python "${SCRIPT_DIR}/examples/on_policy_distillation_trainer/compute_dag_reverse_kl.py" \
        --input "${INPUT_FILE}" \
        --output "${output_file}" \
        --student-model "${student_model}" \
        --teacher-model "${TEACHER_MODEL}" \
        --num-gpus "${NUM_GPUS}" \
        --student-tensor-parallel-size 1 \
        --student-gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --max-response-tokens "${MAX_RESPONSE_TOKENS}" \
        --temperature "${ROLLOUT_TEMPERATURE}" \
        --top-p 1.0 \
        --topk "${TOPK}" \
        --kl-temperature "${KL_TEMPERATURE}" \
        --log-prob-min-clamp "${LOG_PROB_MIN_CLAMP}" \
        --selected-logit-chunk-size "${SELECTED_LOGIT_CHUNK_SIZE}" \
        --max-num-seqs "${MAX_NUM_SEQS}" \
        --batch-size "${BATCH_SIZE}" \
        --dtype bfloat16 \
        --enable-prefix-caching \
        2>&1 | tee "${log_file}"
}

# Run sequentially because each evaluation uses all eight GPUs.
run_evaluation "qwen3_4b_base" "${BASE_STUDENT_MODEL}"
run_evaluation "qwen3_4b_reverse_k1_pg_sparse_step19" "${STEP19_STUDENT_MODEL}"

echo "All evaluations completed. Results are in ${OUTPUT_DIR}."
