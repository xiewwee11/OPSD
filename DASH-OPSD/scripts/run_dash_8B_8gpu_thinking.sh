#!/usr/bin/env bash
# Qwen3-8B DASH training with thinking enabled on one 8-GPU node.
#
# Defaults target 8 x A800/H800/H100 80GB:
#   global batch = 8 GPUs x 1 sample/GPU x 4 accumulation steps = 32
#   context      = 4,096 prompt tokens + up to 8,192 completion tokens
#   rollout      = one independent colocated vLLM engine per GPU (TP=1)
#
# Usage (activate the repository's pinned environment first):
#   conda activate opsd
#   bash scripts/run_dash_8B_8gpu_thinking.sh
#
# Common overrides:
#   MODEL=/path/to/Qwen3-8B \
#   TRAIN_DATASET=/path/to/train.parquet \
#   OUTPUT_ROOT=./runs/my_run \
#   bash scripts/run_dash_8B_8gpu_thinking.sh
#
# If an 80GB card still runs out of memory because of another process, first
# try VLLM_UTIL=0.30. VLLM_SLEEP=1 saves more memory but reduces throughput.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Prefer an explicitly supplied interpreter, then the active virtual/conda
# environment. Falling back to `python` makes the preflight error actionable.
if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="${PYTHON_BIN}"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    PY="${VIRTUAL_ENV}/bin/python"
else
    PY="$(command -v python || true)"
fi

die() {
    echo "ERROR: $*" >&2
    exit 2
}

[[ -n "${PY}" && -x "${PY}" ]] || die \
    "No Python interpreter found. Activate the opsd environment or set PYTHON_BIN."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TRL_EXPERIMENTAL_SILENCE=1
export HF_HUB_VERBOSITY="${HF_HUB_VERBOSITY:-error}"
export TRANSFORMERS_VERBOSITY="${TRANSFORMERS_VERBOSITY:-error}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore::FutureWarning}"

CACHE_ROOT="${CACHE_ROOT:-${REPO_ROOT}/.cache/opsd}"
mkdir -p "${CACHE_ROOT}"/{triton,torchinductor,hf,wandb,tmp}
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export HF_HOME="${CACHE_ROOT}/hf"
export HF_DATASETS_CACHE="${CACHE_ROOT}/hf/datasets"
export TMPDIR="${CACHE_ROOT}/tmp"
export WANDB_DIR="${CACHE_ROOT}/wandb"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_SILENT="${WANDB_SILENT:-true}"

# Qwen/Qwen3-8B is downloaded once into the shared HF cache when MODEL is not
# a local path. Point MODEL at a pre-downloaded checkpoint to avoid startup I/O.
MODEL="${MODEL:-Qwen/Qwen3-8B}"
TRAIN_DATASET="${TRAIN_DATASET:-/mnt/data/user_workspace/xieweiwei/OPD/verl/limo_solution.parquet}"
EVAL_DATASET="${EVAL_DATASET:-/mnt/data/user_workspace/xieweiwei/OPD/verl/limo_val.parquet}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${REPO_ROOT}/accelerate_8gpu_8b.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs/dash_8b_8gpu_thinking}"
RUN_TAG="${RUN_TAG:-dash_8b_8gpu_think}"

NUM_GPUS="${NUM_GPUS:-8}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
EXPECTED_GLOBAL_BATCH="${EXPECTED_GLOBAL_BATCH:-32}"
MAX_LENGTH="${MAX_LENGTH:-16480}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-12288}"
VLLM_UTIL="${VLLM_UTIL:-0.4}"
VLLM_SLEEP="${VLLM_SLEEP:-0}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-2}"

LEARNING_RATE="${LEARNING_RATE:-3e-6}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
MAX_STEPS="${MAX_STEPS:--1}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-3}"
SEED="${SEED:-42}"
MAIN_PORT="${MAIN_PORT:-12954}"

GLOBAL_BATCH=$((NUM_GPUS * PER_DEVICE_BS * GRAD_ACCUM))
STUDENT_PROMPT_CAP=$((MAX_LENGTH - MAX_COMPLETION_LENGTH))

IFS=',' read -r -a VISIBLE_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
[[ "${NUM_GPUS}" -eq 8 ]] || die \
    "This launcher requires NUM_GPUS=8; got ${NUM_GPUS}."
[[ "${#VISIBLE_GPU_IDS[@]}" -eq "${NUM_GPUS}" ]] || die \
    "CUDA_VISIBLE_DEVICES must expose exactly ${NUM_GPUS} GPUs; got '${CUDA_VISIBLE_DEVICES}'."
[[ "${MAX_LENGTH}" -gt "${MAX_COMPLETION_LENGTH}" ]] || die \
    "MAX_LENGTH must be greater than MAX_COMPLETION_LENGTH."
[[ "${GLOBAL_BATCH}" -eq "${EXPECTED_GLOBAL_BATCH}" ]] || die \
    "Global batch is ${GLOBAL_BATCH}, expected ${EXPECTED_GLOBAL_BATCH}. Adjust PER_DEVICE_BS/GRAD_ACCUM or explicitly set EXPECTED_GLOBAL_BATCH."
[[ "${VLLM_SLEEP}" == 0 || "${VLLM_SLEEP}" == 1 ]] || die \
    "VLLM_SLEEP must be 0 or 1."
[[ -f "${ACCELERATE_CONFIG}" ]] || die \
    "Accelerate config not found: ${ACCELERATE_CONFIG}"
[[ -f "${TRAIN_DATASET}" ]] || die \
    "Training dataset not found: ${TRAIN_DATASET}"
[[ -f "${EVAL_DATASET}" ]] || die \
    "Validation placeholder not found: ${EVAL_DATASET}"

# Treat only explicit filesystem-style values as local model paths. A Hub ID
# such as Qwen/Qwen3-8B also contains '/', but should not be checked locally.
if [[ "${MODEL}" == /* || "${MODEL}" == ./* || "${MODEL}" == ../* ]]; then
    [[ -f "${MODEL}/config.json" ]] || die \
        "Local model does not contain config.json: ${MODEL}"
fi

"${PY}" - <<'PY'
import importlib.util
import sys

required = ("torch", "transformers", "accelerate", "trl", "peft", "deepspeed", "vllm", "flash_attn")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    print("ERROR: missing Python packages: " + ", ".join(missing), file=sys.stderr)
    print("Use the environment pinned by environment.yml before launching.", file=sys.stderr)
    raise SystemExit(2)
PY

mkdir -p "${OUTPUT_ROOT}"

TRAIN_ARGS=(
    --model_name_or_path "${MODEL}"
    --train_dataset_path "${TRAIN_DATASET}"
    --eval_dataset_path "${EVAL_DATASET}"
    --output_dir "${OUTPUT_ROOT}"
    --run_config "${RUN_TAG}"
    --seed "${SEED}"

    --learning_rate "${LEARNING_RATE}"
    --max_grad_norm 0.1
    --per_device_train_batch_size "${PER_DEVICE_BS}"
    --gradient_accumulation_steps "${GRAD_ACCUM}"
    --gradient_checkpointing
    --gradient_checkpointing_kwargs '{"use_reentrant":false}'
    --max_steps "${MAX_STEPS}"
    --num_train_epochs "${NUM_TRAIN_EPOCHS}"
    --save_strategy epoch
    --save_total_limit "${SAVE_TOTAL_LIMIT}"
    --logging_steps 2
    --dataloader_num_workers "${DATALOADER_WORKERS}"
    --tf32 true

    --attn_implementation flash_attention_2
    --torch_dtype bfloat16
    --max_length "${MAX_LENGTH}"
    --max_completion_length "${MAX_COMPLETION_LENGTH}"

    --use_vllm
    --vllm_mode colocate
    --vllm_gpu_memory_utilization "${VLLM_UTIL}"
    --vllm_tensor_parallel_size 1

    --use_peft
    --lora_r 64
    --lora_alpha 128
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj

    # Both views use Qwen3's thinking chat template. Student thinking is not
    # enabled by default in opsd_train.py, so this flag is essential.
    --student_thinking
    --teacher_thinking
    --temperature 0.6
    --top_p 0.95
    --top_k 20
    --lmbda 1
    --fixed_teacher

    # DASH objective. Top-k JSD is substantially cheaper than materializing
    # full-vocabulary loss tensors over an 8K-token thinking completion.
    --beta 0
    --jsd_token_clip 0.05
    --top_k_loss 32
    --adaptive_lambda_method gap
    --adaptive_lambda_beta 5.0
    --lambda_sign -1.0
    --td_lambda 0.5
    --td_gamma 1.0
    --td_alpha -1.0
    --wandb_project OPSD
)

if [[ "${DATALOADER_WORKERS}" -gt 0 ]]; then
    TRAIN_ARGS+=(--dataloader_persistent_workers)
fi
if [[ "${VLLM_SLEEP}" == 1 ]]; then
    TRAIN_ARGS+=(--vllm_enable_sleep_mode)
fi

LAUNCH_CMD=(
    "${PY}" -m accelerate.commands.launch
    --config_file "${ACCELERATE_CONFIG}"
    --num_processes "${NUM_GPUS}"
    --gradient_accumulation_steps "${GRAD_ACCUM}"
    --main_process_port "${MAIN_PORT}"
    opsd_train.py
    "${TRAIN_ARGS[@]}"
    "$@"
)

echo "DASH Qwen3-8B thinking | GPUs=${NUM_GPUS} | global batch=${GLOBAL_BATCH}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Student context <= ${MAX_LENGTH}: prompt <= ${STUDENT_PROMPT_CAP}, completion <= ${MAX_COMPLETION_LENGTH}"
echo "vLLM: 8 data-parallel engines, TP=1, utilization=${VLLM_UTIL}, sleep=${VLLM_SLEEP}"
echo "Output: ${OUTPUT_ROOT}/${RUN_TAG}"

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf 'Command:'
    printf ' %q' "${LAUNCH_CMD[@]}"
    printf '\n'
    exit 0
fi

"${LAUNCH_CMD[@]}"

echo "==== done -> ${OUTPUT_ROOT}/${RUN_TAG} ===="
