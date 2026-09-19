#!/bin/bash
# Official DASH implementation on Qwen/Qwen3-4B using four identical DDP ranks.
#
# This deliberately keeps the repository's native architecture:
#   - student and privileged teacher are the same local model;
#   - --fixed_teacher disables LoRA for each rank's teacher forward pass;
#   - vLLM runs colocated on every training GPU for on-policy student rollouts.
# No external teacher process, FSDP, VERL loss, or top-k KL approximation is used.
#
# The context budget follows the supplied VERL reference:
#   student total context: 12,288 tokens; rollout: up to 8,192 tokens.
# In this official trainer --max_length is shared. Student prompts are therefore
# capped at 4,096 (= 12,288 - 8,192) during vLLM preparation. The teacher input
# is [privileged teacher prompt, student rollout]; it has no separately exposed
# cap in the official repository and must fit the Qwen model's native context.
#
# Standard four-rank DDP cannot make global batch 30. This uses the nearest
# regular batch: 32 = 4 GPUs x 2 examples/GPU x 4 accumulation steps.
#
# Usage:
#   source /mnt/data/user_workspace/xww/opd/bin/activate
#   bash scripts/run_dash_4b_4gpu_official_longctx.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CONDA_BASE=${CONDA_BASE:-/root/miniconda3}
OPSD_ENV=${OPSD_ENV:-$HOME/miniconda3/envs/opsd}
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$OPSD_ENV" || true
  PY="$OPSD_ENV/bin/python"
else
  PY=python
fi
[[ -x "$PY" ]] || PY=python

CACHE_ROOT=${CACHE_ROOT:-./.cache/opsd}
mkdir -p "$CACHE_ROOT"/{triton,torchinductor,hf,wandb,tmp}
export TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export HF_HOME="$CACHE_ROOT/hf" HF_DATASETS_CACHE="$CACHE_ROOT/hf/datasets"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}" TMPDIR="$CACHE_ROOT/tmp"
export WANDB_DIR="$CACHE_ROOT/wandb" WANDB_MODE="${WANDB_MODE:-disabled}" WANDB_SILENT=true
export TRL_EXPERIMENTAL_SILENCE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export HF_HUB_VERBOSITY="${HF_HUB_VERBOSITY:-error}" TRANSFORMERS_VERBOSITY="${TRANSFORMERS_VERBOSITY:-error}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore::FutureWarning}"

MODEL=${MODEL:-/mnt/data/user_workspace/xww/Qwen3-4B}
TRAIN_DATASET=${TRAIN_DATASET:-/mnt/data/user_workspace/xww/OPD/verl/limo_solution.parquet}
# The DASH entry point does not evaluate; this is retained as a launcher placeholder.
EVAL_DATASET=${EVAL_DATASET:-/mnt/data/user_workspace/xww/OPD/verl/limo_val.parquet}
OUTPUT_ROOT=${OUTPUT_ROOT:-./runs/dash_4b_4gpu_official_longctx}
RUN_TAG=${RUN_TAG:-dash_4b_4gpu_gbs32_ctx12288_out8192}
NUM_GPUS=${NUM_GPUS:-4}
PER_DEVICE_BS=${PER_DEVICE_BS:-2}
GRAD_ACCUM=${GRAD_ACCUM:-4}
VLLM_UTIL=${VLLM_UTIL:-0.50}
MAX_LENGTH=${MAX_LENGTH:-12288}
MAX_COMPLETION_LENGTH=${MAX_COMPLETION_LENGTH:-8192}
MAX_STEPS=${MAX_STEPS:--1}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-3}
SEED=${SEED:-42}
NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-3}
MAIN_PORT=${MAIN_PORT:-12953}
GLOBAL_BATCH=$((NUM_GPUS * PER_DEVICE_BS * GRAD_ACCUM))
STUDENT_PROMPT_CAP=$((MAX_LENGTH - MAX_COMPLETION_LENGTH))

IFS=',' read -r -a visible_gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
if [[ "$NUM_GPUS" -ne 4 ]]; then
  echo "ERROR: this launch requires exactly 4 training GPUs; got NUM_GPUS=$NUM_GPUS." >&2
  exit 2
fi
if [[ ${#visible_gpu_ids[@]} -ne "$NUM_GPUS" ]]; then
  echo "ERROR: CUDA_VISIBLE_DEVICES must expose exactly $NUM_GPUS GPUs; got '$CUDA_VISIBLE_DEVICES'." >&2
  exit 2
fi
if [[ "$MAX_LENGTH" -le "$MAX_COMPLETION_LENGTH" ]]; then
  echo "ERROR: MAX_LENGTH must exceed MAX_COMPLETION_LENGTH." >&2
  exit 2
fi
if [[ "$GLOBAL_BATCH" -ne 32 ]]; then
  echo "ERROR: this standard-DDP script is pinned to global batch 32 = 4 x 2 x 4; got $GLOBAL_BATCH." >&2
  exit 2
fi

mkdir -p "$OUTPUT_ROOT"
echo "DASH official | GPUs=$NUM_GPUS | global batch=$GLOBAL_BATCH"
echo "Student context <= $MAX_LENGTH: prompt <= $STUDENT_PROMPT_CAP, completion <= $MAX_COMPLETION_LENGTH"
echo "Teacher context = privileged teacher prompt + the sampled completion (no separate cap in DASH)."

"$PY" -m accelerate.commands.launch \
    --config_file accelerate.yaml \
    --num_processes "$NUM_GPUS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --main_process_port "$MAIN_PORT" \
    opsd_train.py \
    --model_name_or_path "$MODEL" \
    --train_dataset_path "$TRAIN_DATASET" --eval_dataset_path "$EVAL_DATASET" \
    --output_dir "$OUTPUT_ROOT" --run_config "$RUN_TAG" --seed "$SEED" \
    --learning_rate 3e-6 --max_grad_norm 0.1 \
    --per_device_train_batch_size "$PER_DEVICE_BS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" --gradient_checkpointing \
    --max_steps "$MAX_STEPS" --num_train_epochs "$NUM_TRAIN_EPOCHS" \
    --save_strategy epoch --save_total_limit "$SAVE_TOTAL_LIMIT" --logging_steps 2 \
    --attn_implementation flash_attention_2 --torch_dtype bfloat16 \
    --max_length "$MAX_LENGTH" --max_completion_length "$MAX_COMPLETION_LENGTH" \
    --use_vllm --vllm_mode colocate \
    --vllm_gpu_memory_utilization "$VLLM_UTIL" --vllm_tensor_parallel_size 1 \
    --use_peft --lora_r 64 --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --temperature 1.1 --top_p 0.95 --top_k 20 --lmbda 1 --fixed_teacher \
    `# ---- DASH ------------------------------------------------------` \
    --beta 0 \
    --jsd_token_clip 0.05 \
    --top_k_loss 32 \
    --adaptive_lambda_method gap \
    --adaptive_lambda_beta 5.0 \
    --lambda_sign -1.0 \
    --td_lambda 0.5 \
    --td_gamma 1.0 \
    --td_alpha -1.0 \
    --wandb_project OPSD

echo "==== done -> $OUTPUT_ROOT/$RUN_TAG ===="
