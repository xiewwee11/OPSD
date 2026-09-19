#!/bin/bash
# DASH + verifiable-correctness reward (GRPO, K=8), with TD credit assignment on
# BOTH signals:
#
#   distillation side  adaptive propagation gates over the per-token forward KL
#                      (--adaptive_lambda_method gap, --td_lambda / --td_gamma / --td_alpha)
#   reward side        the terminal 0/1 correctness reward spread back along the
#                      trajectory by TD(lambda)  (--rlvr_gamma / --rlvr_lambda = 0.95)
#
# The group-relative advantage is (R - mean_K) / std_K over K=8 completions per
# prompt, then TD-shaped; the loss is the DASH objective minus rlvr_coef times the
# sampled-token policy gradient.
#
#   bash scripts/run_rlvr_td.sh
#
# Then evaluate:
#   cd eval && RUNS=dash_rlvr_grpo8_td bash run_eval.sh
#
# Memory: rows per device = PER_DEVICE_BS x K, so PER_DEVICE_BS stays at 1 for K=8.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CONDA_BASE=${CONDA_BASE:-/root/miniconda3}
OPSD_ENV=${OPSD_ENV:-$HOME/miniconda3/envs/opsd}
if [[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"; conda activate "$OPSD_ENV" || true
fi
PY="$OPSD_ENV/bin/python"; [[ -x "$PY" ]] || PY=python

CACHE_ROOT=${CACHE_ROOT:-./.cache/opsd}
mkdir -p "$CACHE_ROOT"/{triton,torchinductor,hf,wandb,tmp}
export TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export HF_HOME="$CACHE_ROOT/hf" HF_DATASETS_CACHE="$CACHE_ROOT/hf/datasets"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}" TMPDIR="$CACHE_ROOT/tmp"
export WANDB_DIR="$CACHE_ROOT/wandb" WANDB_MODE="${WANDB_MODE:-offline}"
export TRL_EXPERIMENTAL_SILENCE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

MODEL=${MODEL:-Qwen/Qwen3-1.7B}
OUTPUT_ROOT=${OUTPUT_ROOT:-./runs/dash}
NUM_GPUS=${NUM_GPUS:-8}
PER_DEVICE_BS=${PER_DEVICE_BS:-1}     # x K=8 generations = 8 rows per device
GRAD_ACCUM=${GRAD_ACCUM:-8}
VLLM_UTIL=${VLLM_UTIL:-0.60}
MAX_STEPS=${MAX_STEPS:-200}
SAVE_STEPS=${SAVE_STEPS:-20}
SEED=${SEED:-42}
MAIN_PORT=${MAIN_PORT:-12952}

# ---- reward-side knobs -----------------------------------------------------
RLVR_COEF=${RLVR_COEF:-0.3}           # weight of the policy-gradient term on the DASH anchor
RLVR_NUM_GEN=${RLVR_NUM_GEN:-8}       # K: completions per prompt for the group baseline
RLVR_GAMMA=${RLVR_GAMMA:-0.95}        # TD credit on the reward: discount
RLVR_LAMBDA=${RLVR_LAMBDA:-0.95}      # TD credit on the reward: lambda-return
RLVR_TD_ALPHA=${RLVR_TD_ALPHA:--1.0}  # -1 = no value baseline

RUN_TAG=${RUN_TAG:-dash_rlvr_grpo${RLVR_NUM_GEN}_td}
mkdir -p "$OUTPUT_ROOT"

"$PY" -m accelerate.commands.launch \
    --config_file accelerate.yaml \
    --num_processes "$NUM_GPUS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --main_process_port "$MAIN_PORT" \
    opsd_train.py \
    --model_name_or_path "$MODEL" \
    --output_dir "$OUTPUT_ROOT" --run_config "$RUN_TAG" --seed "$SEED" \
    --learning_rate 5e-6 --max_grad_norm 0.1 \
    --per_device_train_batch_size "$PER_DEVICE_BS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" --gradient_checkpointing \
    --max_steps "$MAX_STEPS" --num_train_epochs 30 \
    --save_steps "$SAVE_STEPS" --logging_steps 2 \
    --attn_implementation flash_attention_2 --torch_dtype bfloat16 \
    --max_length 20000 --max_completion_length 1024 \
    --use_vllm --vllm_mode colocate \
    --vllm_gpu_memory_utilization "$VLLM_UTIL" --vllm_tensor_parallel_size 1 \
    --use_peft --lora_r 64 --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --temperature 1.1 --top_p 0.95 --top_k 20 --lmbda 1 --fixed_teacher \
    `# ---- distillation side: DASH gates + TD aggregation -------------` \
    --beta 0 \
    --jsd_token_clip 0.05 \
    --top_k_loss 0 \
    --adaptive_lambda_method gap \
    --adaptive_lambda_beta 5.0 \
    --lambda_sign -1.0 \
    --td_lambda 0.5 \
    --td_gamma 1.0 \
    --td_alpha -1.0 \
    `# ---- reward side: GRPO K=8 + TD credit --------------------------` \
    --rlvr_coef "$RLVR_COEF" \
    --rlvr_num_gen "$RLVR_NUM_GEN" \
    --rlvr_scale_rewards True \
    --rlvr_gamma "$RLVR_GAMMA" \
    --rlvr_lambda "$RLVR_LAMBDA" \
    --rlvr_td_alpha "$RLVR_TD_ALPHA" \
    --wandb_project OPSD

echo "==== done -> $OUTPUT_ROOT/$RUN_TAG ===="
