#!/usr/bin/env bash
set -euo pipefail

# Qwen3-8B thinking-mode GRPO on one node with 8 x 80GB GPUs.
# MODEL_PATH must point to a thinking-capable checkpoint, such as the original
# Qwen/Qwen3-8B. Qwen3-8B-Instruct-2507 is non-thinking-only and is unsuitable.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

ulimit -n 32768

# Paths and run identity.
MODEL_PATH="${MODEL_PATH:-/Qwen3-8B}"
TRAIN_FILE="${TRAIN_FILE:-/mnt/data/user_workspace/xieweiwei/OPD/grpo_train.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/output/grpo_8b_thinking}"
MODEL_TAG="${MODEL_TAG:-qwen3_8b_thinking_grpo}"

# Batch and sequence lengths. TRAIN_BATCH_SIZE counts prompts; each prompt
# produces ROLLOUT_N responses, so the default update contains 24 * 8 samples.
NGPUS_PER_NODE="${NGPUS_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-24}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-12288}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-25680}"
MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))

# vLLM uses two GPUs per replica. With 8 GPUs this creates four rollout
# replicas and leaves more headroom for the 8B model and an 8K response.
ROLLOUT_TP="${ROLLOUT_TP:-2}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.60}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-32768}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-64}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-1.0}"

# Optimizer and trainer settings.
ACTOR_LR="${ACTOR_LR:-1e-6}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-4}"
SAVE_FREQ="${SAVE_FREQ:-30}"

if (( NGPUS_PER_NODE % ROLLOUT_TP != 0 )); then
  echo "NGPUS_PER_NODE (${NGPUS_PER_NODE}) must be divisible by ROLLOUT_TP (${ROLLOUT_TP})." >&2
  exit 1
fi

if [[ ! -f "${TRAIN_FILE}" ]]; then
  echo "Training data not found: ${TRAIN_FILE}" >&2
  exit 1
fi

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=false \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${TRAIN_FILE}" \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.val_max_samples=1 \
  data.dataloader_num_workers=8 \
  data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
  data.max_response_length="${MAX_RESPONSE_LENGTH}" \
  data.filter_overlong_prompts=true \
  data.truncation=error \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_thinking=true \
  actor_rollout_ref.model.use_remove_padding=true \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.actor.optim.lr="${ACTOR_LR}" \
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
  actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKENS_PER_GPU}" \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.fsdp_config.param_offload=false \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION}" \
  actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
  actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS}" \
  actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_NUM_SEQS}" \
  actor_rollout_ref.rollout.free_cache_engine=true \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}" \
  actor_rollout_ref.rollout.top_p="${ROLLOUT_TOP_P}" \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOKENS_PER_GPU}" \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${MAX_TOKENS_PER_GPU}" \
  actor_rollout_ref.ref.fsdp_config.param_offload=false \
  trainer.balance_batch=true \
  trainer.logger=console \
  trainer.project_name=opd_grpo_baseline \
  trainer.experiment_name="${MODEL_TAG}" \
  trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
  trainer.nnodes=1 \
  trainer.total_epochs="${TOTAL_EPOCHS}" \
  trainer.val_before_train=false \
  trainer.test_freq=-1 \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.default_local_dir="${OUTPUT_DIR}" \
  "$@"
