#!/usr/bin/env bash
set -euo pipefail

# Memory-efficient OPSD top-k forward-KL on the 725-row sparse LIMO set.
#
# Important: OPSD has two independent top-k controls:
#   1. ROLLOUT_TOP_K truncates student sampling (official scripts use 20).
#   2. LOSS_TOP_K selects the teacher support for the distillation loss.
#      Both teacher and student are renormalized on that support.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Run against the checked-out verl source, regardless of the caller's current
# directory.  Otherwise Python can import an older installed `verl`, whose
# Hydra schema does not define `actor_rollout_ref.model.enable_thinking`.
cd "${SCRIPT_DIR}"


export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONUNBUFFERED=1
# The model already lives on a local filesystem. Avoid an additional shared-
#memory copy inside a 200-GiB job cgroup.
export STUDENT_MODEL_USE_SHM="${STUDENT_MODEL_USE_SHM:-true}"

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#GPU_IDS[@]} != 8 )); then
    echo "Error: this launch config requires 8 visible GPUs (6 Student + 2 fixed Teacher); got ${CUDA_VISIBLE_DEVICES}" >&2
    exit 2
fi

STUDENT_MODEL="${STUDENT_MODEL:-/Qwen3-4B}"
TEACHER_MODEL="${TEACHER_MODEL:-/Qwen3-4B}"
TRAIN_FILE="${TRAIN_FILE:-${SCRIPT_DIR}/../limo_sparse.parquet}"
VAL_FILE="${VAL_FILE:-${SCRIPT_DIR}/../limo_val.parquet}"

for required_path in "${STUDENT_MODEL}" "${TEACHER_MODEL}" "${TRAIN_FILE}" "${VAL_FILE}"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "Error: required path does not exist: ${required_path}" >&2
        exit 2
    fi
done

OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/output/qwen3_4b_opsd_baseline}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# Five prompts per Student H100. 725 / 30 gives 24 complete optimizer batches
# per epoch and the global batch is divisible by all six actor ranks.
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-30}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-30}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-32000}"
ACTOR_LR="${ACTOR_LR:-3e-6}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-4}"
SAVE_FREQ="${SAVE_FREQ:-24}"

# OPSD hyperparameters. The loss support K is independently overridable.
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
ROLLOUT_TOP_K="${ROLLOUT_TOP_K:-16}"
LOSS_TOP_K="${LOSS_TOP_K:-16}"
LOSS_TOKEN_CLIP="${LOSS_TOKEN_CLIP:-0.05}"

# 512 bounds the temporary fp32 chunk to roughly 512 * vocab_size values.
# This avoids the extra full [tokens, vocab] log_softmax allocation at the
# cost of additional logsumexp kernel launches.
CHUNKED_TOPK_CHUNK_SIZE="${CHUNKED_TOPK_CHUNK_SIZE:-512}"

MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8192}"
STUDENT_MAX_MODEL_LEN="${STUDENT_MAX_MODEL_LEN:-12480}"
STUDENT_MAX_NUM_SEQS="${STUDENT_MAX_NUM_SEQS:-16}"
STUDENT_MAX_NUM_BATCHED_TOKENS="${STUDENT_MAX_NUM_BATCHED_TOKENS:-32000}"
STUDENT_GPU_MEMORY_UTILIZATION="${STUDENT_GPU_MEMORY_UTILIZATION:-0.75}"
TEACHER_MAX_MODEL_LEN="${TEACHER_MAX_MODEL_LEN:-12480}"
TEACHER_MAX_NUM_SEQS="${TEACHER_MAX_NUM_SEQS:-48}"
# Teacher prompt-logprob scoring materializes a fp32 vocabulary distribution.
# Keep each prefill chunk small enough for 80-GiB GPUs when requesting top-k=32.
TEACHER_MAX_NUM_BATCHED_TOKENS="${TEACHER_MAX_NUM_BATCHED_TOKENS:-15000}"
TEACHER_GPU_MEMORY_UTILIZATION="${TEACHER_GPU_MEMORY_UTILIZATION:-0.75}"
AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-8}"

PROJECT_NAME="${PROJECT_NAME:-4b_opsd_baseline}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_4b_opsd_baseline}"
LOG_FILE="${LOG_DIR}/${EXPERIMENT_NAME}-$(date '+%Y%m%d-%H%M%S').log"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=false \
    algorithm.rollout_correction.bypass_mode=true \
    algorithm.rollout_correction.loss_type=ppo_clip \
    \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.prompt_key=prompt \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.val_batch_size=1 \
    data.val_max_samples=1 \
    data.validation_shuffle=false \
    data.max_prompt_length=2048 \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=true \
    data.truncation=error \
    data.shuffle=true \
    data.seed=42 \
    data.dataloader_num_workers=6 \
    data.train_max_samples=-1 \
    \
    actor_rollout_ref.model.path="${STUDENT_MODEL}" \
    actor_rollout_ref.model.use_shm=${STUDENT_MODEL_USE_SHM} \
    actor_rollout_ref.model.enable_thinking=false \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.enable_activation_offload=false \
    actor_rollout_ref.model.use_fused_kernels=false \
    \
    actor_rollout_ref.actor.strategy=fsdp \
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.03 \
    actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
    actor_rollout_ref.actor.optim.min_lr_ratio=0.2 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.shuffle=false \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.calculate_entropy=false \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.use_torch_compile=false \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=false \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.data_parallel_size=1 \
    actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
    actor_rollout_ref.rollout.prompt_length=2048 \
    actor_rollout_ref.rollout.response_length=${MAX_RESPONSE_LENGTH} \
    actor_rollout_ref.rollout.max_model_len=${STUDENT_MAX_MODEL_LEN} \
    actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE} \
    actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P} \
    actor_rollout_ref.rollout.top_k=${ROLLOUT_TOP_K} \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.gpu_memory_utilization=${STUDENT_GPU_MEMORY_UTILIZATION} \
    actor_rollout_ref.rollout.multi_stage_wake_up=true \
    actor_rollout_ref.rollout.free_cache_engine=true \
    actor_rollout_ref.rollout.enable_chunked_prefill=true \
    actor_rollout_ref.rollout.enable_prefix_caching=false \
    actor_rollout_ref.rollout.enforce_eager=false \
    actor_rollout_ref.rollout.max_num_batched_tokens=${STUDENT_MAX_NUM_BATCHED_TOKENS} \
    actor_rollout_ref.rollout.max_num_seqs=${STUDENT_MAX_NUM_SEQS} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512 \
    +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.rebuild_group=false \
    actor_rollout_ref.rollout.disable_log_stats=false \
    actor_rollout_ref.rollout.agent.num_workers=${AGENT_NUM_WORKERS} \
    \
    distillation.enabled=true \
    distillation.sync_teacher_weights=false \
    distillation.teacher_update_mode=fixed \
    distillation.continuation.enabled=false \
    distillation.n_gpus_per_node=2 \
    distillation.nnodes=1 \
    distillation.distillation_loss.loss_mode=forward_kl_topk \
    distillation.distillation_loss.topk=${LOSS_TOP_K} \
    distillation.distillation_loss.use_policy_gradient=false \
    distillation.distillation_loss.use_task_rewards=false \
    distillation.distillation_loss.loss_max_clamp=${LOSS_TOKEN_CLIP} \
    distillation.distillation_loss.log_prob_min_clamp=null \
    distillation.distillation_loss.token_mask.mode=none \
    distillation.distillation_loss.renormalize_topk=true \
    distillation.distillation_loss.teacher_logprob_temperature=${ROLLOUT_TEMPERATURE} \
    distillation.distillation_loss.use_chunked_topk=true \
    distillation.distillation_loss.chunked_topk_chunk_size=${CHUNKED_TOPK_CHUNK_SIZE} \
    \
    distillation.teacher_models.teacher_model.model_path="${TEACHER_MODEL}" \
    distillation.teacher_models.teacher_model.apply_chat_template_kwargs='{enable_thinking: false}' \
    distillation.teacher_models.teacher_model.inference.name=vllm \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1 \
    distillation.teacher_models.teacher_model.inference.data_parallel_size=1 \
    distillation.teacher_models.teacher_model.inference.prompt_length=4096 \
    distillation.teacher_models.teacher_model.inference.response_length=${MAX_RESPONSE_LENGTH} \
    distillation.teacher_models.teacher_model.inference.max_model_len=${TEACHER_MAX_MODEL_LEN} \
    distillation.teacher_models.teacher_model.inference.dtype=bfloat16 \
    distillation.teacher_models.teacher_model.inference.temperature=1.0 \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=${TEACHER_GPU_MEMORY_UTILIZATION} \
    distillation.teacher_models.teacher_model.inference.enable_chunked_prefill=true \
    distillation.teacher_models.teacher_model.inference.enable_prefix_caching=false \
    distillation.teacher_models.teacher_model.inference.enforce_eager=false \
    distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=${TEACHER_MAX_NUM_BATCHED_TOKENS} \
    distillation.teacher_models.teacher_model.inference.max_num_seqs=${TEACHER_MAX_NUM_SEQS} \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.max_logprobs=${LOSS_TOP_K} \
    \
    reward.num_workers=6 \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=6 \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    trainer.n_gpus_per_node=6 \
    trainer.nnodes=1 \
    trainer.balance_batch=true \
    trainer.val_before_train=false \
    trainer.test_freq=-1 \
    trainer.log_val_generations=0 \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.resume_mode=disable \
    trainer.logger='["console"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    "$@" 2>&1 | tee "${LOG_FILE}"
