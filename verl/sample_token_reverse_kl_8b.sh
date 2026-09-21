#!/usr/bin/env bash
set -euo pipefail

# Parameter guide: README_sample_token_reverse_kl.md
# Feature guide: README_sample_token_reverse_kl_features.md

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# ============================================================
# Paths
# ============================================================

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONUNBUFFERED=1

IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#GPU_IDS[@]} != 8 )); then
    echo "Error: this launch config requires exactly 8 visible GPUs; got CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
    exit 2
fi

STUDENT_MODEL="${STUDENT_MODEL:-/dutianyi/data/safety_verifier/models/Qwen3-8B}"
TEACHER_MODEL="${TEACHER_MODEL:-/dutianyi/data/safety_verifier/models/Qwen3-8B}"

STUDENT_ENABLE_THINKING="${STUDENT_ENABLE_THINKING:-true}"
TEACHER_ENABLE_THINKING="${TEACHER_ENABLE_THINKING:-true}"

THINKING_TAG="s-${STUDENT_ENABLE_THINKING}_t-${TEACHER_ENABLE_THINKING}"

# fixed: Teacher stays at TEACHER_MODEL for the whole run.
# epoch: Teacher starts at TEACHER_MODEL, stays frozen within each epoch, and
#        receives the latest Student weights once a complete epoch finishes.
TEACHER_UPDATE_MODE="${TEACHER_UPDATE_MODE:-fixed}"
TEACHER_UPDATE_INTERVAL_EPOCHS="${TEACHER_UPDATE_INTERVAL_EPOCHS:-1}"
if [[ -z "${TEACHER_UPDATE_LR_MULTIPLIER+x}" ]]; then
    # An epoch-refreshed Teacher tracks a progressively more capable Student.
    # Decay the actor LR after every successful refresh; a fixed Teacher must
    # retain 1.0 because the current config rejects decay in fixed mode.
    if [[ "${TEACHER_UPDATE_MODE}" == "epoch" ]]; then
        TEACHER_UPDATE_LR_MULTIPLIER=0.5
    else
        TEACHER_UPDATE_LR_MULTIPLIER=1.0
    fi
fi


TRAIN_FILE="${TRAIN_FILE:-/dutianyi/OPSD/limo_sparse.parquet}"
VAL_FILE="${VAL_FILE:-/dutianyi/OPSD/limo_val.parquet}"

export STUDENT_MODEL_USE_SHM="${STUDENT_MODEL_USE_SHM:-true}"

OUTPUT_DIR="${OUTPUT_DIR:-./output/qwen3_8b_k1_pg_continuation_${TEACHER_UPDATE_MODE}_${THINKING_TAG}_teacher}"
LOG_DIR="${LOG_DIR:-./logs}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# ============================================================
# Training
# ============================================================

# Five prompts per Student H100. With 725 rows and drop_last=true, this gives
# 24 optimizer steps per epoch and remains divisible by all 6 actor ranks.
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-30}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-30}"

BRIDGE_SIZE="${BRIDGE_SIZE:-6}"
CURRICULUM_EMA_ALPHA="${CURRICULUM_EMA_ALPHA:-0.2}"
# Set to bridge to restore the previous sorted 6-18-6 allocation.
CURRICULUM_SAMPLING_STRATEGY="${CURRICULUM_SAMPLING_STRATEGY:-bridge}"
CURRICULUM_SAMPLING_TEMPERATURE="${CURRICULUM_SAMPLING_TEMPERATURE:-0.8}"

DYNAMIC_DAG_PROMPT="${DYNAMIC_DAG_PROMPT:-true}"
DAG_PROMPT_SELECTOR_MAX_TOKENS="${DAG_PROMPT_SELECTOR_MAX_TOKENS:-256}"
DAG_PROMPT_SELECTOR_LOOKAHEAD_HOPS="${DAG_PROMPT_SELECTOR_LOOKAHEAD_HOPS:-1}"
DAG_PROMPT_SELECTOR_MAX_RETRIES="${DAG_PROMPT_SELECTOR_MAX_RETRIES:-2}"

# Allows better dynamic packing on 80G H100.
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-30000}"

ACTOR_LR="${ACTOR_LR:-3e-6}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"

# One checkpoint per 725-row epoch at batch size 30 with drop_last=true.
SAVE_FREQ="${SAVE_FREQ:-24}"

# ============================================================
# Rollout
# ============================================================

MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-12288}"
# Student response sampling/scoring and Teacher scoring temperatures. Teacher
# continuation generation remains explicitly greedy in continuation.py.
STUDENT_TEMPERATURE="${STUDENT_TEMPERATURE:-1.0}"
TEACHER_TEMPERATURE="${TEACHER_TEMPERATURE:-1.0}"
STUDENT_MAX_MODEL_LEN="${STUDENT_MAX_MODEL_LEN:-16480}"

ROLLOUT_N="${ROLLOUT_N:-1}"
ROLLOUT_TP="${ROLLOUT_TP:-1}"
ROLLOUT_DP="${ROLLOUT_DP:-1}"
ROLLOUT_PP="${ROLLOUT_PP:-1}"

# 30 prompts / 6 rollout replicas = 5 initial rollouts per replica. Extra
# scheduler slots absorb Student prompt-scoring requests for Teacher branches.
STUDENT_MAX_NUM_SEQS="${STUDENT_MAX_NUM_SEQS:-8}"
STUDENT_MAX_NUM_BATCHED_TOKENS="${STUDENT_MAX_NUM_BATCHED_TOKENS:-24000}"
STUDENT_GPU_MEMORY_UTILIZATION="${STUDENT_GPU_MEMORY_UTILIZATION:-0.35}"

TEACHER_TP="${TEACHER_TP:-1}"
TEACHER_DP="${TEACHER_DP:-1}"
TEACHER_PP="${TEACHER_PP:-1}"
TEACHER_MAX_MODEL_LEN="${TEACHER_MAX_MODEL_LEN:-16480}"
TEACHER_MAX_NUM_SEQS="${TEACHER_MAX_NUM_SEQS:-16}"
TEACHER_MAX_NUM_BATCHED_TOKENS="${TEACHER_MAX_NUM_BATCHED_TOKENS:-28880}"
TEACHER_GPU_MEMORY_UTILIZATION="${TEACHER_GPU_MEMORY_UTILIZATION:-0.65}"

AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-8}"

# The semaphore is per agent-loop worker. Twelve in flight per worker gives at
# most 96 continuation requests across 8 workers. The two Teacher replicas have
# 48 scheduler slots each, and all triggers are retained rather than dropped.
CONTINUATION_TRIGGER_THRESHOLD="${CONTINUATION_TRIGGER_THRESHOLD:-2}"
CONTINUATION_MAX_TOKENS="${CONTINUATION_MAX_TOKENS:-8}"
# Keep the legacy variable as a shared fallback so existing launch commands
# retain their behavior.  The two beta values independently place the peak of
# w=(NLL/beta)*exp(1-NLL/beta) for teacher-preferred (positive gap) and
# student-preferred (negative gap) continuation branches.
CONTINUATION_POSITIVE_BETA="${CONTINUATION_POSITIVE_BETA:-1.0}"
CONTINUATION_NEGATIVE_BETA="${CONTINUATION_NEGATIVE_BETA:-2.5}"
CONTINUATION_MAX_IN_FLIGHT="${CONTINUATION_MAX_IN_FLIGHT:-12}"
CONTINUATION_PROMPT_SCORE_MAX_RETRIES="${CONTINUATION_PROMPT_SCORE_MAX_RETRIES:-1}"

# ============================================================
# Experiment
# ============================================================

PROJECT_NAME="${PROJECT_NAME:-k1_pg_continuation_8h100}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_8b_${TEACHER_UPDATE_MODE}_${THINKING_TAG}_k1_pg_continuation_sparse_n${ROLLOUT_N}}"

TIMESTAMP="$(date '+%Y%m%d-%H%M%S')"
LOG_FILE="${LOG_DIR}/${EXPERIMENT_NAME}-${TIMESTAMP}.log"

# ============================================================
# Launch
# ============================================================

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=false \
    algorithm.rollout_correction.bypass_mode=true \
    algorithm.rollout_correction.loss_type=ppo_clip \
    \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.prompt_key=prompt \
    +data.bridge_curriculum.enabled=true \
    +data.bridge_curriculum.batch_size=${TRAIN_BATCH_SIZE} \
    +data.bridge_curriculum.bridge_size=${BRIDGE_SIZE} \
    +data.bridge_curriculum.ema_alpha=${CURRICULUM_EMA_ALPHA} \
    +data.bridge_curriculum.seed=42 \
    +data.bridge_curriculum.strategy=${CURRICULUM_SAMPLING_STRATEGY} \
    +data.bridge_curriculum.temperature=${CURRICULUM_SAMPLING_TEMPERATURE} \
    +data.teacher_prompt_selector.enabled=${DYNAMIC_DAG_PROMPT} \
    +data.teacher_prompt_selector.class_path=verl.experimental.teacher_loop.dag_prompt_selector.StudentVllmDagPrefixSelector \
    +data.teacher_prompt_selector.max_tokens=${DAG_PROMPT_SELECTOR_MAX_TOKENS} \
    +data.teacher_prompt_selector.lookahead_hops=${DAG_PROMPT_SELECTOR_LOOKAHEAD_HOPS} \
    +data.teacher_prompt_selector.max_retries=${DAG_PROMPT_SELECTOR_MAX_RETRIES} \
    +data.teacher_prompt_selector.enable_thinking=false \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.val_batch_size=1 \
    data.val_max_samples=1 \
    data.validation_shuffle=false \
    data.max_prompt_length=2048 \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=true \
    data.truncation=error \
    data.shuffle=false \
    data.seed=42 \
    data.dataloader_num_workers=6 \
    data.train_max_samples=-1 \
    \
    actor_rollout_ref.model.path="${STUDENT_MODEL}" \
    actor_rollout_ref.model.use_shm=${STUDENT_MODEL_USE_SHM} \
    actor_rollout_ref.model.enable_thinking=${STUDENT_ENABLE_THINKING} \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.enable_activation_offload=false \
    actor_rollout_ref.model.use_fused_kernels=true \
    actor_rollout_ref.model.fused_kernel_options.impl_backend=torch \
    \
    actor_rollout_ref.actor.strategy=fsdp \
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
    actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
    actor_rollout_ref.actor.optim.min_lr_ratio=0.3 \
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
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.data_parallel_size=${ROLLOUT_DP} \
    actor_rollout_ref.rollout.pipeline_model_parallel_size=${ROLLOUT_PP} \
    actor_rollout_ref.rollout.prompt_length=2048 \
    actor_rollout_ref.rollout.response_length=${MAX_RESPONSE_LENGTH} \
    actor_rollout_ref.rollout.max_model_len=${STUDENT_MAX_MODEL_LEN} \
    actor_rollout_ref.rollout.temperature=${STUDENT_TEMPERATURE} \
    actor_rollout_ref.rollout.prompt_logprob_temperature=${STUDENT_TEMPERATURE} \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.gpu_memory_utilization=${STUDENT_GPU_MEMORY_UTILIZATION} \
    actor_rollout_ref.rollout.multi_stage_wake_up=true \
    actor_rollout_ref.rollout.free_cache_engine=true \
    actor_rollout_ref.rollout.enable_chunked_prefill=true \
    actor_rollout_ref.rollout.enable_prefix_caching=true \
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
    distillation.teacher_update_mode=${TEACHER_UPDATE_MODE} \
    distillation.teacher_update_interval_epochs=${TEACHER_UPDATE_INTERVAL_EPOCHS} \
    distillation.teacher_update_lr_multiplier=${TEACHER_UPDATE_LR_MULTIPLIER} \
    distillation.continuation.enabled=true \
    distillation.continuation.trigger_threshold=${CONTINUATION_TRIGGER_THRESHOLD} \
    distillation.continuation.max_tokens=${CONTINUATION_MAX_TOKENS} \
    distillation.continuation.positive_beta=${CONTINUATION_POSITIVE_BETA} \
    distillation.continuation.negative_beta=${CONTINUATION_NEGATIVE_BETA} \
    distillation.continuation.max_in_flight=${CONTINUATION_MAX_IN_FLIGHT} \
    distillation.continuation.prompt_score_max_retries=${CONTINUATION_PROMPT_SCORE_MAX_RETRIES} \
    distillation.n_gpus_per_node=2 \
    distillation.nnodes=1 \
    distillation.distillation_loss.loss_mode=k1 \
    distillation.distillation_loss.use_policy_gradient=true \
    distillation.distillation_loss.policy_loss_mode=vanilla \
    distillation.distillation_loss.use_task_rewards=false \
    distillation.distillation_loss.clip_ratio=0.2 \
    distillation.distillation_loss.clip_ratio_low=0.2 \
    distillation.distillation_loss.clip_ratio_high=0.2 \
    distillation.distillation_loss.loss_max_clamp=10.0 \
    distillation.distillation_loss.log_prob_min_clamp=null \
    distillation.teacher_models.teacher_model.model_path="${TEACHER_MODEL}" \
    distillation.teacher_models.teacher_model.apply_chat_template_kwargs="{enable_thinking: ${TEACHER_ENABLE_THINKING}}" \
    distillation.teacher_models.teacher_model.inference.name=vllm \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP} \
    distillation.teacher_models.teacher_model.inference.data_parallel_size=${TEACHER_DP} \
    +distillation.teacher_models.teacher_model.inference.pipeline_model_parallel_size=${TEACHER_PP} \
    distillation.teacher_models.teacher_model.inference.temperature=${TEACHER_TEMPERATURE} \
    distillation.teacher_models.teacher_model.inference.prompt_logprob_temperature=${TEACHER_TEMPERATURE} \
    distillation.teacher_models.teacher_model.inference.max_model_len=${TEACHER_MAX_MODEL_LEN} \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=${TEACHER_GPU_MEMORY_UTILIZATION} \
    distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=${TEACHER_MAX_NUM_BATCHED_TOKENS} \
    distillation.teacher_models.teacher_model.inference.max_num_seqs=${TEACHER_MAX_NUM_SEQS} \
    distillation.teacher_models.teacher_model.inference.enable_chunked_prefill=true \
    distillation.teacher_models.teacher_model.inference.enable_prefix_caching=true \
    distillation.teacher_models.teacher_model.inference.enforce_eager=false \
    distillation.teacher_models.teacher_model.inference.checkpoint_engine.backend=nccl \
    distillation.teacher_models.teacher_model.inference.checkpoint_engine.update_weights_bucket_megabytes=512 \
    +distillation.teacher_models.teacher_model.inference.checkpoint_engine.engine_kwargs.nccl.rebuild_group=false \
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
