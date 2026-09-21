#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

MODEL_PATH="${MODEL_PATH:-/Qwen3-4B}"
TRAIN_FILE="${TRAIN_FILE:-${SCRIPT_DIR}/../sft.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/output/qwen3_4b_pi_sft_0905r3}"

NGPUS_PER_NODE="${NGPUS_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
MAX_LENGTH="${MAX_LENGTH:-16384}"
MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-32768}"
LR="${LR:-3e-6}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-4}"
SAVE_FREQ="${SAVE_FREQ:-after_each_epoch}"
PROJECT_NAME="${PROJECT_NAME:-sft}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_4b_pi_sft}"
RESUME_MODE="${RESUME_MODE:-disable}"

cd "${SCRIPT_DIR}"

torchrun --standalone --nnodes=1 --nproc_per_node="${NGPUS_PER_NODE}" \
    -m verl.trainer.sft_trainer \
    data.train_files="${TRAIN_FILE}" \
    data.val_files=null \
    data.messages_key=messages \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.micro_batch_size_per_gpu="${MICRO_BATCH_SIZE_PER_GPU}" \
    data.use_dynamic_bsz=true \
    data.max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
    data.max_length="${MAX_LENGTH}" \
    data.truncation=error \
    data.pad_mode=no_padding \
    data.enable_thinking_default=false \
    data.ignore_input_ids_mismatch=true \
    model.path="${MODEL_PATH}" \
    model.enable_thinking=false \
    model.enable_gradient_checkpointing=true \
    model.use_remove_padding=true \
    engine=fsdp \
    engine.strategy=fsdp2 \
    engine.fsdp_size=-1 \
    engine.model_dtype=bf16 \
    engine.param_offload=false \
    engine.optimizer_offload=false \
    optim.lr="${LR}" \
    optim.lr_warmup_steps_ratio=0.03 \
    optim.weight_decay=0.1 \
    'optim.betas=[0.9,0.95]' \
    optim.lr_scheduler_type=cosine \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq=-1 \
    trainer.resume_mode="${RESUME_MODE}" \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    "trainer.logger=['console']" \
    'checkpoint.save_contents=[model,optimizer,extra,hf_model]' \
    "$@"
