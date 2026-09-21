#!/usr/bin/env bash
set -Eeuo pipefail

# ClusterX guard for DASH Qwen3-8B thinking. The launcher starts only after
# the mounted paths, GPU count, interpreter, and required imports check out.

EXPECTED_GPUS="${EXPECTED_GPUS:-8}"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
DASH_EXTRA="${DASH_EXTRA:-/data/dutianyi/OPSD_envs/dash_extra}"
TARGET_SCRIPT="${TARGET_SCRIPT:-/dutianyi/OPSD/DASH-OPSD/scripts/run_dash_8B_8gpu_thinking.sh}"
MODEL="${MODEL:-/dutianyi/data/safety_verifier/models/Qwen3-8B}"
TRAIN_DATASET="${TRAIN_DATASET:-/dutianyi/OPSD/limo_solution.parquet}"
EVAL_DATASET="${EVAL_DATASET:-/dutianyi/OPSD/limo_val.parquet}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/dutianyi/OPSD_runs/qwen3_8b_dash_think}"
CACHE_ROOT="${CACHE_ROOT:-${OUTPUT_ROOT}/.cache}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-/data/dutianyi/OPSD_train_logs/preflight-run_dash_8B_8gpu_thinking.sh-$(date '+%Y%m%d-%H%M%S').log}"

export PATH="$(dirname -- "${PYTHON_BIN}"):${PATH}"
export PYTHONPATH="${DASH_EXTRA}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHON_BIN
export MODEL TRAIN_DATASET EVAL_DATASET OUTPUT_ROOT CACHE_ROOT
# Container image has no libcudart for flashinfer JIT. Use native sampler.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

mkdir -p "$(dirname -- "${PREFLIGHT_LOG}")" "${OUTPUT_ROOT}" "${CACHE_ROOT}"/{triton,torchinductor,hf,wandb,tmp}
exec > >(tee "${PREFLIGHT_LOG}") 2>&1

echo "DASH training preflight started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
if [[ "${gpu_count}" != "${EXPECTED_GPUS}" ]]; then
    echo "ERROR: expected ${EXPECTED_GPUS} GPUs, found ${gpu_count}" >&2
    exit 1
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

for required_path in "${PYTHON_BIN}" "${TARGET_SCRIPT}" "${MODEL}/config.json" "${TRAIN_DATASET}" "${EVAL_DATASET}" "${DASH_EXTRA}"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "ERROR: required path is missing: ${required_path}" >&2
        exit 1
    fi
done

bash -n "${TARGET_SCRIPT}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<PY
import sys
sys.path.insert(0, "${DASH_EXTRA}")
import torch
import transformers
import accelerate
import trl
import peft
import deepspeed
import vllm
import flash_attn

print("imports: torch=%s transformers=%s trl=%s deepspeed=%s vllm=%s flash_attn=%s" % (
    torch.__version__, transformers.__version__, trl.__version__,
    deepspeed.__version__, vllm.__version__, flash_attn.__version__,
))
print("cuda_available:", torch.cuda.is_available())
print("cuda_devices:", torch.cuda.device_count())
import peft.import_utils as peft_import_utils
try:
    print("peft_torchao_available:", peft_import_utils.is_torchao_available())
except ImportError as exc:
    print("peft_torchao_incompatible:", exc)
    def _torchao_unavailable(*_args, **_kwargs):
        return False
    checker = peft_import_utils.is_torchao_available
    if hasattr(checker, "cache_clear"):
        checker.cache_clear()
    peft_import_utils.is_torchao_available = _torchao_unavailable
    print("peft_torchao_available_after_patch:", peft_import_utils.is_torchao_available())
PY

echo "Preflight paths and imports: OK"
echo "DASH_TRAIN_PREFLIGHT_OK"

exec bash "${TARGET_SCRIPT}"
