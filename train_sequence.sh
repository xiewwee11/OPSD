#!/usr/bin/env bash
set -Eeuo pipefail

# Run two Qwen3-8B OPSD experiments sequentially on the same 8 GPUs:
#   1. non-thinking Student/Teacher
#   2. thinking Student/Teacher
#
# Model and data paths can be overridden with environment variables. Any
# positional arguments are forwarded to both verl/Hydra launch commands.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT_8B="${SCRIPT_DIR}/verl/sample_token_reverse_kl_8b.sh"

# Select the requested training environment before any Python subprocesses are
# started. This environment was relocated from /dutianyi, so its original
# conda activation script cannot be used; selecting its bin directory directly
# makes the launcher's python3 resolve to the correct interpreter.
CONDA_ENV_PATH="${CONDA_ENV_PATH:-/mnt/shared/dutianyi/anaconda3/envs/verl}"

if [[ ! -x "${CONDA_ENV_PATH}/bin/python" ]]; then
    echo "Error: Conda environment Python does not exist: ${CONDA_ENV_PATH}/bin/python" >&2
    exit 2
fi
export CONDA_PREFIX="${CONDA_ENV_PATH}"
export CONDA_DEFAULT_ENV="${CONDA_ENV_PATH}"
export PATH="${CONDA_ENV_PATH}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_ENV_PATH}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# The host image exports CUDA 13.x and hard-codes Triton tools under
# /usr/local/cuda. Torch in this environment was built for CUDA 12.8 and
# Triton 3.4 cannot compile against the host's CUDA 13.x PTX toolchain. Pin
# every CUDA compiler/tool path used by Triton to the environment's 12.8
# toolkit instead of inheriting the host values.
CUDA_INCLUDE_DIR="${CONDA_ENV_PATH}/targets/x86_64-linux/include"
CUDA_LIBRARY_DIR="${CONDA_ENV_PATH}/lib"
export CUDA_HOME="${CONDA_ENV_PATH}"
export CUDA_PATH="${CONDA_ENV_PATH}"
export CUDA_TOOLKIT_ROOT_DIR="${CONDA_ENV_PATH}"
export CUDA_VERSION="12.8"
export TRITON_PTXAS_PATH="${CONDA_ENV_PATH}/bin/ptxas"
export TRITON_CUOBJDUMP_PATH="${CONDA_ENV_PATH}/bin/cuobjdump"
export TRITON_NVDISASM_PATH="${CONDA_ENV_PATH}/bin/nvdisasm"
export TRITON_CUDACRT_PATH="${CUDA_INCLUDE_DIR}"
export TRITON_CUDART_PATH="${CUDA_LIBRARY_DIR}"
export TRITON_CUPTI_INCLUDE_PATH="${CUDA_INCLUDE_DIR}"
export TRITON_CUPTI_LIB_PATH="${CUDA_LIBRARY_DIR}"

for cuda_tool in ptxas cuobjdump nvdisasm; do
    if [[ ! -x "${CONDA_ENV_PATH}/bin/${cuda_tool}" ]]; then
        echo "Error: CUDA 12.8 tool does not exist: ${CONDA_ENV_PATH}/bin/${cuda_tool}" >&2
        exit 2
    fi
done

TRITON_DETECTED_CUDA="$(python3 - <<'PY'
from triton.backends.nvidia.compiler import get_ptxas

print(get_ptxas().version)
PY
)"
if [[ "${TRITON_DETECTED_CUDA}" != "12.8" ]]; then
    echo "Error: Triton must use CUDA 12.8 ptxas; detected ${TRITON_DETECTED_CUDA}." >&2
    exit 2
fi
echo "CUDA preflight: Triton ptxas ${TRITON_DETECTED_CUDA} (${TRITON_PTXAS_PATH})"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
    if (( ${#GPU_IDS[@]} != 8 )); then
        echo "Error: scheduler assigned ${#GPU_IDS[@]} GPUs; this launch requires 8." >&2
        exit 2
    fi
fi
TRAIN_FILE="${TRAIN_FILE:-${SCRIPT_DIR}/limo_sparse.parquet}"
# Standardized AIME25 uses the MATH reward route, which correctly evaluates
# the `\boxed{}` answer format requested by the prompts.
AIME25_EVAL_FILE="${AIME25_EVAL_FILE:-/mnt/shared/guoshaoxiong/datasets/aime25_eval_math_standard.parquet}"
VAL_FILE="${VAL_FILE:-${AIME25_EVAL_FILE}}"
# Preserve other explicit validation datasets, but never silently use the
# legacy AIME file with its incompatible reward route.
if [[ "${VAL_FILE}" == "/mnt/shared/guoshaoxiong/datasets/aime25_eval.parquet" ]]; then
    echo "Redirecting legacy AIME eval file to standardized MATH-format AIME25." >&2
    VAL_FILE="${AIME25_EVAL_FILE}"
fi

REQUESTED_MODEL_8B="/mnt/shared/safety_verifier/models/Qwen3-8B-Instruct"
AVAILABLE_MODEL_8B="/mnt/shared/safety_verifier/models/Qwen3-8B"

if [[ -z "${MODEL_8B:-}" ]]; then
    if [[ -e "${REQUESTED_MODEL_8B}" ]]; then
        MODEL_8B="${REQUESTED_MODEL_8B}"
    elif [[ -e "${AVAILABLE_MODEL_8B}" ]]; then
        MODEL_8B="${AVAILABLE_MODEL_8B}"
        echo "Warning: ${REQUESTED_MODEL_8B} was not found; using ${AVAILABLE_MODEL_8B}." >&2
    else
        MODEL_8B="${REQUESTED_MODEL_8B}"
    fi
fi
STUDENT_8B_MODEL="${STUDENT_8B_MODEL:-${MODEL_8B}}"
TEACHER_8B_MODEL="${TEACHER_8B_MODEL:-${MODEL_8B}}"

OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/shared/guoshaoxiong/models/OPSD/sequential}"
LOG_DIR="${LOG_DIR:-/mnt/shared/guoshaoxiong/models/OPSD/logs/sequential}"
PROJECT_NAME="${PROJECT_NAME:-opsd_sequential}"
RESUME_MODE="${RESUME_MODE:-auto}"
# 24 global steps per epoch with the current 725-sample, batch-30 setup.
# Save every two epochs: steps 48, 96, 144, and 192 in the 8-epoch run.
SAVE_FREQ="${SAVE_FREQ:-48}"
TEACHER_UPDATE_MODE="${TEACHER_UPDATE_MODE:-epoch}"
TEACHER_UPDATE_INTERVAL_EPOCHS="${TEACHER_UPDATE_INTERVAL_EPOCHS:-2}"
EVAL_FREQ="${EVAL_FREQ:-10}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-30}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"

EPOCHS_8B_NOTHINKING="${EPOCHS_8B_NOTHINKING:-${TOTAL_EPOCHS:-8}}"
EPOCHS_8B_THINKING="${EPOCHS_8B_THINKING:-${TOTAL_EPOCHS:-8}}"

START_FROM="${START_FROM:-8b_nothinking}"
case "${START_FROM}" in
    8b_nothinking) START_INDEX=1 ;;
    8b_thinking) START_INDEX=2 ;;
    *)
        echo "Error: START_FROM must be one of: 8b_nothinking, 8b_thinking." >&2
        exit 2
        ;;
esac

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
    if (( ${#GPU_IDS[@]} != 8 )); then
        echo "Error: scheduler assigned ${#GPU_IDS[@]} GPUs; this launch requires 8." >&2
        exit 2
    fi
fi

if [[ ! -f "${TRAIN_SCRIPT_8B}" ]]; then
    echo "Error: 8B training script does not exist: ${TRAIN_SCRIPT_8B}" >&2
    exit 2
fi

if [[ ! -f "${TRAIN_FILE}" ]]; then
    echo "Error: TRAIN_FILE does not exist: ${TRAIN_FILE}" >&2
    exit 2
fi
if [[ ! -f "${VAL_FILE}" ]]; then
    echo "Error: VAL_FILE does not exist: ${VAL_FILE}" >&2
    exit 2
fi

check_local_model() {
    local name="$1"
    local path="$2"
    if [[ "${path}" == /* && ! -e "${path}" ]]; then
        echo "Error: ${name} does not exist: ${path}" >&2
        exit 2
    fi
}

check_local_model STUDENT_8B_MODEL "${STUDENT_8B_MODEL}"
check_local_model TEACHER_8B_MODEL "${TEACHER_8B_MODEL}"

mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}"

CURRENT_STAGE="startup"
on_error() {
    local exit_code=$?
    trap - ERR
    echo "Sequence stopped while running ${CURRENT_STAGE}. Later stages were not started." >&2
    exit "${exit_code}"
}
trap on_error ERR

run_8b_nothinking() {
    CURRENT_STAGE="8b_nothinking"
    echo "[$(date '+%F %T')] Starting ${CURRENT_STAGE}"
    env \
        STUDENT_MODEL="${STUDENT_8B_MODEL}" \
        TEACHER_MODEL="${TEACHER_8B_MODEL}" \
        STUDENT_ENABLE_THINKING=false \
        TEACHER_ENABLE_THINKING=false \
        TRAIN_FILE="${TRAIN_FILE}" \
        VAL_FILE="${VAL_FILE}" \
        OUTPUT_DIR="${OUTPUT_ROOT}/8b_nothinking" \
        LOG_DIR="${LOG_DIR}" \
        PROJECT_NAME="${PROJECT_NAME}" \
        EXPERIMENT_NAME="qwen3_8b_nothinking" \
        TOTAL_EPOCHS="${EPOCHS_8B_NOTHINKING}" \
        SAVE_FREQ="${SAVE_FREQ}" \
        TEACHER_UPDATE_MODE="${TEACHER_UPDATE_MODE}" \
        TEACHER_UPDATE_INTERVAL_EPOCHS="${TEACHER_UPDATE_INTERVAL_EPOCHS}" \
        EVAL_FREQ="${EVAL_FREQ}" \
        EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE}" \
        VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES}" \
        bash "${TRAIN_SCRIPT_8B}" \
        trainer.resume_mode="${RESUME_MODE}" \
        "$@"
    echo "[$(date '+%F %T')] Finished ${CURRENT_STAGE}"
}

run_8b_thinking() {
    CURRENT_STAGE="8b_thinking"
    echo "[$(date '+%F %T')] Starting ${CURRENT_STAGE}"
    env \
        STUDENT_MODEL="${STUDENT_8B_MODEL}" \
        TEACHER_MODEL="${TEACHER_8B_MODEL}" \
        STUDENT_ENABLE_THINKING=true \
        TEACHER_ENABLE_THINKING=true \
        TRAIN_FILE="${TRAIN_FILE}" \
        VAL_FILE="${VAL_FILE}" \
        OUTPUT_DIR="${OUTPUT_ROOT}/8b_thinking" \
        LOG_DIR="${LOG_DIR}" \
        PROJECT_NAME="${PROJECT_NAME}" \
        EXPERIMENT_NAME="qwen3_8b_thinking" \
        TOTAL_EPOCHS="${EPOCHS_8B_THINKING}" \
        SAVE_FREQ="${SAVE_FREQ}" \
        TEACHER_UPDATE_MODE="${TEACHER_UPDATE_MODE}" \
        TEACHER_UPDATE_INTERVAL_EPOCHS="${TEACHER_UPDATE_INTERVAL_EPOCHS}" \
        EVAL_FREQ="${EVAL_FREQ}" \
        EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE}" \
        VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES}" \
        bash "${TRAIN_SCRIPT_8B}" \
        trainer.resume_mode="${RESUME_MODE}" \
        "$@"
    echo "[$(date '+%F %T')] Finished ${CURRENT_STAGE}"
}

if (( START_INDEX <= 1 )); then
    run_8b_nothinking "$@"
fi
if (( START_INDEX <= 2 )); then
    run_8b_thinking "$@"
fi

CURRENT_STAGE="complete"
trap - ERR
echo "[$(date '+%F %T')] All requested training stages finished successfully."
