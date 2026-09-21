#!/usr/bin/env bash
set -Eeuo pipefail

# Merge FSDP actor checkpoints and evaluate AIME24 / AIME25 / HMMT25.
# One ClusterX job per training run; each requested step is evaluated.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
VERL_DIR="${VERL_DIR:-/dutianyi/OPSD/verl}"
ACTOR_ROOT="${ACTOR_ROOT:?Set ACTOR_ROOT to the training run directory}"
MERGED_ROOT="${MERGED_ROOT:-${ACTOR_ROOT}/merged_hf_math_eval}"
STEPS="${STEPS:-24 48 72}"
RESULTS_ROOT="${RESULTS_ROOT:?Set RESULTS_ROOT}"
RUNTIME_DIR="${RUNTIME_DIR:-${RESULTS_ROOT}/runtime}"
JOB_LOG="${JOB_LOG:-${RESULTS_ROOT}/clusterx_eval.log}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-${RESULTS_ROOT}/preflight.log}"
EXPECTED_GPUS="${EXPECTED_GPUS:-4}"
BENCHMARKS="${BENCHMARKS:-AIME24 AIME25 HMMT25}"
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen3_8b_eval}"

if [[ -z "${GPU_IDS:-}" ]]; then
  GPU_IDS="$(seq -s ' ' 0 $((EXPECTED_GPUS - 1)))"
fi

mkdir -p "${RESULTS_ROOT}" "${RUNTIME_DIR}" "$(dirname -- "${JOB_LOG}")" "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${JOB_LOG}") 2>&1

echo "8B math evaluation started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"
echo "ACTOR_ROOT=${ACTOR_ROOT}"
echo "MERGED_ROOT=${MERGED_ROOT}"
echo "STEPS=${STEPS}"
echo "BENCHMARKS=${BENCHMARKS}"
echo "EXPECTED_GPUS=${EXPECTED_GPUS} GPU_IDS=${GPU_IDS}"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
[[ "${gpu_count}" == "${EXPECTED_GPUS}" ]] || {
  echo "ERROR: expected ${EXPECTED_GPUS} GPU(s), found ${gpu_count}" >&2
  exit 1
}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "${PREFLIGHT_LOG}"

for required_path in "${PYTHON_BIN}" "${VERL_DIR}/verl/model_merger" \
    "${SCRIPT_DIR}/run_math_benchmarks_8B.sh" "${SCRIPT_DIR}/stop_vllm.sh" \
    "/dutianyi/OPSD/start_vllm.sh" "${ACTOR_ROOT}"; do
  [[ -e "${required_path}" ]] || {
    echo "ERROR: required path is missing: ${required_path}" >&2
    exit 1
  }
done

bash -n "${SCRIPT_DIR}/run_math_benchmarks_8B.sh" "${SCRIPT_DIR}/stop_vllm.sh"
export PATH="$(dirname -- "${PYTHON_BIN}"):${PATH}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<'PY'
import torch
import transformers
import vllm
print("imports: torch=%s transformers=%s vllm=%s" % (
    torch.__version__, transformers.__version__, vllm.__version__
))
print("cuda_devices:", torch.cuda.device_count())
PY

if ! "${PYTHON_BIN}" -c 'import math_verify' >/dev/null 2>&1; then
  echo "math_verify is missing; installing the pinned benchmark dependencies."
  "${PYTHON_BIN}" -m pip install --disable-pip-version-check --no-cache-dir \
    -r "${SCRIPT_DIR}/MATH500/requirements.txt"
fi
"${PYTHON_BIN}" -c 'import math_verify; print("math_verify:", math_verify.__file__)'

read -r -a step_list <<< "${STEPS}"
(( ${#step_list[@]} > 0 )) || { echo "ERROR: STEPS is empty" >&2; exit 1; }
mkdir -p "${MERGED_ROOT}"

merged_model_is_complete() {
  local directory="$1"
  [[ -f "${directory}/config.json" ]] \
    && [[ -f "${directory}/model.safetensors.index.json" ]] \
    && compgen -G "${directory}/model-*.safetensors" >/dev/null
}

for step in "${step_list[@]}"; do
  [[ "${step}" =~ ^[0-9]+$ ]] || { echo "ERROR: invalid step ${step}" >&2; exit 1; }
  actor_dir="${ACTOR_ROOT}/global_step_${step}/actor"
  target_dir="${MERGED_ROOT}/global_step_${step}_ck"
  [[ -d "${actor_dir}/huggingface" ]] || {
    echo "ERROR: missing actor checkpoint: ${actor_dir}" >&2
    exit 1
  }
  if merged_model_is_complete "${target_dir}"; then
    echo "Reusing complete merged checkpoint: ${target_dir}"
    continue
  fi
  if [[ -e "${target_dir}" ]]; then
    echo "ERROR: incomplete merged checkpoint exists: ${target_dir}" >&2
    exit 1
  fi
  merge_log="${RESULTS_ROOT}/merge_step_${step}.log"
  echo "Merging ${actor_dir} -> ${target_dir}"
  (
    cd "${VERL_DIR}"
    "${PYTHON_BIN}" -m verl.model_merger merge \
      --backend fsdp --local_dir "${actor_dir}" --target_dir "${target_dir}"
  ) 2>&1 | tee "${merge_log}"
  merged_model_is_complete "${target_dir}" || {
    echo "ERROR: merged checkpoint validation failed: ${target_dir}" >&2
    exit 1
  }
done

echo "All ${#step_list[@]} checkpoints are merged; starting math evaluation."
echo "EVAL_8B_0920_PREFLIGHT_OK"

WORKSPACE=/dutianyi/OPSD \
CHECKPOINT_ROOT="${MERGED_ROOT}" \
STEPS="${STEPS}" \
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX}" \
BENCHMARKS="${BENCHMARKS}" \
GPU_IDS="${GPU_IDS}" \
PYTHON_BIN="${PYTHON_BIN}" \
START_SCRIPT=/dutianyi/OPSD/start_vllm.sh \
STOP_SCRIPT="${SCRIPT_DIR}/stop_vllm.sh" \
RESULTS_ROOT="${RESULTS_ROOT}" \
RUNTIME_DIR="${RUNTIME_DIR}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}" \
MAX_NUM_SEQS="${MAX_NUM_SEQS:-24}" \
CONCURRENCY="${CONCURRENCY:-24}" \
MAX_TOKENS="${MAX_TOKENS:-16384}" \
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16384}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20384}" \
NATIVE_MAX_MODEL_LEN="${NATIVE_MAX_MODEL_LEN:-20384}" \
TIMEOUT="${TIMEOUT:-1800}" \
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-480}" \
THINKING="${THINKING:-default}" \
N="${N:-8}" \
VLLM_USE_FLASHINFER_SAMPLER=0 \
AUTO_PREPARE=true \
  bash "${SCRIPT_DIR}/run_math_benchmarks_8B.sh"

echo "EVAL_8B_0920_OK"
