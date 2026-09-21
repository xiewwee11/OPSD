#!/usr/bin/env bash
set -Eeuo pipefail

# Merge the completed OPSD 8B thinking FSDP checkpoints and run all math
# benchmarks. This is intended to run inside ClusterX with /data and
# /dutianyi mounted.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
VERL_DIR="${VERL_DIR:-/dutianyi/OPSD/verl}"
ACTOR_ROOT="${ACTOR_ROOT:-/data/dutianyi/OPSD_runs/qwen3_8b_think_0904r3}"
MERGED_ROOT="${MERGED_ROOT:-/data/dutianyi/OPSD_runs/qwen3_8b_think_0904r3/merged_hf_math_eval}"
STEPS="${STEPS:-24 48 72 96}"
RESULTS_ROOT="${RESULTS_ROOT:-/data/dutianyi/OPSD_eval/math_8b_think_0904r3}"
RUNTIME_DIR="${RUNTIME_DIR:-/data/dutianyi/OPSD_eval/runtime/math_8b_think_0904r3}"
JOB_LOG="${JOB_LOG:-/data/dutianyi/OPSD_eval/logs/math_8b_think_0904r3/clusterx_eval.log}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-/data/dutianyi/OPSD_eval/logs/math_8b_think_0904r3/preflight.log}"

mkdir -p "$(dirname -- "${JOB_LOG}")" "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${JOB_LOG}") 2>&1

echo "OPSD 8B thinking math evaluation started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
[[ "${gpu_count}" == "8" ]] || {
  echo "ERROR: expected 8 GPUs, found ${gpu_count}" >&2
  exit 1
}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "${PREFLIGHT_LOG}"

for required_path in "${PYTHON_BIN}" "${VERL_DIR}/verl/model_merger" \
    "${SCRIPT_DIR}/run_math_benchmarks_8B.sh" "${SCRIPT_DIR}/stop_vllm.sh" \
    "${ACTOR_ROOT}"; do
  [[ -e "${required_path}" ]] || {
    echo "ERROR: required path is missing: ${required_path}" >&2
    exit 1
  }
done

bash -n "${SCRIPT_DIR}/run_math_benchmarks_8B.sh" "${SCRIPT_DIR}/stop_vllm.sh"
"${PYTHON_BIN}" - <<'PY'
import torch
import transformers
import vllm
print("imports: torch=%s transformers=%s vllm=%s" % (
    torch.__version__, transformers.__version__, vllm.__version__
))
print("cuda_devices:", torch.cuda.device_count())
PY

# The evaluation image may not contain math-verify by default. Keep the
# benchmark strict and install its pinned dependencies when necessary.
if ! "${PYTHON_BIN}" -c 'import math_verify' >/dev/null 2>&1; then
  echo "math_verify is missing; installing the pinned benchmark dependencies."
  "${PYTHON_BIN}" -m pip install --disable-pip-version-check --no-cache-dir \
    -r "${SCRIPT_DIR}/MATH500/requirements.txt"
fi
"${PYTHON_BIN}" -c 'import math_verify; print("math_verify:", math_verify.__file__)'

read -r -a step_list <<< "${STEPS}"
(( ${#step_list[@]} > 0 )) || { echo "ERROR: STEPS is empty" >&2; exit 1; }
mkdir -p "${MERGED_ROOT}" "${RESULTS_ROOT}" "${RUNTIME_DIR}"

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
export PATH="$(dirname -- "${PYTHON_BIN}"):${PATH}"
WORKSPACE=/dutianyi/OPSD \
CHECKPOINT_ROOT="${MERGED_ROOT}" \
STEPS="${STEPS}" \
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen3_8b_think_0904r3}" \
GPU_IDS="0 1 2 3 4 5 6 7" \
PYTHON_BIN="${PYTHON_BIN}" \
START_SCRIPT=/dutianyi/OPSD/start_vllm.sh \
STOP_SCRIPT="${SCRIPT_DIR}/stop_vllm.sh" \
RESULTS_ROOT="${RESULTS_ROOT}" \
RUNTIME_DIR="${RUNTIME_DIR}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}" \
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}" \
CONCURRENCY="${CONCURRENCY:-32}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20384}" \
NATIVE_MAX_MODEL_LEN="${NATIVE_MAX_MODEL_LEN:-20384}" \
VLLM_USE_FLASHINFER_SAMPLER=0 \
AUTO_PREPARE=true \
  bash "${SCRIPT_DIR}/run_math_benchmarks_8B.sh"

echo "OPSD_MATH_8B_THINK_EVALUATION_OK"
