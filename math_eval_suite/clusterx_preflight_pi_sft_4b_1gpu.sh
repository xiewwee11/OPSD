#!/usr/bin/env bash
set -Eeuo pipefail

# Short 1-GPU preflight for PI-SFT 4B epoch checkpoints. Writes evidence to
# shared storage so a brief SSP task remains observable after it exits.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
CKPT_ROOT="${CKPT_ROOT:-/dutianyi/OPSD/verl/output/qwen3_4b_pi_sft_0905r3}"
STEPS="${STEPS:-22 44 66}"
RESULTS_ROOT="${RESULTS_ROOT:-/data/dutianyi/OPSD_eval/math_4b_pi_sft_0905r3}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-/data/dutianyi/OPSD_eval/logs/math_4b_pi_sft_0905r3/preflight_1gpu.log}"
EXPECTED_GPUS="${EXPECTED_GPUS:-1}"

mkdir -p "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${PREFLIGHT_LOG}") 2>&1

echo "OPSD PI-SFT 4B 1-GPU preflight started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
[[ "${gpu_count}" == "${EXPECTED_GPUS}" ]] || {
  echo "ERROR: expected ${EXPECTED_GPUS} GPU(s), found ${gpu_count}" >&2
  exit 1
}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

read -r -a step_list <<< "${STEPS}"
model_paths_file="${RESULTS_ROOT}/runtime/preflight_1gpu_model_paths.txt"
mkdir -p "$(dirname -- "${model_paths_file}")"
: > "${model_paths_file}"

for step in "${step_list[@]}"; do
  model_path="${CKPT_ROOT}/global_step_${step}/huggingface"
  for required_path in \
      "${PYTHON_BIN}" \
      "${model_path}/config.json" \
      "${model_path}/model.safetensors.index.json" \
      "${SCRIPT_DIR}/run_math_benchmarks_4B.sh" \
      "/dutianyi/OPSD/start_vllm.sh" \
      "${SCRIPT_DIR}/stop_vllm.sh"; do
    [[ -e "${required_path}" ]] || {
      echo "ERROR: required path is missing: ${required_path}" >&2
      exit 1
    }
  done
  printf '%s\n' "${model_path}" >> "${model_paths_file}"
done

bash -n "${SCRIPT_DIR}/run_math_benchmarks_4B.sh" "${SCRIPT_DIR}/stop_vllm.sh"
export PATH="$(dirname -- "${PYTHON_BIN}"):${PATH}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<'PY'
import math_verify
import torch
import transformers
import vllm
print("imports: torch=%s transformers=%s vllm=%s" % (
    torch.__version__, transformers.__version__, vllm.__version__
))
print("cuda_devices:", torch.cuda.device_count())
print("math_verify:", math_verify.__file__)
PY

MODEL_PATHS_FILE="${model_paths_file}" \
BENCHMARKS="${BENCHMARKS:-MATH500 HMMT25 AIME24 AIME25}" \
GPU_IDS="0" \
PYTHON_BIN="${PYTHON_BIN}" \
START_SCRIPT=/dutianyi/OPSD/start_vllm.sh \
STOP_SCRIPT="${SCRIPT_DIR}/stop_vllm.sh" \
RESULTS_ROOT="${RESULTS_ROOT}" \
RUNTIME_DIR="${RESULTS_ROOT}/runtime/preflight_1gpu" \
DRY_RUN=true \
  bash "${SCRIPT_DIR}/run_math_benchmarks_4B.sh"

echo "STEPS=${STEPS}"
echo "OPSD_PI_SFT_4B_1GPU_PREFLIGHT_OK"
