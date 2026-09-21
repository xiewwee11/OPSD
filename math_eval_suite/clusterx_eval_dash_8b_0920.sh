#!/usr/bin/env bash
set -Eeuo pipefail

# Merge DASH LoRA checkpoints into HF weights, then evaluate AIME24 / AIME25 /
# HMMT25 with the same 8B thinking protocol as the verl jobs.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/dutianyi/anaconda3/envs/verl/bin/python}"
DASH_EXTRA="${DASH_EXTRA:-/data/dutianyi/OPSD_envs/dash_extra}"
BASE_MODEL="${BASE_MODEL:-/dutianyi/data/safety_verifier/models/Qwen3-8B}"
RUN_DIR="${RUN_DIR:-/data/dutianyi/OPSD_runs/qwen3_8b_dash_think_0920/dash_8b_think_0920}"
MERGED_ROOT="${MERGED_ROOT:-${RUN_DIR}/merged_hf_math_eval}"
STEPS="${STEPS:-23 46}"
RESULTS_ROOT="${RESULTS_ROOT:-/data/dutianyi/OPSD_eval/math_dash8b_0920}"
RUNTIME_DIR="${RUNTIME_DIR:-${RESULTS_ROOT}/runtime}"
JOB_LOG="${JOB_LOG:-${RESULTS_ROOT}/clusterx_eval.log}"
PREFLIGHT_LOG="${PREFLIGHT_LOG:-${RESULTS_ROOT}/preflight.log}"
EXPECTED_GPUS="${EXPECTED_GPUS:-4}"
BENCHMARKS="${BENCHMARKS:-AIME24 AIME25 HMMT25}"
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen3_8b_dash_think_0920}"

if [[ -z "${GPU_IDS:-}" ]]; then
  GPU_IDS="$(seq -s ' ' 0 $((EXPECTED_GPUS - 1)))"
fi

export PATH="$(dirname -- "${PYTHON_BIN}"):${PATH}"
export PYTHONPATH="${DASH_EXTRA}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${RESULTS_ROOT}" "${RUNTIME_DIR}" "$(dirname -- "${JOB_LOG}")" "$(dirname -- "${PREFLIGHT_LOG}")"
exec > >(tee "${JOB_LOG}") 2>&1

echo "DASH 8B math evaluation started at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"
echo "RUN_DIR=${RUN_DIR}"
echo "BASE_MODEL=${BASE_MODEL}"
echo "STEPS=${STEPS}"
echo "BENCHMARKS=${BENCHMARKS}"

gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
[[ "${gpu_count}" == "${EXPECTED_GPUS}" ]] || {
  echo "ERROR: expected ${EXPECTED_GPUS} GPU(s), found ${gpu_count}" >&2
  exit 1
}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "${PREFLIGHT_LOG}"

for required_path in "${PYTHON_BIN}" "${BASE_MODEL}/config.json" "${RUN_DIR}" \
    "${SCRIPT_DIR}/run_math_benchmarks_8B.sh" "${SCRIPT_DIR}/stop_vllm.sh" \
    "/dutianyi/OPSD/start_vllm.sh"; do
  [[ -e "${required_path}" ]] || {
    echo "ERROR: required path is missing: ${required_path}" >&2
    exit 1
  }
done

bash -n "${SCRIPT_DIR}/run_math_benchmarks_8B.sh" "${SCRIPT_DIR}/stop_vllm.sh"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<PY
import sys
sys.path.insert(0, "${DASH_EXTRA}")
import torch, transformers, peft, vllm
print("imports: torch=%s transformers=%s peft=%s vllm=%s" % (
    torch.__version__, transformers.__version__, peft.__version__, vllm.__version__
))
print("cuda_devices:", torch.cuda.device_count())
PY

if ! "${PYTHON_BIN}" -c 'import math_verify' >/dev/null 2>&1; then
  echo "math_verify is missing; installing the pinned benchmark dependencies."
  "${PYTHON_BIN}" -m pip install --disable-pip-version-check --no-cache-dir \
    -r "${SCRIPT_DIR}/MATH500/requirements.txt"
fi

read -r -a step_list <<< "${STEPS}"
(( ${#step_list[@]} > 0 )) || { echo "ERROR: STEPS is empty" >&2; exit 1; }
mkdir -p "${MERGED_ROOT}"

merged_model_is_complete() {
  local directory="$1"
  [[ -f "${directory}/config.json" ]] \
    && { [[ -f "${directory}/model.safetensors.index.json" ]] || [[ -f "${directory}/model.safetensors" ]]; } \
    && { [[ -f "${directory}/model.safetensors" ]] || compgen -G "${directory}/model-*.safetensors" >/dev/null; }
}

for step in "${step_list[@]}"; do
  [[ "${step}" =~ ^[0-9]+$ ]] || { echo "ERROR: invalid step ${step}" >&2; exit 1; }
  adapter_dir="${RUN_DIR}/checkpoint-${step}"
  target_dir="${MERGED_ROOT}/global_step_${step}_ck"
  [[ -f "${adapter_dir}/adapter_model.safetensors" || -f "${adapter_dir}/adapter_model.bin" ]] || {
    echo "ERROR: missing LoRA adapter: ${adapter_dir}" >&2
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
  echo "Merging LoRA ${adapter_dir} -> ${target_dir}"
  "${PYTHON_BIN}" - <<PY 2>&1 | tee "${merge_log}"
import sys
sys.path.insert(0, "${DASH_EXTRA}")

def _relax_peft_torchao_check() -> None:
    def _torchao_unavailable(*_args, **_kwargs):
        return False
    modules = []
    try:
        import peft.import_utils as peft_import_utils
        modules.append(peft_import_utils)
    except Exception:
        return
    try:
        import peft.tuners.lora.torchao as peft_lora_torchao
        modules.append(peft_lora_torchao)
    except Exception:
        pass
    for module in modules:
        checker = getattr(module, "is_torchao_available", None)
        if checker is None:
            continue
        try:
            if checker():
                continue
        except ImportError:
            pass
        if hasattr(checker, "cache_clear"):
            checker.cache_clear()
        setattr(module, "is_torchao_available", _torchao_unavailable)

_relax_peft_torchao_check()

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "${BASE_MODEL}"
adapter = "${adapter_dir}"
target = "${target_dir}"
print("loading base", base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cpu")
print("loading adapter", adapter)
model = PeftModel.from_pretrained(model, adapter)
print("merging")
model = model.merge_and_unload()
print("saving", target)
model.save_pretrained(target, safe_serialization=True)
tok = AutoTokenizer.from_pretrained(adapter, trust_remote_code=True)
tok.save_pretrained(target)
print("merge_ok")
PY
  merged_model_is_complete "${target_dir}" || {
    echo "ERROR: merged checkpoint validation failed: ${target_dir}" >&2
    exit 1
  }
done

echo "DASH_8B_0920_PREFLIGHT_OK"
echo "All ${#step_list[@]} LoRA checkpoints are merged; starting math evaluation."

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

echo "DASH_8B_0920_EVAL_OK"
