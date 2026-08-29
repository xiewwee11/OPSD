#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL:?Set MODEL to the vLLM served model name}"

MODEL_SLUG="${MODEL//\//_}"
args=(
  --mode all
  --dataset "${DATASET:-${SCRIPT_DIR}/data/aime_2024.jsonl}"
  --output-dir "${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/${MODEL_SLUG}}"
  --model "${MODEL}"
  --base-url "${BASE_URL:-http://127.0.0.1:8000/v1}"
  --api-key "${API_KEY:-EMPTY}"
  --concurrency "${CONCURRENCY:-32}"
  --n "${N:-8}"
  --max-tokens "${MAX_TOKENS:-12288}"
  --temperature "${TEMPERATURE:-0.6}"
  --top-p "${TOP_P:-1.0}"
  --top-k "${TOP_K:--1}"
  --min-p "${MIN_P:-0.0}"
  --seed "${SEED:-42}"
  --thinking "${THINKING:-default}"
  --timeout "${TIMEOUT:-900}"
  --retries "${RETRIES:-3}"
)
[[ -n "${OVERWRITE:-}" ]] && args+=(--overwrite)
[[ "${ALLOW_HF_FALLBACK:-false}" == "true" ]] && args+=(--allow-hf-fallback)
[[ "${ALLOW_ANSWER_FALLBACK:-false}" == "true" ]] && args+=(--allow-answer-fallback)

exec "${PYTHON_BIN:-python}" "${SCRIPT_DIR}/evaluate.py" "${args[@]}"
