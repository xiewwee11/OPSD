#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

MODEL="${MODEL:-qwen3-4B}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
API_KEY="${API_KEY:-EMPTY}"
DATASET="${DATASET:-${SCRIPT_DIR}/data/aime_2025.jsonl}"
MODEL_SLUG="$(printf '%s' "${MODEL}" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[-.]+//; s/[-.]+$//')"
MODEL_SLUG="${MODEL_SLUG:-unnamed-model}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/${MODEL_SLUG}}"

if [[ ! -f "${DATASET}" ]]; then
  echo "数据集不存在：${DATASET}" >&2
  echo "可先执行：python ${SCRIPT_DIR}/prepare_dataset.py" >&2
  exit 2
fi

exec python "${SCRIPT_DIR}/aime25_eval.py" \
  --mode all \
  --dataset "${DATASET}" \
  --output-dir "${OUTPUT_DIR}" \
  --base-url "${BASE_URL}" \
  --api-key "${API_KEY}" \
  --model "${MODEL}" \
  --concurrency "${CONCURRENCY:-24}" \
  --max-tokens "${MAX_TOKENS:-12288}" \
  --temperature "${TEMPERATURE:-0.6}" \
  --top-p "${TOP_P:-1}" \
  --seed "${SEED:-42}" \
  --n "${N:-8}" \
  --pass-k "${PASS_K:-${N:-8}}" \
  --timeout "${TIMEOUT:-900}" \
  --retries "${RETRIES:-3}" \
  ${OVERWRITE:+--overwrite}
