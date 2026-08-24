#!/usr/bin/env bash
set -Eeuo pipefail

# Teacher-continuation-only ablation for the current Qwen3-8B training sequence.
#
# Preserved from train_sequence.sh:
#   - sampled-token k1 policy-gradient OPD
#   - Teacher continuation
#   - all FSDP/vLLM/CUDA settings, evaluation cadence, and checkpoint cadence
#   - non-thinking followed by thinking (or START_FROM=8b_thinking)
#   - the dataset's static Teacher prompt
#
# Disabled for this ablation:
#   - Bridge Curriculum and its progress feedback
#   - dynamic DAG prompt selection
#   - periodic Student-to-Teacher checkpoint refresh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_LAUNCHER="${BASE_LAUNCHER:-${SCRIPT_DIR}/train_sequence.sh}"

if [[ ! -f "${BASE_LAUNCHER}" ]]; then
    echo "Error: base launcher does not exist: ${BASE_LAUNCHER}" >&2
    exit 2
fi

# Keep this ablation isolated from every existing experiment and checkpoint.
export OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/shared/guoshaoxiong/models/OPSD/continuation_only}"
export LOG_DIR="${LOG_DIR:-/mnt/shared/guoshaoxiong/models/OPSD/logs/continuation_only}"
export PROJECT_NAME="${PROJECT_NAME:-opsd_continuation_only_ablation}"

# Lock the ablation switches instead of inheriting possibly stale shell values.
export BRIDGE_CURRICULUM=false
export DYNAMIC_DAG_PROMPT=false
export DATA_SHUFFLE=true
export TEACHER_UPDATE_MODE=fixed
export TEACHER_UPDATE_INTERVAL_EPOCHS=1

echo "Starting Teacher-continuation-only ablation"
echo "  base launcher:        ${BASE_LAUNCHER}"
echo "  output root:          ${OUTPUT_ROOT}"
echo "  bridge curriculum:    ${BRIDGE_CURRICULUM}"
echo "  dynamic DAG selector: ${DYNAMIC_DAG_PROMPT}"
echo "  data shuffle:          ${DATA_SHUFFLE}"
echo "  Teacher update mode:  ${TEACHER_UPDATE_MODE}"
echo "  Teacher continuation: enabled by the base training script"

exec bash "${BASE_LAUNCHER}" "$@"
