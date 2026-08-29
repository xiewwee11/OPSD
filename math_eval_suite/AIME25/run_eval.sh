#!/usr/bin/env bash
set -Eeuo pipefail

# Compatibility entry point used by the shared multi-checkpoint launcher.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_aime25.sh"
