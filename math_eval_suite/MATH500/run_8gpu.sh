#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export BENCHMARKS="MATH500"
exec bash "${ROOT}/run_math_benchmarks_8gpu.sh" "$@"
