#!/usr/bin/env bash
set -Eeuo pipefail

: "${PID_FILE:?PID_FILE must point to a vLLM process-group pid file}"

if [[ ! -f "${PID_FILE}" ]]; then
  exit 0
fi

pgid="$(<"${PID_FILE}")"
if [[ -n "${pgid}" ]] && kill -0 -- "-${pgid}" 2>/dev/null; then
  kill -TERM -- "-${pgid}" 2>/dev/null || true
  for _ in {1..20}; do
    kill -0 -- "-${pgid}" 2>/dev/null || break
    sleep 1
  done
  if kill -0 -- "-${pgid}" 2>/dev/null; then
    kill -KILL -- "-${pgid}" 2>/dev/null || true
  fi
fi
rm -f -- "${PID_FILE}"
