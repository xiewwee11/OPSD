#!/usr/bin/env bash
set -Eeuo pipefail

PID_FILE="${PID_FILE:-./vllm.pid}"

if [[ ! -f "${PID_FILE}" ]]; then
  echo "No ${PID_FILE} found. Inspect GPU owners with:"
  echo "  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader"
  exit 1
fi

pgid="$(cat "${PID_FILE}")"
if [[ ! "${pgid}" =~ ^[0-9]+$ ]]; then
  echo "Invalid process-group id in ${PID_FILE}: ${pgid}" >&2
  exit 2
fi

if ! kill -0 -- "-${pgid}" 2>/dev/null; then
  echo "Process group ${pgid} is no longer running; removing stale PID file."
  rm -f "${PID_FILE}"
  exit 0
fi

echo "Stopping vLLM process group ${pgid}..."
kill -TERM -- "-${pgid}"
for _ in {1..20}; do
  kill -0 -- "-${pgid}" 2>/dev/null || break
  sleep 1
done

if kill -0 -- "-${pgid}" 2>/dev/null; then
  echo "Process group did not stop in 20s; sending SIGKILL."
  kill -KILL -- "-${pgid}"
fi

rm -f "${PID_FILE}"
echo "Stopped. Verify with nvidia-smi."
