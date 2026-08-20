#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="${ROOT}/logs/formal_llb_os_posttext_queue_20260712"
LOG_FILE="${STATE_DIR}/queue.out"
PID_FILE="${STATE_DIR}/queue.pid"
POLL_SECONDS="${POLL_SECONDS:-300}"

mkdir -p "${STATE_DIR}"

if [ "${1:-start}" = "status" ]; then
  if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
    echo "RUNNING queue pid=$(cat "${PID_FILE}")"
  else
    echo "DOWN    queue"
  fi
  tail -5 "${LOG_FILE}" 2>/dev/null || true
  exit 0
fi

if [ "${1:-start}" != "start" ]; then
  echo "Usage: $0 [start|status]" >&2
  exit 2
fi

if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "queue already running pid=$(cat "${PID_FILE}")"
  exit 0
fi

nohup bash -c '
  set -euo pipefail
  root="$1"
  poll="$2"
  k30="$root/logs/formal_llb_os_textual_regionmem5_partialflush_10epoch_fast10h_8003_20260712/k30.out"
  k50="$root/logs/formal_llb_os_textual_regionmem5_partialflush_10epoch_fast10h_8003_20260712/k50.out"
  k80="$root/logs/formal_llb_os_textual_k80_priority_10epoch_8000_20260712/k80.out"
  while true; do
    complete=1
    for log in "$k30" "$k50" "$k80"; do
      grep -q "Training completed!" "$log" 2>/dev/null || complete=0
    done
    if [ "$complete" -eq 1 ]; then
      echo "$(date -Is) Text VPI runs complete; starting Value VPI and MemRL"
      "$root/run/start_llb_os_value_memrl_10epoch_posttext.sh" start
      exit 0
    fi
    echo "$(date -Is) waiting for Text VPI runs"
    sleep "$poll"
  done
' bash "${ROOT}" "${POLL_SECONDS}" >>"${LOG_FILE}" 2>&1 &
echo $! >"${PID_FILE}"
echo "started queue pid=$(cat "${PID_FILE}")"
