#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLB_WRAPPER="${ROOT}/run/llb_with_muxi_docker.sh"
STATE_DIR="${ROOT}/logs/formal_llb_os_textual_k80_regionconstrained_10epoch_strict_retry_b4_8003_20260713"
CONFIG="${ROOT}/configs/vpi_llb_os_textual_k80_regionconstrained_10epoch_strict_retry_8003_20260713.yaml"
ACTION="${1:-start}"
PID_FILE="${STATE_DIR}/k80_strict_retry_b4.pid"
LOG_FILE="${STATE_DIR}/k80_strict_retry_b4.out"

mkdir -p "${STATE_DIR}"

pid_alive() {
  [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null
}

show_status() {
  if pid_alive; then
    echo "RUNNING k80-regionconstrained-strict-retry-b4 pid=$(cat "${PID_FILE}")"
  else
    echo "DOWN    k80-regionconstrained-strict-retry-b4"
  fi
  if [ -f "${LOG_FILE}" ]; then
    latest="$(grep -E 'Retrying [0-9]+ missing|Missing [0-9]+/[0-9]+ trajectories|Completed [0-9]+/[0-9]+ trajectories|Processing mini-batch|Epoch [0-9]+ Training Stats|Epoch [0-9]+ complete|Training completed|RuntimeError|unhandled error|Traceback' "${LOG_FILE}" | tail -3 || true)"
    [ -n "${latest}" ] && echo "${latest}"
  fi
  return 0
}

case "${ACTION}" in
  start)
    if ! pid_alive; then
      cd "${ROOT}"
      nohup env \
        PYTHONPATH="${ROOT}" \
        LLB_DOCKER_TCP_PORT="${LLB_DOCKER_TCP_PORT:-23750}" \
        OS_INTERACTION_MAX_CONTAINERS="${OS_INTERACTION_MAX_CONTAINERS:-96}" \
        OS_INTERACTION_DOCKER_LABEL_LIMIT="${OS_INTERACTION_DOCKER_LABEL_LIMIT:-128}" \
        OS_INTERACTION_LOCK_DIR="/tmp/os_interaction_container_locks_k80_strict_retry_b4_20260713" \
        "${LLB_WRAPPER}" --config "${CONFIG}" \
        >"${LOG_FILE}" 2>&1 &
      echo $! >"${PID_FILE}"
    fi
    sleep 3
    show_status
    ;;
  status)
    show_status
    ;;
  stop)
    if pid_alive; then
      kill "$(cat "${PID_FILE}")"
    fi
    rm -f "${PID_FILE}"
    show_status
    ;;
  *)
    echo "Usage: $0 [start|status|stop]" >&2
    exit 2
    ;;
esac
