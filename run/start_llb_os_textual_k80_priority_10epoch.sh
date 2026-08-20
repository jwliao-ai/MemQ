#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${MEMRL2_PYTHON:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python}"
DOCKER_SOCKET="${DOCKER_HOST:-unix:///tmp/muxi_embedding_docker.sock}"
OS_MAX_CONTAINERS="${OS_INTERACTION_MAX_CONTAINERS:-64}"
STATE_DIR="${ROOT}/logs/formal_llb_os_textual_k80_priority_10epoch_8000_20260712"
CONFIG="${ROOT}/configs/vpi_llb_os_textual_regionmem5_k80_10epoch_fast10h_8000_priority.yaml"
ACTION="${1:-start}"
PID_FILE="${STATE_DIR}/k80.pid"
LOG_FILE="${STATE_DIR}/k80.out"

mkdir -p "${STATE_DIR}"

pid_alive() {
  [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null
}

show_status() {
  if pid_alive; then
    echo "RUNNING k=80-priority pid=$(cat "${PID_FILE}")"
  else
    echo "DOWN    k=80-priority"
  fi
  if [ -f "${LOG_FILE}" ]; then
    latest="$(grep -E 'Processing mini-batch|\[VPI\] Mini-batch stats|Epoch [0-9]+ Training Stats|Training completed|unhandled error' "${LOG_FILE}" | tail -1 || true)"
    [ -n "${latest}" ] && echo "  ${latest}"
  fi
  return 0
}

case "${ACTION}" in
  start)
    if ! pid_alive; then
      cd "${ROOT}"
      nohup env \
        PYTHONPATH="${ROOT}" \
        DOCKER_HOST="${DOCKER_SOCKET}" \
        OS_INTERACTION_MAX_CONTAINERS="${OS_MAX_CONTAINERS}" \
        OS_INTERACTION_LOCK_DIR="/tmp/os_interaction_container_locks_k80" \
        "${PYTHON}" run/run_llb.py --config "${CONFIG}" \
        >"${LOG_FILE}" 2>&1 &
      echo $! >"${PID_FILE}"
    fi
    sleep 2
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
