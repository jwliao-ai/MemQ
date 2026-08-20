#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${MEMRL2_PYTHON:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python}"
DOCKER_SOCKET="${DOCKER_HOST:-unix:///tmp/muxi_embedding_docker.sock}"
LLB_WRAPPER="${ROOT}/run/llb_with_muxi_docker.sh"
STATE_DIR="${ROOT}/logs/formal_llb_os_value_memrl_10epoch_posttext_8000_20260712"
ACTION="${1:-start}"

mkdir -p "${STATE_DIR}"

pid_alive() {
  [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null
}

config_for() {
  case "$1" in
    value) echo "${ROOT}/configs/vpi_llb_os_value_aligned_k80_10epoch_fast10h.yaml" ;;
    memrl) echo "${ROOT}/configs/memrl_llb_os_10epoch_fast10h.yaml" ;;
    *) return 2 ;;
  esac
}

show_status() {
  for method in value memrl; do
    pid_file="${STATE_DIR}/${method}.pid"
    log_file="${STATE_DIR}/${method}.out"
    if pid_alive "${pid_file}"; then
      echo "RUNNING ${method} pid=$(cat "${pid_file}")"
    else
      echo "DOWN    ${method}"
    fi
    if [ -f "${log_file}" ]; then
      latest="$(grep -E 'Processing mini-batch|\[VPI\] Mini-batch stats|Epoch [0-9]+ Training Stats|Training completed|unhandled error' "${log_file}" | tail -1 || true)"
      [ -n "${latest}" ] && echo "  ${latest}"
    fi
  done
}

case "${ACTION}" in
  start)
    for method in value memrl; do
      pid_file="${STATE_DIR}/${method}.pid"
      log_file="${STATE_DIR}/${method}.out"
      if pid_alive "${pid_file}"; then
        continue
      fi
      cd "${ROOT}"
      nohup env \
        PYTHONPATH="${ROOT}" \
        DOCKER_HOST="${DOCKER_SOCKET}" \
        OS_INTERACTION_MAX_CONTAINERS="${OS_INTERACTION_MAX_CONTAINERS:-64}" \
        OS_INTERACTION_LOCK_DIR="/tmp/os_interaction_container_locks_${method}_posttext" \
        "${LLB_WRAPPER}" --config "$(config_for "${method}")" \
        >"${log_file}" 2>&1 &
      echo $! >"${pid_file}"
    done
    sleep 2
    show_status
    ;;
  status)
    show_status
    ;;
  stop)
    for method in value memrl; do
      pid_file="${STATE_DIR}/${method}.pid"
      if pid_alive "${pid_file}"; then
        kill "$(cat "${pid_file}")"
      fi
      rm -f "${pid_file}"
    done
    show_status
    ;;
  *)
    echo "Usage: $0 [start|status|stop]" >&2
    exit 2
    ;;
esac
