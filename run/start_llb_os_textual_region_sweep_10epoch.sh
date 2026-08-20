#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${MEMRL2_PYTHON:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python}"
DOCKER_SOCKET="${DOCKER_HOST:-unix:///tmp/muxi_embedding_docker.sock}"
STATE_DIR="${ROOT}/logs/formal_llb_os_textual_regionmem5_partialflush_10epoch_8003_20260712"
ACTION="${1:-start}"

mkdir -p "${STATE_DIR}"

pid_alive() {
  [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null
}

config_for() {
  echo "${ROOT}/configs/vpi_llb_os_textual_regionmem5_k${1}_10epoch.yaml"
}

show_status() {
  for regions in 30 50 80; do
    pid_file="${STATE_DIR}/k${regions}.pid"
    log_file="${STATE_DIR}/k${regions}.out"
    if pid_alive "${pid_file}"; then
      echo "RUNNING k=${regions} pid=$(cat "${pid_file}")"
    else
      echo "DOWN    k=${regions}"
    fi
    if [ -f "${log_file}" ]; then
      latest="$(grep -E 'Processing mini-batch|\[VPI\] Mini-batch stats|Training completed' "${log_file}" | tail -1 || true)"
      [ -n "${latest}" ] && echo "  ${latest}"
    fi
  done
}

case "${ACTION}" in
  start)
    for regions in 30 50 80; do
      pid_file="${STATE_DIR}/k${regions}.pid"
      log_file="${STATE_DIR}/k${regions}.out"
      if pid_alive "${pid_file}"; then
        continue
      fi
      cd "${ROOT}"
      nohup env \
        PYTHONPATH="${ROOT}" \
        DOCKER_HOST="${DOCKER_SOCKET}" \
        "${PYTHON}" run/run_llb.py --config "$(config_for "${regions}")" \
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
    for regions in 30 50 80; do
      pid_file="${STATE_DIR}/k${regions}.pid"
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
