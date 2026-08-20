#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${DASHBOARD_NAME:-llb_os_vpi_vs_rag}"
PORT="${DASHBOARD_PORT:-14742}"
REFRESH_SECONDS="${DASHBOARD_REFRESH_SECONDS:-300}"
TASKS_PER_EPOCH="${TASKS_PER_EPOCH:-350}"
PYTHON="${MEMRL2_PYTHON:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python}"

VPI_LOG="${VPI_LOG:-${ROOT}/logs/formal_llb_os_20260711/vpi.out}"
RAG_LOG="${RAG_LOG:-${ROOT}/logs/formal_llb_os_20260711/rag.out}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/results/llb/report_os_vpi_vs_rag_20260711}"
STATE_DIR="${ROOT}/logs/dashboards/${NAME}"
ACTION="${1:-start}"

mkdir -p "${STATE_DIR}" "${OUTPUT_DIR}"

pid_alive() {
  local file="$1"
  [ -f "${file}" ] && kill -0 "$(cat "${file}")" 2>/dev/null
}

stop_pid() {
  local file="$1"
  if pid_alive "${file}"; then
    kill "$(cat "${file}")" >/dev/null 2>&1 || true
  fi
  rm -f "${file}"
}

generate_once() {
  cd "${ROOT}"
  PYTHONPATH="${ROOT}" "${PYTHON}" run/generate_llb_os_report.py \
    --vpi-log "${VPI_LOG}" \
    --rag-log "${RAG_LOG}" \
    --output-dir "${OUTPUT_DIR}" \
    --tasks-per-epoch "${TASKS_PER_EPOCH}"
}

show_status() {
  if pid_alive "${STATE_DIR}/generator.pid"; then
    echo "OK generator pid=$(cat "${STATE_DIR}/generator.pid")"
  else
    echo "DOWN generator"
  fi
  if pid_alive "${STATE_DIR}/server.pid"; then
    echo "OK server pid=$(cat "${STATE_DIR}/server.pid") port=${PORT}"
  else
    echo "DOWN server port=${PORT}"
  fi
  echo "Report: ${OUTPUT_DIR}/index.html"
  echo "Qizhi proxy: expose port ${PORT}, then open https://.../proxy/${PORT}/"
}

case "${ACTION}" in
  start)
    stop_pid "${STATE_DIR}/generator.pid"
    stop_pid "${STATE_DIR}/server.pid"
    generate_once >"${STATE_DIR}/generator.log" 2>&1
    nohup bash -c "while true; do cd '${ROOT}'; PYTHONPATH='${ROOT}' '${PYTHON}' run/generate_llb_os_report.py --vpi-log '${VPI_LOG}' --rag-log '${RAG_LOG}' --output-dir '${OUTPUT_DIR}' --tasks-per-epoch '${TASKS_PER_EPOCH}' >>'${STATE_DIR}/generator.log' 2>&1; sleep '${REFRESH_SECONDS}'; done" \
      >/dev/null 2>&1 &
    echo $! >"${STATE_DIR}/generator.pid"
    nohup "${PYTHON}" -m http.server "${PORT}" --bind 0.0.0.0 --directory "${OUTPUT_DIR}" \
      >"${STATE_DIR}/server.log" 2>&1 &
    echo $! >"${STATE_DIR}/server.pid"
    sleep 1
    curl -fsS "http://127.0.0.1:${PORT}/summary.json" >/dev/null
    show_status
    ;;
  status)
    show_status
    ;;
  stop)
    stop_pid "${STATE_DIR}/generator.pid"
    stop_pid "${STATE_DIR}/server.pid"
    show_status
    ;;
  refresh)
    generate_once
    ;;
  *)
    echo "Usage: $0 [start|status|stop|refresh]" >&2
    exit 2
    ;;
esac
