#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${MEMRL2_PYTHON:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python}"
PORT="${DASHBOARD_PORT:-14743}"
REFRESH_SECONDS="${DASHBOARD_REFRESH_SECONDS:-300}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/results/llb/report_os_three_way_20260711}"
STATE_DIR="${ROOT}/logs/dashboards/llb_os_three_way"
ACTION="${1:-start}"

RAG_LOG="${RAG_LOG:-${ROOT}/logs/formal_llb_os_20260711/rag.out}"
NUMERIC_LOG="${NUMERIC_LOG:-${ROOT}/logs/formal_llb_os_shared_adjustment_20260711/vpi.out}"
TEXTUAL_LOG="${TEXTUAL_LOG:-${ROOT}/logs/formal_llb_os_textual_dynamic_final_20260711/textual.out}"
RAG_DIR="${RAG_DIR:-${ROOT}/results/llb/exp_llb_os_rag_10epoch_20260711_20260711-035045}"
NUMERIC_DIR="${NUMERIC_DIR:-${ROOT}/results/llb/exp_llb_os_vpi_full_10epoch_shared_adjustment_20260711_20260711-071119}"
TEXTUAL_DIR="${TEXTUAL_DIR:-${ROOT}/results/llb/exp_llb_os_vpi_textual_dynamic_10epoch_20260711_20260711-094547}"

mkdir -p "${STATE_DIR}" "${OUTPUT_DIR}"

pid_alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

stop_pid() {
  if pid_alive "$1"; then kill "$(cat "$1")" >/dev/null 2>&1 || true; fi
  rm -f "$1"
}

generate_once() {
  cd "${ROOT}"
  PYTHONPATH="${ROOT}" "${PYTHON}" run/generate_llb_os_three_way_report.py \
    --rag-log "${RAG_LOG}" --numeric-log "${NUMERIC_LOG}" --textual-log "${TEXTUAL_LOG}" \
    --rag-dir "${RAG_DIR}" --numeric-dir "${NUMERIC_DIR}" --textual-dir "${TEXTUAL_DIR}" \
    --output-dir "${OUTPUT_DIR}"
}

show_status() {
  if pid_alive "${STATE_DIR}/generator.pid"; then echo "OK generator pid=$(cat "${STATE_DIR}/generator.pid")"; else echo "DOWN generator"; fi
  if pid_alive "${STATE_DIR}/server.pid"; then echo "OK server pid=$(cat "${STATE_DIR}/server.pid") port=${PORT}"; else echo "DOWN server"; fi
  echo "Report: ${OUTPUT_DIR}/index.html"
  echo "Expose port ${PORT} in Qizhi, then open https://.../proxy/${PORT}/"
}

case "${ACTION}" in
  start)
    stop_pid "${STATE_DIR}/generator.pid"
    stop_pid "${STATE_DIR}/server.pid"
    generate_once >"${STATE_DIR}/generator.log" 2>&1
    nohup bash -c "while true; do cd '${ROOT}'; PYTHONPATH='${ROOT}' '${PYTHON}' run/generate_llb_os_three_way_report.py --rag-log '${RAG_LOG}' --numeric-log '${NUMERIC_LOG}' --textual-log '${TEXTUAL_LOG}' --rag-dir '${RAG_DIR}' --numeric-dir '${NUMERIC_DIR}' --textual-dir '${TEXTUAL_DIR}' --output-dir '${OUTPUT_DIR}' >>'${STATE_DIR}/generator.log' 2>&1; sleep '${REFRESH_SECONDS}'; done" >/dev/null 2>&1 &
    echo $! >"${STATE_DIR}/generator.pid"
    nohup "${PYTHON}" -m http.server "${PORT}" --bind 0.0.0.0 --directory "${OUTPUT_DIR}" >"${STATE_DIR}/server.log" 2>&1 &
    echo $! >"${STATE_DIR}/server.pid"
    sleep 1
    curl -fsS "http://127.0.0.1:${PORT}/summary.json" >/dev/null
    show_status
    ;;
  refresh) generate_once ;;
  status) show_status ;;
  stop) stop_pid "${STATE_DIR}/generator.pid"; stop_pid "${STATE_DIR}/server.pid"; show_status ;;
  *) echo "Usage: $0 [start|refresh|status|stop]" >&2; exit 2 ;;
esac
