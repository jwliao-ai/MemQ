#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${MEMRL2_PYTHON:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python}"
API_STATUS="${API_STATUS:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/mrl-textgrad/.connect/api_tunnels/ensure_api_tunnels.py status}"

K80_LOG="${ROOT}/logs/formal_llb_os_textual_k80_regionconstrained_10epoch_strict_retry_b4_8003_20260713/k80_strict_retry_b4.out"
RAG_LOG="${ROOT}/logs/llb_os_rag_no_reflection_20epoch_8000_20260713_20260713-094549.log"
MEMP_LOG="${ROOT}/logs/llb_os_memp_20epoch_8000_20260713_20260713-094549.log"

count_pattern() {
  local pattern="$1"
  local file="$2"
  if [ -f "${file}" ]; then
    grep -cE "${pattern}" "${file}" || true
  else
    echo 0
  fi
}

count_recent_pattern() {
  local pattern="$1"
  local file="$2"
  local lines="${3:-2000}"
  if [ -f "${file}" ]; then
    tail -n "${lines}" "${file}" | grep -cE "${pattern}" || true
  else
    echo 0
  fi
}

last_match() {
  local pattern="$1"
  local file="$2"
  if [ -f "${file}" ]; then
    grep -E "${pattern}" "${file}" | tail -1 || true
  fi
}

show_log_summary() {
  local name="$1"
  local file="$2"
  echo
  echo "## ${name}"
  if [ ! -f "${file}" ]; then
    echo "log_missing ${file}"
    return
  fi
  echo "log=${file}"
  echo "last_progress=$(last_match 'STARTING EPOCH|Processing mini-batch|Completed [0-9]+/[0-9]+ trajectories|Epoch [0-9]+ Training Stats|Training completed' "${file}")"
  echo "completed_batches=$(count_pattern 'Completed [0-9]+/[0-9]+ trajectories' "${file}")"
  echo "retry_missing_total=$(count_pattern 'Retrying [0-9]+ missing' "${file}")"
  echo "context_overflow_warning_total=$(count_pattern 'Skipping textual value packet due to context overflow|longer than the model' "${file}")"
  echo "traceback_total=$(count_pattern 'Traceback|RuntimeError|unhandled error' "${file}")"
  echo "api_protocol_errors_total=$(count_pattern 'APIConnectionError|RemoteProtocolError' "${file}")"
  echo "connection_pool_warning_total=$(count_pattern 'Connection pool is full' "${file}")"
  echo "finish_length_warning_total=$(count_pattern 'LLM generation stopped early' "${file}")"
  echo "recent_retry_missing=$(count_recent_pattern 'Retrying [0-9]+ missing' "${file}")"
  echo "recent_context_overflow_warning=$(count_recent_pattern 'Skipping textual value packet due to context overflow|longer than the model' "${file}")"
  echo "recent_traceback=$(count_recent_pattern 'Traceback|RuntimeError|unhandled error' "${file}")"
  echo "recent_api_protocol_errors=$(count_recent_pattern 'APIConnectionError|RemoteProtocolError' "${file}")"
  echo "recent_connection_pool_warning=$(count_recent_pattern 'Connection pool is full' "${file}")"
  echo "recent_finish_length_warning=$(count_recent_pattern 'LLM generation stopped early' "${file}")"
}

snapshot() {
  cd "${ROOT}"
  echo "===== LLB OS Monitor $(date -Is) ====="
  echo
  echo "## Processes"
  ps -eo pid,ppid,etime,pcpu,pmem,args | grep -E 'run_llb.py' | grep -v grep || true

  echo
  echo "## API"
  if [ -x "${API_STATUS%% *}" ]; then
    ${API_STATUS} || true
  else
    echo "api_status_command_missing ${API_STATUS}"
  fi

  echo
  echo "## Docker"
  "${PYTHON}" - <<'PY' || true
import docker
try:
    c = docker.DockerClient(base_url="tcp://127.0.0.1:23750", timeout=10)
    print("docker_ping", c.ping(), "api", c.version().get("ApiVersion"))
    print("live_os", len(c.api.containers(quiet=True, all=False, filters={"label":["created_by=os-pipeline"]})))
    print("run_id_labeled", len(c.api.containers(quiet=True, all=False, filters={"label":["os_pipeline_run_id"]})))
except Exception as exc:
    print("docker_error", type(exc).__name__, str(exc))
PY

  show_log_summary "K80_TEXT_VPI_B4" "${K80_LOG}"
  show_log_summary "RAG_NO_REFLECTION" "${RAG_LOG}"
  show_log_summary "MEMP" "${MEMP_LOG}"
}

case "${1:-status}" in
  status)
    snapshot
    ;;
  loop)
    interval="${2:-600}"
    iterations="${3:-12}"
    i=0
    while [ "${i}" -lt "${iterations}" ]; do
      snapshot
      i=$((i + 1))
      [ "${i}" -lt "${iterations}" ] && sleep "${interval}"
    done
    ;;
  *)
    echo "Usage: $0 [status|loop interval_seconds iterations]" >&2
    exit 2
    ;;
esac
