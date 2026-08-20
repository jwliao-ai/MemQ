#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python}"
CONFIG="${ROOT}/configs/vpi_llb_os_structured_actor_success_traj_qtext_8003.yaml"
WRAPPER="${ROOT}/run/llb_with_muxi_docker.sh"
NAME="structured_regionhistory_rewardconstraint_8003"
STATE="${ROOT}/logs/formal_${NAME}_seed42"
PID_FILE="${STATE}/${NAME}.pid"
LOG_FILE="${STATE}/${NAME}.out"
ACTION="${1:-start}"

validate_config() {
  "${PYTHON}" - "${ROOT}" "${CONFIG}" <<'PY'
import json
import sys
from pathlib import Path
import yaml

root = Path(sys.argv[1])
config = yaml.safe_load(Path(sys.argv[2]).read_text(encoding="utf-8"))
experiment = config["experiment"]
vpi = config["vpi"]
assert experiment["random_seed"] == 42
assert experiment["num_epochs"] == 20
assert experiment["llb_latest_memory_per_query"] is True
assert vpi["n_regions"] == 80
assert vpi["textual_region_constrained_retrieval"] is True
assert vpi["textual_region_history_backfill"] is True
assert vpi["textual_actor_memory_view"] == "successful_trajectory_plus_q_text"
assert "textual_gradient_mode" not in vpi

manifest = Path(vpi["routing_manifest_path"])
if not manifest.is_absolute():
    manifest = root / manifest
rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
assert len(rows) == 350
assert len({str(row["task_id"]) for row in rows}) == 350
assert len({int(row["region_id"]) for row in rows}) == 80
print("CONFIG OK structured-only tasks=350 regions=80 seed=42")
PY
}

status() {
  if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
    echo "RUNNING ${NAME} pid=$(cat "${PID_FILE}")"
  else
    echo "DOWN ${NAME}"
  fi
  if [[ -f "${LOG_FILE}" ]]; then
    grep -E 'Processing mini-batch|Completed [0-9]+/[0-9]+ trajectories|Epoch [0-9]+ Training Stats|Epoch [0-9]+ complete|Training completed|Traceback|ERROR|context.over|Missing [0-9]+/' "${LOG_FILE}" | tail -8 || true
  fi
}

case "${ACTION}" in
  start)
    validate_config
    for port in 8001 8003; do
      curl -fsS --max-time 10 "http://127.0.0.1:${port}/v1/models" >/dev/null
      echo "API ${port} OK"
    done
    DOCKER_HOST=tcp://127.0.0.1:23750 "${PYTHON}" - <<'PY'
import docker
assert docker.from_env(timeout=10).ping()
print("DOCKER 23750 OK")
PY
    mkdir -p "${STATE}"
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
      status
      exit 0
    fi
    cd "${ROOT}"
    nohup env \
      PYTHONPATH="${ROOT}" \
      LLB_DOCKER_TCP_PORT=23750 \
      OS_INTERACTION_MAX_CONTAINERS=64 \
      OS_INTERACTION_DOCKER_LABEL_LIMIT=64 \
      OS_INTERACTION_CREATE_RETRIES=8 \
      OS_INTERACTION_LOCK_DIR="/tmp/os_interaction_container_locks_${NAME}" \
      "${WRAPPER}" --config "${CONFIG}" >"${LOG_FILE}" 2>&1 &
    echo $! >"${PID_FILE}"
    sleep 5
    status
    ;;
  status)
    status
    ;;
  stop)
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
      kill "$(cat "${PID_FILE}")"
    fi
    echo "STOPPED ${NAME}"
    ;;
  *)
    echo "Usage: $0 [start|status|stop]" >&2
    exit 2
    ;;
esac
