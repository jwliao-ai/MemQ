#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WRAPPER="${ROOT}/run/llb_with_muxi_docker.sh"
CONFIG="${ROOT}/configs/memrl_failed_trajectory_reflection_llb_os_20epoch_8004_20260717.yaml"
NAME="memrl_failed_trajectory_reflection_8004"
STATE="${ROOT}/logs/formal_${NAME}_seed42"
PID_FILE="${STATE}/${NAME}.pid"
LOG_FILE="${STATE}/${NAME}.out"
ACTION="${1:-start}"
PYTHON="${PYTHON:-/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python}"

validate_config() {
  "${PYTHON}" - "${ROOT}" "${CONFIG}" <<'PY'
import json
import sys
from pathlib import Path

import yaml

from mrl_tg.configs.config import MempConfig

root = Path(sys.argv[1])
config_path = Path(sys.argv[2])
config = MempConfig(**yaml.safe_load(config_path.read_text(encoding="utf-8")))
dataset_path = root / config.experiment.split_file
dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
if len(dataset) != 350:
    raise SystemExit(f"Expected 350 tasks, got {len(dataset)}")
if config.experiment.algorithm != "memrl":
    raise SystemExit(f"Expected algorithm=memrl, got {config.experiment.algorithm}")
if config.experiment.num_epochs != 20 or config.experiment.random_seed != 42:
    raise SystemExit("Expected 20 epochs and seed 42")
if not config.memory.adjustment_include_failed_trajectory:
    raise SystemExit("Failed-trajectory inclusion must be enabled")
if config.llm.base_url != "http://127.0.0.1:8004/v1":
    raise SystemExit(f"Unexpected chat API: {config.llm.base_url}")
print("CONFIG OK tasks=350 epochs=20 seed=42 failed_trajectory=true")
PY
}

preflight() {
  curl -fsS --max-time 10 http://127.0.0.1:8004/v1/models >/dev/null
  curl -fsS --max-time 10 http://127.0.0.1:8001/v1/models >/dev/null
  DOCKER_HOST=tcp://127.0.0.1:23750 "${PYTHON}" - <<'PY'
import docker
client = docker.from_env(timeout=10)
assert client.ping()
print("PREFLIGHT OK APIs=8004,8001 docker=23750")
PY
}

latest_run() {
  "${PYTHON}" - "${ROOT}" "${CONFIG}" <<'PY'
import sys
from pathlib import Path
import yaml

root = Path(sys.argv[1])
name = yaml.safe_load(Path(sys.argv[2]).read_text())["experiment"]["experiment_name"]
runs = list((root / "results" / "llb").glob(f"exp_{name}_*"))
if not runs:
    raise SystemExit(f"No result directory found for {name}")
print(max(runs, key=lambda path: path.stat().st_mtime))
PY
}

start_run() {
  local resume_dir="${1:-}"
  mkdir -p "${STATE}"
  if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
    echo "RUNNING pid=$(cat "${PID_FILE}")"
    return
  fi
  local extra=()
  if [ -n "${resume_dir}" ]; then
    extra+=(--resume-run-dir "${resume_dir}")
  fi
  cd "${ROOT}"
  nohup env PYTHONPATH="${ROOT}" LLB_DOCKER_TCP_PORT=23750 OS_INTERACTION_MAX_CONTAINERS=96 OS_INTERACTION_DOCKER_LABEL_LIMIT=128 OS_INTERACTION_CREATE_RETRIES=8 OS_INTERACTION_LOCK_DIR="/tmp/os_interaction_container_locks_${NAME}" "${WRAPPER}" --config "${CONFIG}" "${extra[@]}" >"${LOG_FILE}" 2>&1 &
  echo $! >"${PID_FILE}"
  echo "STARTED pid=$(cat "${PID_FILE}") log=${LOG_FILE}"
}

status_run() {
  if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
    echo "RUNNING pid=$(cat "${PID_FILE}")"
  else
    echo "DOWN"
  fi
  if [ -f "${LOG_FILE}" ]; then
    grep -E 'Processing mini-batch|Completed [0-9]+/[0-9]+ trajectories|Epoch [0-9]+ Training Stats|Training completed|Traceback|ERROR|WARNING' "${LOG_FILE}" | tail -10 || true
  fi
}

case "${ACTION}" in
  start)
    validate_config
    preflight
    start_run
    sleep 8
    status_run
    ;;
  resume)
    validate_config
    preflight
    start_run "$(latest_run)"
    sleep 8
    status_run
    ;;
  status)
    status_run
    ;;
  stop)
    if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
      kill "$(cat "${PID_FILE}")"
    fi
    rm -f "${PID_FILE}"
    echo "STOPPED"
    ;;
  *)
    echo "Usage: $0 [start|resume|status|stop]" >&2
    exit 2
    ;;
esac
