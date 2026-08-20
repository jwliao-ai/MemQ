#!/usr/bin/env bash
set -euo pipefail

ROOT="/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2"
PY="/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/healthbench-vpi/bin/python"
CONFIG="$ROOT/configs/vpi_healthbench_hard_k200_axis_feedback_8003_seed42.yaml"
RUN_DIR="$ROOT/results/healthbench/healthbench_hard_vpi_axis_feedback_8003_seed42"
PID_FILE="$RUN_DIR/healthbench_vpi_axis_feedback.pid"
OUT="$RUN_DIR/launcher.out"

status() {
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "RUNNING pid=$(cat "$PID_FILE")"
  else
    echo "STOPPED"
  fi
  for port in 8001 8003; do
    code=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/v1/models" || true)
    echo "API ${port}: ${code}"
  done
  [[ -f "$RUN_DIR/epoch_metrics.jsonl" ]] && tail -5 "$RUN_DIR/epoch_metrics.jsonl" || true
}

if [[ "${1:-start}" == "status" ]]; then
  status
  exit 0
fi

mkdir -p "$RUN_DIR"
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Already running: $(cat "$PID_FILE")"
  exit 0
fi

for port in 8001 8003; do
  curl -fsS --max-time 10 "http://127.0.0.1:${port}/v1/models" >/dev/null
done

cd /tmp
nohup "$PY" "$ROOT/run/run_healthbench_axis_feedback.py" --config "$CONFIG" >"$OUT" 2>&1 &
echo $! >"$PID_FILE"
echo "Started pid=$(cat "$PID_FILE") log=$OUT"
