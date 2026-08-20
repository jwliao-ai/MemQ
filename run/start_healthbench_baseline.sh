#!/usr/bin/env bash
set -euo pipefail

ROOT="/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2"
PY="/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/healthbench-vpi/bin/python"
CONFIG="$ROOT/configs/vpi_healthbench_hard_k200_20epoch.yaml"
RUN_DIR="$ROOT/results/healthbench/qwen35_27b_no_memory_baseline_seed42"
PID_FILE="$RUN_DIR/baseline.pid"
OUT="$RUN_DIR/launcher.out"

mkdir -p "$RUN_DIR"
if [[ "${1:-start}" == "status" ]]; then
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "RUNNING pid=$(cat "$PID_FILE")"
  elif [[ -f "$RUN_DIR/COMMITTED.json" ]]; then
    echo "COMPLETED"
  else
    echo "STOPPED"
  fi
  [[ -f "$RUN_DIR/baseline_metrics.json" ]] && cat "$RUN_DIR/baseline_metrics.json"
  [[ -f "$OUT" ]] && tail -20 "$OUT"
  exit 0
fi

if [[ -f "$RUN_DIR/COMMITTED.json" ]]; then
  echo "Baseline already completed: $RUN_DIR/baseline_metrics.json"
  exit 0
fi
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Already running: $(cat "$PID_FILE")"
  exit 0
fi
for port in 8000 8004; do
  curl -fsS --max-time 10 "http://127.0.0.1:${port}/v1/models" >/dev/null
done

cd /tmp
nohup "$PY" "$ROOT/run/run_healthbench_baseline.py" \
  --config "$CONFIG" --output-dir "$RUN_DIR" >"$OUT" 2>&1 &
echo $! >"$PID_FILE"
echo "Started baseline pid=$(cat "$PID_FILE") log=$OUT"
