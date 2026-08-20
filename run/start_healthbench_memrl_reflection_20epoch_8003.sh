#!/usr/bin/env bash
set -euo pipefail

ROOT=/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2
PY=/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/healthbench-vpi/bin/python
CONFIG=$ROOT/configs/memrl_healthbench_hard_20epoch_reflection_8003.yaml
RUN_DIR=$ROOT/results/healthbench/healthbench_hard_memrl_reflection_8003_seed42

for port in 8001 8003; do
  curl -fsS --max-time 10 "http://127.0.0.1:${port}/v1/models" >/dev/null
done

mkdir -p "$RUN_DIR"
if [[ -f "$RUN_DIR/healthbench_memrl_reflection.pid" ]] && kill -0 "$(cat "$RUN_DIR/healthbench_memrl_reflection.pid")" 2>/dev/null; then
  echo "Already running: $(cat "$RUN_DIR/healthbench_memrl_reflection.pid")"
  exit 0
fi

cd /tmp
nohup env PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$ROOT/run/run_healthbench_memrl.py" --config "$CONFIG" >"$RUN_DIR/launcher.out" 2>&1 &
echo $! >"$RUN_DIR/healthbench_memrl_reflection.pid"
echo "Started pid=$(cat "$RUN_DIR/healthbench_memrl_reflection.pid")"
