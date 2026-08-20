#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 RUN_DIR EPOCH EXPERIMENT_PID_FILE PYTHON" >&2
  exit 64
fi

run_dir=$1
epoch=$2
experiment_pid_file=$3
python=$4

while true; do
  if [[ -f "$run_dir/checkpoints/epoch_${epoch}/COMMITTED.json" \
        && -f "$run_dir/vpi/vpi_critic_epoch_${epoch}.json" ]]; then
    exec "$python" scripts/audit_healthbench_self_batch.py \
      "$run_dir" --epoch "$epoch"
  fi
  experiment_pid=$(cat "$experiment_pid_file" 2>/dev/null || true)
  if [[ -z "$experiment_pid" ]] || ! kill -0 "$experiment_pid" 2>/dev/null; then
    echo "experiment exited before epoch ${epoch} committed" >&2
    exit 2
  fi
  sleep 60
done
