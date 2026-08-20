#!/usr/bin/env bash
set -euo pipefail

ROOT="/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2"
PY="/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/healthbench-vpi/bin/python"
MODE="${1:-preflight}"
mkdir -p "$ROOT/logs/gdpval_launch"

case "$MODE" in
  preflight)
    EXTRA="--epochs 1 --stratified-smoke 12"
    ;;
  single-epoch)
    EXTRA="--epochs 1"
    ;;
  formal)
    EXTRA=""
    ;;
  *) echo "usage: $0 preflight|single-epoch|formal" >&2; exit 2 ;;
esac

launch_one() {
  local spec="$1"
  name="${spec%%:*}"; config="${spec#*:}"
  if [[ "$MODE" == "preflight" || "$MODE" == "single-epoch" ]]; then
    "$PY" "$ROOT/run/run_gdpval.py" --config "$ROOT/$config" $EXTRA \
      > "$ROOT/logs/gdpval_launch/${name}_${MODE}.out" 2>&1
    return
  fi
  nohup "$PY" "$ROOT/run/run_gdpval.py" --config "$ROOT/$config" $EXTRA \
    > "$ROOT/logs/gdpval_launch/${name}_${MODE}.out" 2>&1 &
  echo $! > "$ROOT/logs/gdpval_launch/${name}_${MODE}.pid"
}

for spec in \
  "rag:configs/gdpval_rag_gold_20epoch.yaml" \
  "memrl:configs/gdpval_memrl_gold_20epoch.yaml" \
  "vpi:configs/vpi_gdpval_gold_occupation44_20epoch.yaml"; do
  launch_one "$spec"
done
