#!/usr/bin/env bash
set -euo pipefail

ROOT="/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2"
DATA="/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/benchmarks/gdpval/openai-gdpval"
PY="/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/healthbench-vpi/bin/python"
MANIFEST="$ROOT/configs/routing/gdpval_gold_occupation44.jsonl"
REPORT="$ROOT/results/gdpval/deployment_preflight.json"

cd /tmp
"$PY" "$ROOT/run/preflight_gdpval.py" \
  --dataset-root "$DATA" \
  --routing-manifest "$MANIFEST" \
  --report "$REPORT"
