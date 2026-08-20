#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/public/haoting/memrl2"
PY="/mnt/public/haoting/venvs/healthbench-baselines/bin/python"
MODE="${1:?usage: $0 scores_only|scores_reflection}"

case "$MODE" in
  scores_only)
    CONFIG="$ROOT/configs/rag_healthbench_hard_scores_only_deepseek_actor_gpt41_judge_qwenembed_seed42.local.yaml"
    RUN_NAME="healthbench_hard_rag_scores_only_deepseek_v4_flash_gpt41_judge_seed42_qwenembed"
    ;;
  scores_reflection)
    CONFIG="$ROOT/configs/rag_healthbench_hard_scores_reflection_deepseek_actor_gpt41_judge_qwenembed_seed42.local.yaml"
    RUN_NAME="healthbench_hard_rag_scores_reflection_deepseek_v4_flash_gpt41_judge_seed42_qwenembed"
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac

RUN_DIR="$ROOT/results/healthbench/$RUN_NAME"
LOG_DIR="$ROOT/logs/healthbench_launch"
PID_FILE="$LOG_DIR/rag_${MODE}_20epoch.pid"
OUT="$LOG_DIR/rag_${MODE}_20epoch.log"

mkdir -p "$LOG_DIR" "$RUN_DIR"
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "already running pid=$(cat "$PID_FILE")"
  exit 0
fi
if [[ -e "$RUN_DIR/epoch_metrics.jsonl" || -d "$RUN_DIR/checkpoints/epoch_1" ]]; then
  echo "refusing non-empty formal result directory: $RUN_DIR" >&2
  exit 1
fi

cd "$ROOT"
nohup "$PY" run/run_healthbench_rag.py --config "$CONFIG" >"$OUT" 2>&1 &
echo $! >"$PID_FILE"
echo "started mode=$MODE pid=$(cat "$PID_FILE") log=$OUT"
