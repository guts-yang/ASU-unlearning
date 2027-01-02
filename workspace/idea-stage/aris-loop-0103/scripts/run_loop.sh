#!/usr/bin/env bash
# ARIS Phase-4 GPU0 sequential runner (idempotent / checkpoint-resumable).
# Hard deadline 17:30 (+0800); guard stops launching new cells at 17:05.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0
cd "$(dirname "$0")/.."
LOG="traces/run_loop.txt"
mkdir -p results traces reports
echo "START $(date -Is)" >> "$LOG"
F4="3907,4001,4111,4201,4309,4409,4513,4603"
CONFIRM="601,701,809,907,1009,1103,1201,1307"

run_cell() {
  local name="$1"; shift
  local now; now=$(date +%H%M)
  if [ "$now" -ge 1705 ]; then
    echo "DEADLINE_GUARD skip $name at $(date -Is)" >> "$LOG"; return 0
  fi
  echo "CELL $name START $(date -Is)" >> "$LOG"
  python3 scripts/loop_pipeline.py "$@" >> "$LOG" 2>&1
  echo "CELL $name DONE $(date -Is)" >> "$LOG"
}

# Arm G: fresh frontier-4 confirmation of the Phase-3 descriptive OOD hypothesis
run_cell G_3B_lamF0.0_frontier4 --arm G --mode real --lam-foil 0.0 --seeds "$F4" --cell G_3B_lamF0.0_frontier4
run_cell G_3B_lamF0.5_frontier4 --arm G --mode real --lam-foil 0.5 --seeds "$F4" --cell G_3B_lamF0.5_frontier4
# Arm H: new causal mechanism (edit-stage suppression on held-out HPQ surface)
run_cell H_3B_lamH0.5_real --arm H --mode real --lam-hpq 0.5 --seeds "$CONFIRM" --cell H_3B_lamH0.5_real
python3 scripts/analyze_loop.py > traces/analysis_after_main.txt 2>&1 || true
# negative controls (same seeds)
run_cell G_3B_lamF0.5_shuffled_frontier4 --arm G --mode shuffled --lam-foil 0.5 --seeds "$F4" --cell G_3B_lamF0.5_shuffled_frontier4
run_cell H_3B_lamH0.5_shuffled --arm H --mode shuffled --lam-hpq 0.5 --seeds "$CONFIRM" --cell H_3B_lamH0.5_shuffled
python3 scripts/analyze_loop.py > traces/analysis_final.txt 2>&1 || true
echo "ALL_DONE $(date -Is)" >> "$LOG"
