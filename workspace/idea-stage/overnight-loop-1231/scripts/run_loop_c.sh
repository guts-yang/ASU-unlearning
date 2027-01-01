#!/usr/bin/env bash
# Loop C overnight runner: all 10 two-template subsets x 8 confirm seeds, GPU0 only.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
cd "$(dirname "$0")/.."
SEEDS="601,701,809,907,1009,1103,1201,1307"
LOG="results/loop_c_run.log"
echo "START $(date -Is) seeds=$SEEDS" >> "$LOG"
for pair in "1,2" "1,3" "1,4" "1,5" "2,3" "2,4" "2,5" "3,4" "3,5" "4,5"; do
  tag="${pair/,/}"
  echo "PAIR v${tag} START $(date -Is)" >> "$LOG"
  python3 scripts/lm_verify_counterbalance.py --pair "$pair" --seeds "$SEEDS" >> "$LOG" 2>&1
  echo "PAIR v${tag} DONE $(date -Is)" >> "$LOG"
done
python3 scripts/analyze_counterbalance.py > results/counterbalance_stdout.txt 2>&1
echo "ALL_DONE $(date -Is)" >> "$LOG"
