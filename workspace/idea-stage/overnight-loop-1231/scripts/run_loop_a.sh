#!/usr/bin/env bash
# Loop A overnight runner: 2 bases x 2 view counts x 12 fresh seeds, GPU0 only.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
cd "$(dirname "$0")/.."
SEEDS="211,307,409,503,601,701,809,907,1009,1103,1201,1307"
LOG="results/loop_a_run.log"
echo "START $(date -Is) seeds=$SEEDS" >> "$LOG"
for base in 3B 0.5B; do
  for nv in 2 5; do
    echo "CELL ${base}_v${nv} START $(date -Is)" >> "$LOG"
    python3 scripts/lm_verify_ablation.py --base "$base" --n-views "$nv" --seeds "$SEEDS" >> "$LOG" 2>&1
    echo "CELL ${base}_v${nv} DONE $(date -Is)" >> "$LOG"
  done
done
python3 scripts/analyze_ablation.py > results/analysis_stdout.txt 2>&1
echo "ALL_DONE $(date -Is)" >> "$LOG"
