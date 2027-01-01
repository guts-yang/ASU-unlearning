#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
cd "$(dirname "$0")/.."
LOG="results/master/master_run.log"
C="601,701,809,907,1009,1103,1201,1307"
for tau in 0.5 1.25; do
  name="M_3B_tau${tau}_real"
  echo "CELL $name START $(date -Is)" >> "$LOG"
  python3 scripts/master_pipeline.py --arm M --arm-pair main --mode real --n-views 5 \
    --tau "$tau" --seeds "$C" --cell "$name" >> "$LOG" 2>&1
  echo "CELL $name DONE $(date -Is)" >> "$LOG"
done
python3 scripts/analyze_master.py > traces/master/analysis_final.txt 2>&1 || true
echo "DOSE_ADDENDUM_DONE $(date -Is)" >> "$LOG"
