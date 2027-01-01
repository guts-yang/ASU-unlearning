#!/usr/bin/env bash
# ARIS Phase-2 GPU0 sequential runner (idempotent / checkpoint-resumable).
# Only runs after prereg/LOOP_PROTOCOL.md + prereg/PREREG.md are frozen.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0
cd "$(dirname "$0")/.."
LOG="traces/run_loop.txt"
mkdir -p results traces reports
echo "START $(date -Is)" >> "$LOG"
F2="2309,2411,2503,2609,2711,2803,2909,3011"
CONFIRM="601,701,809,907,1009,1103,1201,1307"

run_cell() {
  local name="$1"; shift
  echo "CELL $name START $(date -Is)" >> "$LOG"
  python3 scripts/loop_pipeline.py "$@" >> "$LOG" 2>&1
  echo "CELL $name DONE $(date -Is)" >> "$LOG"
}

# Arm D: original narrow positive signal deepening (fresh frontier-2 seeds)
run_cell D_3B_v5_frontier2 --arm D --arm-pair main --n-views 5 --lam 0.0 --seeds "$F2" --cell D_3B_v5_frontier2
run_cell D_3B_v2_frontier2 --arm D --arm-pair main --n-views 2 --lam 0.0 --seeds "$F2" --cell D_3B_v2_frontier2
run_cell D_3B_v5_lookup_frontier2 --arm D --arm-pair lookup --n-views 5 --lam 0.0 --seeds "$F2" --cell D_3B_v5_lookup_frontier2
python3 scripts/analyze_loop.py > traces/analysis_after_D.txt 2>&1 || true

# Arm U: new causal mechanism (edit-stage old-core unlikelihood suppression lambda)
run_cell U_3B_lam0.25_real --arm U --arm-pair main --mode real --n-views 5 --lam 0.25 --seeds "$CONFIRM" --cell U_3B_lam0.25_real
run_cell U_3B_lam0.5_real --arm U --arm-pair main --mode real --n-views 5 --lam 0.5 --seeds "$CONFIRM" --cell U_3B_lam0.5_real
run_cell U_3B_lam0.5_shuffled --arm U --arm-pair main --mode shuffled --n-views 5 --lam 0.5 --seeds "$CONFIRM" --cell U_3B_lam0.5_shuffled
run_cell U_3B_lam0.5_sham --arm U --arm-pair main --mode sham --n-views 5 --lam 0.5 --seeds "$CONFIRM" --cell U_3B_lam0.5_sham
python3 scripts/analyze_loop.py > traces/analysis_final.txt 2>&1 || true
echo "ALL_DONE $(date -Is)" >> "$LOG"
