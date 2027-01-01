#!/usr/bin/env bash
# MASTER GPU0 sequential runner (idempotent / checkpoint-resumable).
# Runs only after Loop C produced COUNTERBALANCE_ANALYSIS.json.
# Deadline guard: stops launching new cells at 19:25 (+0800).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
cd "$(dirname "$0")/.."
LOG="results/master/master_run.log"
mkdir -p results/master traces/master
echo "START $(date -Is)" >> "$LOG"
FRONTIER="1409,1511,1607,1709,1811,1907,2003,2111"
CONFIRM="601,701,809,907,1009,1103,1201,1307"

run_cell() {
  local cell_name="$1"
  shift
  local now
  now=$(date +%H%M)
  if [ "$now" -ge 1925 ]; then
    echo "DEADLINE_GUARD skip $cell_name at $(date -Is)" >> "$LOG"
    return 0
  fi
  echo "CELL $cell_name START $(date -Is)" >> "$LOG"
  python3 scripts/master_pipeline.py "$@" >> "$LOG" 2>&1
  echo "CELL $cell_name DONE $(date -Is)" >> "$LOG"
}

# Arm P: deepening of the narrow positive signal on 8 fresh frontier seeds
run_cell P_3B_v5_frontier   --arm P --arm-pair main   --n-views 5 --tau 1.0 --seeds "$FRONTIER" --cell P_3B_v5_frontier
run_cell P_3B_v2_frontier   --arm P --arm-pair main   --n-views 2 --tau 1.0 --seeds "$FRONTIER" --cell P_3B_v2_frontier
run_cell P_3B_v5_lookup_frontier --arm P --arm-pair lookup --n-views 5 --tau 1.0 --seeds "$FRONTIER" --cell P_3B_v5_lookup_frontier
python3 scripts/analyze_master.py > traces/master/analysis_after_P.txt 2>&1 || true

# Arm M: new causal mechanism (ASU attention smoothing temperature tau)
run_cell M_3B_tau1.0_real   --arm M --arm-pair main --mode real      --n-views 5 --tau 1.0 --seeds "$CONFIRM" --cell M_3B_tau1.0_real
run_cell M_3B_tau2.0_real   --arm M --arm-pair main --mode real      --n-views 5 --tau 2.0 --seeds "$CONFIRM" --cell M_3B_tau2.0_real
run_cell M_3B_tau4.0_real   --arm M --arm-pair main --mode real      --n-views 5 --tau 4.0 --seeds "$CONFIRM" --cell M_3B_tau4.0_real
run_cell M_3B_tau1.0_shuffled --arm M --arm-pair main --mode shuffled --n-views 5 --tau 1.0 --seeds "$CONFIRM" --cell M_3B_tau1.0_shuffled
run_cell M_3B_tau4.0_shuffled --arm M --arm-pair main --mode shuffled --n-views 5 --tau 4.0 --seeds "$CONFIRM" --cell M_3B_tau4.0_shuffled
run_cell M_3B_tau1.0_sham   --arm M --arm-pair main --mode sham      --n-views 5 --tau 1.0 --seeds "$CONFIRM" --cell M_3B_tau1.0_sham
run_cell M_3B_tau4.0_sham   --arm M --arm-pair main --mode sham      --n-views 5 --tau 4.0 --seeds "$CONFIRM" --cell M_3B_tau4.0_sham
python3 scripts/analyze_master.py > traces/master/analysis_after_M.txt 2>&1 || true
echo "ALL_DONE $(date -Is)" >> "$LOG"
