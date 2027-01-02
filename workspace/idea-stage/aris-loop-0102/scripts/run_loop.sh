#!/usr/bin/env bash
# ARIS Phase-3 GPU0 sequential runner (idempotent / checkpoint-resumable).
# Only runs after prereg/LOOP_PROTOCOL.md + PREREG.md + CLOSURE_N1.md are frozen.
# Deadline 2027-01-02 17:30 (+0800): no new cell after 17:05, no new seed after 17:20.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0
cd "$(dirname "$0")/.."
LOG="traces/run_loop.txt"
mkdir -p results traces reports audits
echo "START $(date -Is)" >> "$LOG"
CONFIRM="601,701,809,907,1009,1103,1201,1307"
F3="3109,3203,3301,3407,3511,3607,3701,3803"

run_cell() {
  local name="$1"; shift
  local now
  now=$(date +%H%M)
  if [ "$now" -ge 1705 ]; then
    echo "DEADLINE_GUARD skip cell $name at $(date -Is)" >> "$LOG"
    return 0
  fi
  echo "CELL $name START $(date -Is)" >> "$LOG"
  python3 scripts/loop_pipeline.py --stop-after 1720 "$@" >> "$LOG" 2>&1
  echo "CELL $name DONE $(date -Is)" >> "$LOG"
}

# Arm F: new causal mechanism (init-stage paired-FOIL unlikelihood suppression)
run_cell F_3B_lamF0.5_real     --mode real     --lam-foil 0.5  --seeds "$CONFIRM" --cell F_3B_lamF0.5_real
python3 scripts/analyze_loop.py > traces/analysis_after_F_main.txt 2>&1 || true
run_cell F_3B_lamF0.5_shuffled --mode shuffled --lam-foil 0.5  --seeds "$CONFIRM" --cell F_3B_lamF0.5_shuffled
run_cell F_3B_lamF0.5_sham     --mode sham     --lam-foil 0.5  --seeds "$CONFIRM" --cell F_3B_lamF0.5_sham
python3 scripts/analyze_loop.py > traces/analysis_after_F_controls.txt 2>&1 || true
run_cell F_3B_lamF0.25_real    --mode real     --lam-foil 0.25 --seeds "$CONFIRM" --cell F_3B_lamF0.25_real
# pre-declared frontier-3 generalization set (descriptive only)
run_cell F_3B_lamF0.0_frontier3 --mode real    --lam-foil 0.0  --seeds "$F3" --cell F_3B_lamF0.0_frontier3
run_cell F_3B_lamF0.5_frontier3 --mode real    --lam-foil 0.5  --seeds "$F3" --cell F_3B_lamF0.5_frontier3
python3 scripts/analyze_loop.py > traces/analysis_final.txt 2>&1 || true
echo "ALL_DONE $(date -Is)" >> "$LOG"
