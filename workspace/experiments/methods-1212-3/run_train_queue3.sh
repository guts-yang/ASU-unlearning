#!/usr/bin/env bash
# Dynamic 2-GPU queue for the 1212-3 training stage (TRAIN_SPEC.md section 4 priority order). mkdir-claimed jobs.
# Usage: bash run_train_queue3.sh ROOT GPU_ID
# Job strings: train:ARM:SEED | reeval:ARM:SEED.  Skips jobs whose output exists; retries a failed job once (never after a non-finite loss).
set -u
ROOT="$1"; GPU="$2"
PY=/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python
cd "$(dirname "$0")"
mkdir -p "$ROOT/claims" "$ROOT/logs"
JOBS=()
for seed in 1001 1002 1003; do JOBS+=("train:dpnl_d2:$seed" "train:dpnl_d2_eos:$seed"); done
for seed in 1001 1002 1003; do JOBS+=("reeval:asu_c:$seed" "reeval:asu_2.0:$seed"); done
for seed in 1001 1002 1003; do JOBS+=("reeval:retain_only:$seed"); done
for seed in 1001 1002 1003; do JOBS+=("train:dprl_d2:$seed" "train:da_d2:$seed"); done
JOBS+=("train:dpnl_d2_mr:1001" "train:dpnl_d2_wc:1001")
for job in "${JOBS[@]}"; do
  mode="${job%%:*}"; rest="${job#*:}"; arm="${rest%%:*}"; seed="${rest##*:}"; tag="${arm}_${seed}"
  if [ "$mode" = "train" ]; then done_f="$ROOT/runs/$tag/result.json"; flag=""; else done_f="$ROOT/gen2_old/$tag.json"; flag="--reeval"; fi
  [ -f "$done_f" ] && continue
  mkdir "$ROOT/claims/$mode-$tag" 2>/dev/null || continue
  for attempt in 1 2; do
    CUDA_VISIBLE_DEVICES=$GPU $PY -B train_1212_3.py --root "$ROOT" --arm "$arm" --seed "$seed" $flag > "$ROOT/logs/$mode-$tag.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && break
    echo "$(date -u +%FT%TZ) $mode-$tag attempt $attempt rc=$rc" >> "$ROOT/logs/failures.log"
    grep -q "non-finite" "$ROOT/logs/$mode-$tag.log" && break
    [ "$mode" = "train" ] && rm -rf "$ROOT/runs/$tag"
  done
  [ -f "$done_f" ] || echo "$(date -u +%FT%TZ) $mode-$tag FAILED" >> "$ROOT/logs/failures.log"
done
echo "worker GPU $GPU finished at $(date -u +%FT%TZ)" >> "$ROOT/logs/workers.log"
