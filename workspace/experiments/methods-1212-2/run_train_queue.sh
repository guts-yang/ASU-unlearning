#!/usr/bin/env bash
# Dynamic 2-GPU queue for the training stage (TRAIN_SPEC.md). Workers claim jobs atomically with mkdir.
# Usage: bash run_train_queue.sh TRAINROOT GPU_ID
# Skips jobs whose result.json exists; retries a failed job once unless the failure was a non-finite loss/grad.
set -u
ROOT="$1"; GPU="$2"
PY=/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning/bin/python
cd "$(dirname "$0")"
mkdir -p "$ROOT/claims" "$ROOT/logs"
JOBS=()
for seed in 1001 1002 1003; do for arm in asu_c vat_c asu_mv_c retain_only; do JOBS+=("$arm:$seed"); done; done
for seed in 1001 1002 1003; do for arm in asu_2.0 matched_retain_c; do JOBS+=("$arm:$seed"); done; done
for seed in 1001 1002 1003; do JOBS+=("wrong_cluster_c:$seed"); done
for job in "${JOBS[@]}"; do
  arm="${job%%:*}"; seed="${job##*:}"; tag="${arm}_${seed}"
  [ -f "$ROOT/runs/$tag/result.json" ] && continue
  mkdir "$ROOT/claims/$tag" 2>/dev/null || continue
  for attempt in 1 2; do
    CUDA_VISIBLE_DEVICES=$GPU $PY -B train_1212_2.py --root "$ROOT" --arm "$arm" --seed "$seed" > "$ROOT/logs/$tag.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && break
    echo "$(date -u +%FT%TZ) $tag attempt $attempt rc=$rc" >> "$ROOT/logs/failures.log"
    grep -q "non-finite" "$ROOT/logs/$tag.log" && break
    rm -rf "$ROOT/runs/$tag"
  done
  [ -f "$ROOT/runs/$tag/result.json" ] || echo "$(date -u +%FT%TZ) $tag FAILED" >> "$ROOT/logs/failures.log"
done
echo "worker GPU $GPU finished at $(date -u +%FT%TZ)" >> "$ROOT/logs/workers.log"
