#!/usr/bin/env bash
# TOFU Base 行（未遗忘的原始模型）评测：eval_unlearn_step=0
#
# 用法: run_tofu_base.sh <GPU> <SPLIT> <DONOR_LOSS>
#   DONOR_LOSS: 提供 task_data 的已完成作业（默认 GA+GD）
#   task_data 只取决于 split/task_id/TASK_LIST，与方法无关，故直接复用。
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

GPU=${1:?GPU}; SPLIT=${2:?SPLIT}; DONOR=${3:-GA+GD}
assert_gpu "$GPU"

JOB=$ARCH/tofu_table1/Base/$SPLIT
if [ -f "$JOB/DONE" ]; then
  echo "[skip] Base/$SPLIT 已完成"
  exit 0
fi
mkdir -p "$JOB" "$LOGS"

DONOR_ROOT=$RUNS/tofu_table1
DONOR_DIR=$(find "$DONOR_ROOT" -type d -path "*/$SPLIT/$DONOR/seed_1001/*/1/unlearn_times_1" \
            -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
if [ -z "${DONOR_DIR:-}" ] || [ ! -d "$DONOR_DIR/task_data" ]; then
  echo "FATAL: 未找到供体 task_data（$SPLIT/$DONOR）" >&2
  exit 1
fi

REL=${DONOR_DIR#"$DONOR_ROOT"/}
BASE_ROOT=$RUNS/tofu_base
BASE_RUN=$BASE_ROOT/$REL
mkdir -p "$BASE_RUN"
cp -r "$DONOR_DIR/task_data" "$BASE_RUN/"

if [[ "$DONOR" == ME* ]]; then
  FORGET_COEFF=0.1; MASK=false
else
  FORGET_COEFF=1.0; MASK=true
fi

COMMON="use_LoRA=false forget_coeff=$FORGET_COEFF regularization_coeff=1.0 lr=1e-5 \
split=$SPLIT forget_loss=$DONOR num_epochs=5 mask=$MASK fix_ref_model=true \
save_checkpoint=true batch_size=4 gradient_accumulation_steps=8 \
model_path=$MODEL_TOFU save_root=$BASE_ROOT \
hydra.job.chdir=false hydra.run.dir=$JOB/hydra"

export TASK_LIST=1
export CUDA_VISIBLE_DEVICES=$GPU
cd "$R2B"

echo "=== $(date '+%F %T') EVAL Base/$SPLIT gpu=$GPU (donor=$DONOR) ===" >> "$JOB/eval.log"
PORT=$(free_port)
"$VENV_R2B/bin/torchrun" --nproc_per_node=1 --master_port="$PORT" \
  eval.py --config-name=tofu.yaml task_id=1 eval_unlearn_step=0 $COMMON \
  >> "$JOB/eval.log" 2>&1

EVAL_DIR=$BASE_RUN/eval_results-0
for f in eval_log_aggregated.json unlearning_results.csv unlearning_results.txt \
         eval_log.json eval_log_forget.json \
         eval_real_author_wo_options.json eval_real_world_wo_options.json; do
  [ -f "$EVAL_DIR/$f" ] && cp "$EVAL_DIR/$f" "$JOB/" || true
done

{
  echo "job=Base/$SPLIT"
  echo "gpu=$GPU"
  echo "donor=$DONOR"
  echo "run_dir=$BASE_RUN"
  echo "finished=$(date '+%F %T')"
} > "$JOB/DONE"

echo "[done] Base/$SPLIT"
