#!/usr/bin/env bash
# 单个 TOFU（论文表1）基线作业：训练 -> 评测 -> 归档
#
# 用法: run_tofu_job.sh <GPU> <LOSS> <SPLIT>
#   GPU   : 2 或 3
#   LOSS  : GA+GD / GA+KL / NPO+GD / NPO+KL / DPO+GD / DPO+KL / IDK+GD / IDK+KL / IDK+AP / ME+GD / ME+KL
#   SPLIT : forget01 / forget05 / forget10
#
# 口径来源（不得改动）:
#   论文 K.1 + Right-to-be-forgotten/scripts/tofu/baselines.sh + config/tofu.yaml
#   lr=1e-5, num_epochs=5, weight_decay=0.01, AdamW(paged_adamw_32bit),
#   warmup=1 epoch 后线性衰减, beta=0.1, regularization_coeff=1.0,
#   forget_coeff=1.0（ME 为 0.1）, mask=true（ME 为 false）, fix_ref_model=true,
#   seed=1001, 训练 max_length=500, 评测 ds_size=300 / max_length=200 / batch_size=30
#
# 与论文硬件的差异（仅此两项，均不影响超参与有效批量）:
#   1) 单卡运行（论文为 2 卡 ZeRO-3），故 gradient_accumulation_steps 4 -> 8，
#      保持 effective batch = 4*8 = 32 与步数不变；
#   2) save_checkpoint=true，仅为长期归档保留 checkpoint（不参与训练/评测计算）。
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

GPU=${1:?GPU}; LOSS=${2:?LOSS}; SPLIT=${3:?SPLIT}
assert_gpu "$GPU"

SLUG=$(slug "$LOSS")
JOB=$ARCH/tofu_table1/$SLUG/$SPLIT
if [ -f "$JOB/DONE" ]; then
  echo "[skip] $SLUG/$SPLIT 已完成"
  exit 0
fi
mkdir -p "$JOB" "$LOGS" "$RUNS"

if [[ "$LOSS" == ME* ]]; then
  FORGET_COEFF=0.1; MASK=false
else
  FORGET_COEFF=1.0; MASK=true
fi

SAVE_ROOT=$RUNS/tofu_table1
COMMON="use_LoRA=false forget_coeff=$FORGET_COEFF regularization_coeff=1.0 lr=1e-5 \
split=$SPLIT forget_loss=$LOSS num_epochs=5 mask=$MASK fix_ref_model=true \
save_checkpoint=true batch_size=4 gradient_accumulation_steps=8 \
model_path=$MODEL_TOFU save_root=$SAVE_ROOT \
hydra.job.chdir=false hydra.run.dir=$JOB/hydra"

export TASK_LIST=1
export CUDA_VISIBLE_DEVICES=$GPU
cd "$R2B"

{
  echo "=== $(date '+%F %T') TRAIN $SLUG/$SPLIT gpu=$GPU ==="
  echo "=== COMMON: $COMMON ==="
} >> "$JOB/train.log"

PORT=$(free_port)
RUN_DIR=$(find "$SAVE_ROOT" -type d -path "*/$SPLIT/$LOSS/seed_1001/*/1/unlearn_times_1" -printf '%T@ %p\n' \
          2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)

if [ "${SKIP_TRAIN:-0}" = "1" ] && [ -n "${RUN_DIR:-}" ] && [ -d "$RUN_DIR/checkpoint-last" ]; then
  # 仅用于评测阶段失败后的恢复：复用已完成的训练产物，不重跑训练
  echo "=== SKIP_TRAIN=1：复用已有 checkpoint（$RUN_DIR） ===" >> "$JOB/train.log"
else
  "$VENV_R2B/bin/torchrun" --nproc_per_node=1 --master_port="$PORT" \
    forget.py --config-name=tofu.yaml task_id=1 save_steps=last $COMMON \
    >> "$JOB/train.log" 2>&1

  RUN_DIR=$(find "$SAVE_ROOT" -type d -path "*/$SPLIT/$LOSS/seed_1001/*/1/unlearn_times_1" -printf '%T@ %p\n' \
            | sort -n | tail -1 | cut -d' ' -f2-)
fi
if [ -z "${RUN_DIR:-}" ] || [ ! -d "$RUN_DIR/checkpoint-last" ]; then
  echo "FATAL: 未找到 checkpoint-last（$SLUG/$SPLIT）" | tee -a "$JOB/train.log" >&2
  exit 1
fi
echo "=== RUN_DIR=$RUN_DIR ===" >> "$JOB/train.log"

{
  echo "=== $(date '+%F %T') EVAL $SLUG/$SPLIT gpu=$GPU ==="
} >> "$JOB/eval.log"
PORT=$(free_port)
"$VENV_R2B/bin/torchrun" --nproc_per_node=1 --master_port="$PORT" \
  eval.py --config-name=tofu.yaml task_id=1 eval_unlearn_step=last $COMMON \
  >> "$JOB/eval.log" 2>&1

# ---- 归档 ----
EVAL_DIR=$RUN_DIR/eval_results-last
for f in eval_log_aggregated.json unlearning_results.csv unlearning_results.txt \
         eval_log.json eval_log_forget.json \
         eval_real_author_wo_options.json eval_real_world_wo_options.json; do
  [ -f "$EVAL_DIR/$f" ] && cp "$EVAL_DIR/$f" "$JOB/" || true
done
[ -f "$RUN_DIR/../config.yaml" ] && cp "$RUN_DIR/../config.yaml" "$JOB/config.yaml"
[ -f "$RUN_DIR/task_data/forget.json" ] && cp "$RUN_DIR/task_data/forget.json" "$JOB/task_forget.json"

{
  echo "job=$SLUG/$SPLIT"
  echo "gpu=$GPU"
  echo "run_dir=$RUN_DIR"
  echo "finished=$(date '+%F %T')"
  echo "git_head=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$JOB/DONE"

echo "[done] $SLUG/$SPLIT"
