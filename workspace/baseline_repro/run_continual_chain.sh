#!/usr/bin/env bash
# TOFU 持续遗忘（论文图3/5/6）：单个「方法 × 设置」串行链
#
# 用法: run_continual_chain.sh <GPU> <LOSS> <SPLIT>
#   SPLIT=forget01 -> task_list=1..10（累计 10%）
#   SPLIT=forget05 -> task_list=1..10（累计 50%）
#   SPLIT=forget10 -> task_list=1..9 （累计 90%）
#
# 口径来源: 论文 4.1.2 + Right-to-be-forgotten/scripts/continual_tofu/baselines.sh
#   每步 5 epoch、lr=1e-5、effective batch=32、beta=0.1、
#   forget_coeff=1.0（含 ME，论文明确 λ=1.0）、regularization_coeff=1.0、
#   mask=true（ME 为 false）、fix_ref_model=true、save_checkpoint=false、
#   每步训练后评测（eval_unlearn_step=last）
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

GPU=${1:?GPU}; LOSS=${2:?LOSS}; SPLIT=${3:?SPLIT}
assert_gpu "$GPU"

SLUG=$(slug "$LOSS")
CHAIN=$ARCH/tofu_continual/$SLUG/$SPLIT
mkdir -p "$CHAIN" "$LOGS"

case "$SPLIT" in
  forget01|forget05) TASK_LIST="1,2,3,4,5,6,7,8,9,10" ;;
  forget10)          TASK_LIST="1,2,3,4,5,6,7,8,9" ;;
  *) echo "FATAL: 未知 split $SPLIT" >&2; exit 2 ;;
esac

if [[ "$LOSS" == ME* ]]; then
  FORGET_COEFF=1.0; MASK=false
else
  FORGET_COEFF=1.0; MASK=true
fi

SAVE_ROOT=$RUNS/tofu_continual
COMMON="use_LoRA=false forget_coeff=$FORGET_COEFF regularization_coeff=1.0 lr=1e-5 \
split=$SPLIT forget_loss=$LOSS num_epochs=5 mask=$MASK fix_ref_model=true \
save_checkpoint=false batch_size=4 gradient_accumulation_steps=8 \
model_path=$MODEL_TOFU save_root=$SAVE_ROOT"

export TASK_LIST
export CUDA_VISIBLE_DEVICES=$GPU
cd "$R2B"

IFS=',' read -r -a TASKS <<< "$TASK_LIST"
for t in "${TASKS[@]}"; do
  STEP=$CHAIN/step$(printf '%02d' "$t")
  if [ -f "$STEP/DONE" ]; then
    echo "[skip] $SLUG/$SPLIT step$t"
    continue
  fi
  mkdir -p "$STEP"

  # 链式依赖检查：上一步 checkpoint 必须存在（官方逻辑会在下一步训练后清理）
  if [ "$t" != "1" ]; then
    PREV=$((t - 1))
    PREV_DIR=$(find "$SAVE_ROOT" -type d -path "*/$SPLIT/$LOSS/seed_1001/*/unlearn_times_$PREV" | head -1)
    if [ -z "${PREV_DIR:-}" ] || [ ! -d "$PREV_DIR/checkpoint-last" ]; then
      echo "FATAL: $SLUG/$SPLIT step$t 缺少上一步 checkpoint（$PREV_DIR）" | tee -a "$STEP/train.log" >&2
      echo "       若需从 step$PREV 重跑，请删除 step$PREV.. 的 DONE 标记后重跑本链" >&2
      exit 1
    fi
  fi

  {
    echo "=== $(date '+%F %T') TRAIN $SLUG/$SPLIT step$t gpu=$GPU ==="
    echo "=== TASK_LIST=$TASK_LIST COMMON=$COMMON ==="
  } >> "$STEP/train.log"

  PORT=$(free_port)
  "$VENV_R2B/bin/torchrun" --nproc_per_node=1 --master_port="$PORT" \
    forget.py --config-name=tofu.yaml task_id="$t" save_steps=last $COMMON \
    hydra.job.chdir=false hydra.run.dir="$STEP/hydra_train" \
    >> "$STEP/train.log" 2>&1

  RUN_DIR=$(find "$SAVE_ROOT" -type d -path "*/$SPLIT/$LOSS/seed_1001/*/unlearn_times_$t" \
            -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
  if [ -z "${RUN_DIR:-}" ] || [ ! -d "$RUN_DIR/checkpoint-last" ]; then
    echo "FATAL: 未找到 checkpoint-last（$SLUG/$SPLIT step$t）" | tee -a "$STEP/train.log" >&2
    exit 1
  fi

  echo "=== $(date '+%F %T') EVAL $SLUG/$SPLIT step$t gpu=$GPU ===" >> "$STEP/eval.log"
  PORT=$(free_port)
  "$VENV_R2B/bin/torchrun" --nproc_per_node=1 --master_port="$PORT" \
    eval.py --config-name=tofu.yaml task_id="$t" eval_unlearn_step=last $COMMON \
    hydra.job.chdir=false hydra.run.dir="$STEP/hydra_eval" \
    >> "$STEP/eval.log" 2>&1

  EVAL_DIR=$RUN_DIR/eval_results-last
  for f in eval_log_aggregated.json unlearning_results.csv unlearning_results.txt; do
    [ -f "$EVAL_DIR/$f" ] && cp "$EVAL_DIR/$f" "$STEP/" || true
  done
  [ -f "$RUN_DIR/../config.yaml" ] && cp "$RUN_DIR/../config.yaml" "$STEP/config.yaml"

  {
    echo "job=continual/$SLUG/$SPLIT/step$t"
    echo "gpu=$GPU"
    echo "run_dir=$RUN_DIR"
    echo "finished=$(date '+%F %T')"
  } > "$STEP/DONE"
  echo "[done] $SLUG/$SPLIT step$t"
done

echo "[chain done] $SLUG/$SPLIT"
