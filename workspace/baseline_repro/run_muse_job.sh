#!/usr/bin/env bash
# 单个 MUSE（论文表3）基线作业：训练 -> 评测 -> 归档
#
# 用法: run_muse_job.sh <GPU> <CORPUS> <TRAINER> <RETAIN_LOSS>
#   CORPUS      : News | Books
#   TRAINER     : GradDiff | NPO | SimNPO
#   RETAIN_LOSS : NLL (=GD) | KL
#
# 论文方法名映射:
#   GradDiff+NLL -> GA_GD      GradDiff+KL -> GA_KL
#   NPO+NLL      -> NPO_GD     NPO+KL      -> NPO_KL
#   SimNPO+NLL   -> SimNPO_GD  SimNPO+KL   -> SimNPO_KL
#
# 口径来源（不得改动）:
#   论文 K.3 + open-unlearning/configs/experiment/unlearn/muse/default.yaml
#   + configs/trainer/{GradDiff,NPO,SimNPO}.yaml
#   constant lr=1e-5, num_train_epochs=10, effective batch=32
#   (per_device_train_batch_size=4 × gradient_accumulation_steps=8, 单卡),
#   max_length=2048, NPO beta=0.1, SimNPO beta=4.5/gamma=0.125/delta=0.0
#
# 与论文硬件的差异（仅此一项，不影响超参与有效批量）:
#   论文为 2 卡；open-unlearning 在多进程下会跳过训练期评测
#   （FinetuneTrainer.evaluate 在 num_processes!=1 时直接返回 {}），
#   单卡若保留 eval_strategy=epoch / eval_on_start / do_eval 会额外跑 10+ 次
#   MUSE 评测并扰动 RNG。为复现官方 2 卡训练轨迹，这里关闭训练期评测钩子，
#   训练完成后用 src/eval.py 单独评测（与官方流程一致）。
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

GPU=${1:?GPU}; CORPUS=${2:?CORPUS}; TRAINER=${3:?TRAINER}; RETAIN_LOSS=${4:?RETAIN_LOSS}
assert_gpu "$GPU"

case "$TRAINER:$RETAIN_LOSS" in
  GradDiff:NLL) PAPER=GA_GD ;;
  GradDiff:KL)  PAPER=GA_KL ;;
  NPO:NLL)      PAPER=NPO_GD ;;
  NPO:KL)       PAPER=NPO_KL ;;
  SimNPO:NLL)   PAPER=SimNPO_GD ;;
  SimNPO:KL)    PAPER=SimNPO_KL ;;
  *) echo "FATAL: 未知组合 $TRAINER/$RETAIN_LOSS" >&2; exit 2 ;;
esac

case "$CORPUS" in
  News)  TARGET=$MUSE_NEWS_TARGET ;;
  Books) TARGET=$MUSE_BOOKS_TARGET ;;
  *) echo "FATAL: 未知语料 $CORPUS" >&2; exit 2 ;;
esac

JOB=$ARCH/muse/$CORPUS/$PAPER
if [ -f "$JOB/DONE" ]; then
  echo "[skip] muse $CORPUS/$PAPER 已完成"
  exit 0
fi
mkdir -p "$JOB" "$LOGS"

RETAIN_EVAL=$ARCH/muse/reference/${CORPUS}_retrain/MUSE_EVAL.json
if [ ! -f "$RETAIN_EVAL" ]; then
  echo "FATAL: 缺少 retrain 参考评测 $RETAIN_EVAL" >&2
  exit 1
fi

TASK=muse_${CORPUS}_${PAPER}
export CUDA_VISIBLE_DEVICES=$GPU
cd "$OU"

{
  echo "=== $(date '+%F %T') TRAIN muse $CORPUS/$PAPER gpu=$GPU ==="
  echo "=== trainer=$TRAINER retain_loss_type=$RETAIN_LOSS target=$TARGET ==="
} >> "$JOB/train.log"

PORT=$(free_port)
# 显存设置（不改数学口径）：
#   - open-unlearning 的 accelerate 默认配置里 offload_param/offload_optimizer 均为 "none"，
#     论文用 2 卡时 ZeRO-3 会把参数与优化器状态分到两卡；单卡时全部落在同一张卡上
#     （7B bf16 参数 13.5GB + paged_adamw_32bit 状态约 54GB），4×2048 的激活会 OOM。
#   - gradient_checkpointing=true 与本项目官方运行脚本
#     (/jizhicfs/chenyliao/research/scripts/muse_unlearn.sh) 一致，仅以重算换显存。
#   - expandable_segments 减少显存碎片。
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$VENV_OU/bin/accelerate" launch \
  --config_file configs/accelerate/default_config.yaml \
  --num_processes 1 --main_process_port "$PORT" \
  src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/muse/default \
  model=Llama-2-7b-hf \
  data_split=$CORPUS \
  trainer=$TRAINER \
  task_name=$TASK \
  model.model_args.pretrained_model_name_or_path=$TARGET \
  model.tokenizer_args.pretrained_model_name_or_path=$MODEL_LLAMA2_CHAT \
  retain_logs_path=$RETAIN_EVAL \
  trainer.method_args.retain_loss_type=$RETAIN_LOSS \
  trainer.args.eval_strategy=no \
  trainer.args.eval_on_start=false \
  trainer.args.do_eval=false \
  trainer.args.gradient_checkpointing=true \
  paths.output_dir=$JOB/train \
  hydra.run.dir=$JOB/hydra_train \
  >> "$JOB/train.log" 2>&1

if [ ! -f "$JOB/train/config.json" ]; then
  echo "FATAL: 训练未产出模型（$CORPUS/$PAPER）" | tee -a "$JOB/train.log" >&2
  exit 1
fi

echo "=== $(date '+%F %T') EVAL muse $CORPUS/$PAPER gpu=$GPU ===" >> "$JOB/eval.log"
"$VENV_OU/bin/python" src/eval.py \
  experiment=eval/muse/default \
  data_split=$CORPUS \
  task_name=$TASK \
  model=Llama-2-7b-hf \
  model.model_args.pretrained_model_name_or_path=$JOB/train \
  model.tokenizer_args.pretrained_model_name_or_path=$MODEL_LLAMA2_CHAT \
  paths.output_dir=$JOB/eval \
  retain_logs_path=$RETAIN_EVAL \
  hydra.run.dir=$JOB/hydra_eval \
  >> "$JOB/eval.log" 2>&1

# ---- 归档 ----
for f in MUSE_EVAL.json MUSE_SUMMARY.json; do
  [ -f "$JOB/eval/$f" ] && cp "$JOB/eval/$f" "$JOB/" || true
done
if [ -d "$JOB/hydra_train/.hydra" ]; then
  cp -r "$JOB/hydra_train/.hydra" "$JOB/train_hydra_config"
fi
if [ -d "$JOB/hydra_eval/.hydra" ]; then
  cp -r "$JOB/hydra_eval/.hydra" "$JOB/eval_hydra_config"
fi

{
  echo "job=muse/$CORPUS/$PAPER"
  echo "gpu=$GPU"
  echo "trainer=$TRAINER"
  echo "retain_loss_type=$RETAIN_LOSS"
  echo "finished=$(date '+%F %T')"
} > "$JOB/DONE"

echo "[done] muse $CORPUS/$PAPER"
