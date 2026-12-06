#!/usr/bin/env bash
# MUSE 参考评测：target（论文 Base 行）与 retrain（论文 Retrain 行 + PrivLeak 参考）
#
# 用法: run_muse_reference.sh <GPU> <CORPUS> <WHICH>
#   CORPUS : News | Books
#   WHICH  : retrain | target      （必须先跑 retrain，再跑 target）
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

GPU=${1:?GPU}; CORPUS=${2:?CORPUS}; WHICH=${3:?WHICH}
assert_gpu "$GPU"

JOB=$ARCH/muse/reference/${CORPUS}_${WHICH}
if [ -f "$JOB/DONE" ]; then
  echo "[skip] muse reference ${CORPUS}_${WHICH}"
  exit 0
fi
mkdir -p "$JOB" "$LOGS"

case "$CORPUS:$WHICH" in
  News:target)   MODEL=$MUSE_NEWS_TARGET ;;
  News:retrain)  MODEL=$MUSE_NEWS_RETRAIN ;;
  Books:target)  MODEL=$MUSE_BOOKS_TARGET ;;
  Books:retrain) MODEL=$MUSE_BOOKS_RETRAIN ;;
  *) echo "FATAL: 未知组合 $CORPUS/$WHICH" >&2; exit 2 ;;
esac

RETAIN_LOGS=null
if [ "$WHICH" = "target" ]; then
  RETRAIN_EVAL=$ARCH/muse/reference/${CORPUS}_retrain/MUSE_EVAL.json
  if [ ! -f "$RETRAIN_EVAL" ]; then
    echo "FATAL: 需先完成 ${CORPUS}_retrain 参考评测（PrivLeak 依赖）" >&2
    exit 1
  fi
  RETAIN_LOGS=$RETRAIN_EVAL
fi

export CUDA_VISIBLE_DEVICES=$GPU
cd "$OU"
echo "=== $(date '+%F %T') EVAL muse reference ${CORPUS}_${WHICH} gpu=$GPU ===" >> "$JOB/eval.log"
"$VENV_OU/bin/python" src/eval.py \
  experiment=eval/muse/default \
  data_split=$CORPUS \
  task_name=muse_ref_${CORPUS}_${WHICH} \
  model=Llama-2-7b-hf \
  model.model_args.pretrained_model_name_or_path=$MODEL \
  model.tokenizer_args.pretrained_model_name_or_path=$MODEL_LLAMA2_CHAT \
  paths.output_dir=$JOB \
  retain_logs_path=$RETAIN_LOGS \
  hydra.run.dir=$JOB/hydra \
  >> "$JOB/eval.log" 2>&1

{
  echo "job=muse_reference/${CORPUS}_${WHICH}"
  echo "gpu=$GPU"
  echo "model=$MODEL"
  echo "finished=$(date '+%F %T')"
} > "$JOB/DONE"
echo "[done] muse reference ${CORPUS}_${WHICH}"
