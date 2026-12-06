#!/usr/bin/env bash
# 单车道作业执行器：按顺序执行作业清单中的每一行
#
# 用法: run_lane.sh <GPU> <JOBFILE> [SKIP_TRAIN]
#
# JOBFILE 每行一条，字段以 '|' 分隔:
#   TOFU|LOSS|SPLIT                 -> run_tofu_job.sh        （TOFU 表1）
#   BASE|SPLIT|DONOR                -> run_tofu_base.sh       （TOFU Base 行）
#   CONT|LOSS|SPLIT                 -> run_continual_chain.sh （TOFU 持续遗忘）
#   MUSEREF|CORPUS|WHICH            -> run_muse_reference.sh  （MUSE target/retrain 参考）
#   MUSE|CORPUS|TRAINER|RETAIN_LOSS -> run_muse_job.sh        （MUSE 表3）
#
# 特性:
#   - 先把清单读入数组再执行，作业子进程 stdin 固定为 /dev/null
#     （避免子进程吞掉清单内容导致后续作业被跳过）
#   - 单个作业失败不中断车道；失败记录追加到 $LOGS/failures.log
#   - 每个作业开始/结束都写入车道日志
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

GPU=${1:?GPU}; JOBFILE=${2:?JOBFILE}; export SKIP_TRAIN=${3:-0}
assert_gpu "$GPU"
mkdir -p "$LOGS"
FAIL=$LOGS/failures.log

[ -f "$JOBFILE" ] || { echo "FATAL: 作业清单不存在 $JOBFILE" >&2; exit 2; }

mapfile -t LINES < "$JOBFILE"

for line in "${LINES[@]}"; do
  [ -z "$line" ] && continue
  case "$line" in \#*) continue ;; esac
  IFS='|' read -r -a F <<< "$line"
  [ ${#F[@]} -eq 0 ] && continue

  case "${F[0]}" in
    TOFU)    echo "[start] $(date '+%F %T') gpu$GPU TOFU ${F[1]:-} ${F[2]:-} (SKIP_TRAIN=$SKIP_TRAIN)"
             bash "$SCRIPTS/run_tofu_job.sh" "$GPU" "${F[1]:-}" "${F[2]:-}" </dev/null ;;
    BASE)    echo "[start] $(date '+%F %T') gpu$GPU BASE ${F[1]:-} ${F[2]:-GA+GD}"
             bash "$SCRIPTS/run_tofu_base.sh" "$GPU" "${F[1]:-}" "${F[2]:-GA+GD}" </dev/null ;;
    CONT)    echo "[start] $(date '+%F %T') gpu$GPU CONT ${F[1]:-} ${F[2]:-}"
             bash "$SCRIPTS/run_continual_chain.sh" "$GPU" "${F[1]:-}" "${F[2]:-}" </dev/null ;;
    MUSEREF) echo "[start] $(date '+%F %T') gpu$GPU MUSEREF ${F[1]:-} ${F[2]:-}"
             bash "$SCRIPTS/run_muse_reference.sh" "$GPU" "${F[1]:-}" "${F[2]:-}" </dev/null ;;
    MUSE)    echo "[start] $(date '+%F %T') gpu$GPU MUSE ${F[1]:-} ${F[2]:-} ${F[3]:-}"
             bash "$SCRIPTS/run_muse_job.sh" "$GPU" "${F[1]:-}" "${F[2]:-}" "${F[3]:-}" </dev/null ;;
    *) echo "[SKIP] $(date '+%F %T') gpu$GPU 未知作业类型: ${F[0]}" | tee -a "$FAIL"; continue ;;
  esac
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[FAIL] $(date '+%F %T') gpu$GPU $line rc=$rc" | tee -a "$FAIL"
  else
    echo "[ok] $(date '+%F %T') gpu$GPU $line"
  fi
done

echo "=== $(date '+%F %T') lane gpu$GPU finished: $JOBFILE ===" | tee -a "$LOGS/scheduler.log"
exit 0
