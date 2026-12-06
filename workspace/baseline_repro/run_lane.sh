#!/usr/bin/env bash
# 单车道作业执行器：按顺序执行作业清单中的每一行
#
# 用法: run_lane.sh <GPU> <JOBFILE>
#
# JOBFILE 每行一条，字段以 '|' 分隔:
#   TOFU|LOSS|SPLIT                 -> run_tofu_job.sh        （TOFU 表1）
#   BASE|SPLIT|DONOR                -> run_tofu_base.sh       （TOFU Base 行）
#   CONT|LOSS|SPLIT                 -> run_continual_chain.sh （TOFU 持续遗忘）
#   MUSEREF|CORPUS|WHICH            -> run_muse_reference.sh  （MUSE target/retrain 参考）
#   MUSE|CORPUS|TRAINER|RETAIN_LOSS -> run_muse_job.sh        （MUSE 表3）
#
# 特性: 单个作业失败不中断车道；失败记录追加到 $LOGS/failures.log
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

GPU=${1:?GPU}; JOBFILE=${2:?JOBFILE}
assert_gpu "$GPU"
mkdir -p "$LOGS"
FAIL=$LOGS/failures.log

[ -f "$JOBFILE" ] || { echo "FATAL: 作业清单不存在 $JOBFILE" >&2; exit 2; }

while IFS='|' read -r -a F; do
  [ ${#F[@]} -eq 0 ] && continue
  case "${F[0]}" in
    ""|\#*) continue ;;
    TOFU)    bash "$SCRIPTS/run_tofu_job.sh"       "$GPU" "${F[1]}" "${F[2]}" ;;
    BASE)    bash "$SCRIPTS/run_tofu_base.sh"      "$GPU" "${F[1]}" "${F[2]:-GA+GD}" ;;
    CONT)    bash "$SCRIPTS/run_continual_chain.sh" "$GPU" "${F[1]}" "${F[2]}" ;;
    MUSEREF) bash "$SCRIPTS/run_muse_reference.sh" "$GPU" "${F[1]}" "${F[2]}" ;;
    MUSE)    bash "$SCRIPTS/run_muse_job.sh"       "$GPU" "${F[1]}" "${F[2]}" "${F[3]}" ;;
    *) echo "[SKIP] 未知作业类型: ${F[0]}" | tee -a "$FAIL" ;;
  esac
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[FAIL] $(date '+%F %T') gpu$GPU ${F[*]} rc=$rc" | tee -a "$FAIL"
  fi
done < "$JOBFILE"

echo "=== $(date '+%F %T') lane gpu$GPU finished: $JOBFILE ===" | tee -a "$LOGS/scheduler.log"
