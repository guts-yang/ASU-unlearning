#!/usr/bin/env bash
# 双车道批处理调度器（GPU2 / GPU3）
#
# 用法: run_batches.sh <PHASE>
#   PHASE = b1_donors | b1_base | b1_rest | muse_refs | muse | continual
#
# 每个 PHASE 对应 jobs/<phase>_gpu2.txt 与 jobs/<phase>_gpu3.txt，
# 两条车道并行执行、互不干扰；作业级 DONE 标记保证断点续跑。
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"

PHASE=${1:?PHASE}
J2=$SCRIPTS/jobs/${PHASE}_gpu2.txt
J3=$SCRIPTS/jobs/${PHASE}_gpu3.txt
[ -f "$J2" ] || { echo "FATAL: 缺少 $J2（先运行 gen_jobs.sh）" >&2; exit 2; }
[ -f "$J3" ] || { echo "FATAL: 缺少 $J3（先运行 gen_jobs.sh）" >&2; exit 2; }

mkdir -p "$LOGS"
echo "=== $(date '+%F %T') PHASE $PHASE start ===" | tee -a "$LOGS/scheduler.log"

bash "$SCRIPTS/run_lane.sh" 2 "$J2" > "$LOGS/lane2_${PHASE}.log" 2>&1 &
P2=$!
bash "$SCRIPTS/run_lane.sh" 3 "$J3" > "$LOGS/lane3_${PHASE}.log" 2>&1 &
P3=$!

wait "$P2" || echo "[WARN] lane2 退出码非 0" | tee -a "$LOGS/scheduler.log"
wait "$P3" || echo "[WARN] lane3 退出码非 0" | tee -a "$LOGS/scheduler.log"

echo "=== $(date '+%F %T') PHASE $PHASE finished ===" | tee -a "$LOGS/scheduler.log"
