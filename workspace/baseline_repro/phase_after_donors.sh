#!/usr/bin/env bash
# 供体阶段结束后的后续编排：
#   1) GPU2 补跑 Base forget10（donor=GA+GD，训练已完成）
#   2) GPU2 跑 B1 其余 30 个 TOFU 作业；GPU3 跑全部 MUSE（4 个参考评测 + 12 个基线）
#   3) 两者结束后进入 TOFU 持续遗忘（18 条链，双车道）
#
# 注意：本脚本不修改任何正在运行的脚本；只在两条车道都空闲后启动。
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"
mkdir -p "$LOGS"

echo "=== $(date '+%F %T') phase_after_donors start ===" | tee -a "$LOGS/scheduler.log"

# 1) Base forget10
bash "$SCRIPTS/run_lane.sh" 2 "$SCRIPTS/jobs/b1_base_only10.txt" 0 \
  > "$LOGS/lane2_base10.log" 2>&1

# 2) B1 其余作业（GPU2） 与 MUSE（GPU3）并行
bash "$SCRIPTS/run_lane.sh" 2 "$SCRIPTS/jobs/b1_rest_all.txt" 0 \
  > "$LOGS/lane2_b1_rest.log" 2>&1 &
P2=$!
bash "$SCRIPTS/run_lane.sh" 3 "$SCRIPTS/jobs/muse_all.txt" 0 \
  > "$LOGS/lane3_muse.log" 2>&1 &
P3=$!
wait "$P2" "$P3"

# 3) 持续遗忘
echo "=== $(date '+%F %T') 进入持续遗忘阶段 ===" | tee -a "$LOGS/scheduler.log"
bash "$SCRIPTS/run_lane.sh" 2 "$SCRIPTS/jobs/continual_gpu2.txt" 0 \
  > "$LOGS/lane2_continual.log" 2>&1 &
C2=$!
bash "$SCRIPTS/run_lane.sh" 3 "$SCRIPTS/jobs/continual_gpu3.txt" 0 \
  > "$LOGS/lane3_continual.log" 2>&1 &
C3=$!
wait "$C2" "$C3"

echo "=== $(date '+%F %T') phase_after_donors finished ===" | tee -a "$LOGS/scheduler.log"
