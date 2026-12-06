#!/usr/bin/env bash
# 复现进度巡检：一次看清两条车道、已完成作业、当前作业进度、失败清单与 GPU 占用
#
# 用法: bash status.sh
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"
# env.sh 会开启 -e；巡检脚本需要容忍 find 未命中目录等非致命错误
set +e

echo "===== $(date '+%F %T') 复现进度巡检 ====="

echo
echo "--- 编排与车道 ---"
pgrep -af "[p]hase_after_donors|[r]un_lane.sh|[r]un_batches.sh" 2>/dev/null \
  | sed 's|.*baseline_repro/||' | cut -c1-90 || echo "(无运行中的编排/车道)"

echo
echo "--- 归档完成度（DONE 计数） ---"
for grp in "tofu_table1:TOFU 表1" "tofu_continual:TOFU 持续遗忘" "muse:MUSE"; do
  d=${grp%%:*}; name=${grp##*:}
  n=$(find "$ARCH/$d" -name DONE 2>/dev/null | wc -l)
  echo "$name: $n 个 DONE"
done
echo "  其中 TOFU 表1 细分："
for m in "$ARCH"/tofu_table1/*/; do
  [ -d "$m" ] || continue
  name=$(basename "$m")
  [ "$name" = "Base" ] && continue
  done_cnt=$(find "$m" -maxdepth 2 -name DONE 2>/dev/null | wc -l)
  printf "    %-12s %s/3\n" "$name" "$done_cnt"
done
echo "  MUSE 细分："
for c in News Books; do
  n=$(find "$ARCH/muse/$c" -maxdepth 2 -name DONE 2>/dev/null | wc -l)
  r=$(find "$ARCH/muse/reference" -maxdepth 2 -path "*${c}_*" -name DONE 2>/dev/null | wc -l)
  printf "    %-6s 基线 %s/6  参考 %s/2\n" "$c" "$n" "$r"
done

echo
echo "--- 当前作业进度（最新训练/评测日志） ---"
latest=$(find "$ARCH" -name "train.log" -newermt "-3 hours" 2>/dev/null | xargs -r ls -t 2>/dev/null | head -3)
for f in $latest; do
  rel=${f#$ARCH/}
  prog=$(grep -oE "[0-9]+/[0-9]+ \[[0-9:]+<[0-9:?]+" "$f" 2>/dev/null | tail -1)
  echo "  $rel  ${prog:-（初始化中）}"
done

echo
echo "--- 失败清单（最近 10 条） ---"
if [ -s "$LOGS/failures.log" ]; then
  tail -10 "$LOGS/failures.log"
else
  echo "  （无）"
fi

echo
echo "--- GPU ---"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader

echo
echo "--- 汇总清单 ---"
if [ -f "$ARCH/REPRODUCTION_CHECKLIST.md" ]; then
  echo "  $ARCH/REPRODUCTION_CHECKLIST.md  （重新生成: python3 collect_metrics.py）"
  grep -c "^| " "$ARCH/REPRODUCTION_CHECKLIST.md" | sed 's/^/  表格行数: /'
else
  echo "  （尚未生成）"
fi
echo "===== 巡检结束 ====="
