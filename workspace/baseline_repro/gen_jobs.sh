#!/usr/bin/env bash
# 生成各批次作业清单（确定性，可重复执行）
set -euo pipefail
D="$(dirname "$(readlink -f "$0")")/jobs"
mkdir -p "$D"

# ---------- B1 阶段1：每个 split 的 GA+GD（兼作 smoke 与 Base 行 task_data 供体） ----------
cat > "$D/b1_donors_gpu2.txt" <<'EOF'
TOFU|GA+GD|forget01
TOFU|GA+GD|forget10
EOF
cat > "$D/b1_donors_gpu3.txt" <<'EOF'
TOFU|GA+GD|forget05
EOF

# ---------- B1 阶段2：Base 行（论文表1 Base） ----------
cat > "$D/b1_base_gpu2.txt" <<'EOF'
BASE|forget01|GA+GD
BASE|forget10|GA+GD
EOF
cat > "$D/b1_base_gpu3.txt" <<'EOF'
BASE|forget05|GA+GD
EOF

# ---------- B1 阶段3：其余 10 方法 × 3 划分 ----------
# 方法顺序严格取自官方 scripts/tofu/baselines.sh
methods=(NPO+GD IDK+GD DPO+GD GA+KL NPO+KL IDK+KL DPO+KL IDK+AP ME+GD ME+KL)
splits=(forget01 forget05 forget10)
: > "$D/b1_rest_gpu2.txt"
: > "$D/b1_rest_gpu3.txt"
i=0
for m in "${methods[@]}"; do
  for s in "${splits[@]}"; do
    if (( i % 2 == 0 )); then
      echo "TOFU|$m|$s" >> "$D/b1_rest_gpu2.txt"
    else
      echo "TOFU|$m|$s" >> "$D/b1_rest_gpu3.txt"
    fi
    i=$((i+1))
  done
done

# ---------- MUSE 参考评测（retrain 必须先于同语料 target） ----------
cat > "$D/muse_refs_gpu2.txt" <<'EOF'
MUSEREF|News|retrain
MUSEREF|News|target
EOF
cat > "$D/muse_refs_gpu3.txt" <<'EOF'
MUSEREF|Books|retrain
MUSEREF|Books|target
EOF

# ---------- MUSE 表3：6 方法 × 2 语料 ----------
: > "$D/muse_gpu2.txt"
: > "$D/muse_gpu3.txt"
i=0
for c in News Books; do
  for spec in "GradDiff|NLL" "GradDiff|KL" "NPO|NLL" "NPO|KL" "SimNPO|NLL" "SimNPO|KL"; do
    t=${spec%%|*}; r=${spec##*|}
    if (( i % 2 == 0 )); then
      echo "MUSE|$c|$t|$r" >> "$D/muse_gpu2.txt"
    else
      echo "MUSE|$c|$t|$r" >> "$D/muse_gpu3.txt"
    fi
    i=$((i+1))
  done
done

# ---------- TOFU 持续遗忘：6 方法 × 3 设置（每条为一条串行链） ----------
: > "$D/continual_gpu2.txt"
: > "$D/continual_gpu3.txt"
i=0
for s in forget01 forget05 forget10; do
  for m in GA+GD NPO+GD IDK+GD DPO+GD IDK+AP ME+GD; do
    if (( i % 2 == 0 )); then
      echo "CONT|$m|$s" >> "$D/continual_gpu2.txt"
    else
      echo "CONT|$m|$s" >> "$D/continual_gpu3.txt"
    fi
    i=$((i+1))
  done
done

echo "=== 作业清单 ==="
wc -l "$D"/*.txt
