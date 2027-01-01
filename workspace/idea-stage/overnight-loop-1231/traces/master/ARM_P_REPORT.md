# Arm P 报告 · 正向信号深化（NON_CLAIM / SAME_FAMILY_DIAGNOSTIC_ONLY）

- 协议：`prereg/MASTER_PROTOCOL.md` §2 臂 P（门槛冻结于运行前，未放宽）。
- 判据：3B 固定 36 条 init/edit，确认 8 + 全新前沿 8 = 16 种子，`v5_iso − v2_iso` paired delta；`mean≥20pp & 95% CI 下界>0 & 符号≥13/16 & 精确置换 p(H0: δ≤20pp)<0.025`。

## 结果（16 种子合并）
| 指标 | 值 |
|---|---|
| mean delta | **+32.292pp** |
| 95% t-CI | [18.738, 45.846] |
| 符号 | 13/16 |
| 置换 p(δ>0) | 0.000122 |
| **置换 p(H0: δ≤20pp)** | **0.038269（>0.025，未过）** |
| 判定 | **NOT_CONFIRMED**（不放宽门槛、不升级 claim） |

- 前沿 8 种子单独：+31.25pp，CI [6.062, 56.438]，符号 6/8。
- 前沿 lookup 对照（v5 多模板 vs v1×5 等量）：+25.0pp，CI [−4.79, 54.79]，符号 4/8 → 前沿种子上 gap 未与单视图重复清晰分离。
- 辅助（Loop C 反平衡，确认 8 种子）：V5 35.418% vs 全部 10 个二元子集（最优 6.251%，10/10 低于 V5），仅描述性反平衡判据 C1。

## 边界
- 幂等性：`master_pipeline.py` 按 seed 断点续跑（已验证 8/8 SKIP、无重复行）。
- hy4 同家族诊断 `audits/MASTER_P.meta.json` = 9/10 ready（仅认可 NON_CLAIM 记录诚实性）；**跨家族验收门 = REVIEW_UNAVAILABLE，不自我放行**。
- 不得主张：≥20pp 门槛通过、通用视图多样性收益、跨底座泛化、认证基准。
