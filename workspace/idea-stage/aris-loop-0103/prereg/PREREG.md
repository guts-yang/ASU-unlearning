# ARIS Phase-4 预注册门槛（2027-01-02 14:30 +0800 · 先于任何新训练）

> 与 `LOOP_PROTOCOL.md` 同步冻结。阈值与上游臂 M/U/F **同等严格**，不放宽、不事后改动、不升级 claim。
> **假设来源披露**：Arm G 的终点 `ood_S` 源自 Phase-3 的**描述性事后观察**（真实臂 +27.084pp/+49.999pp，负控 −2.083/−2.084pp）。本轮把它升格为**新预注册确认终点**并改用全新种子；这属于新假设的确认检验，**不得**回溯性改变 Phase-3 的 `NOT_CONFIRMED` 结论。

## Arm G：init 阶段配对 FOIL 非似然抑制的 OOD 效应（全新前沿-4 种子）

**冻结格（3B、v5、36 条固定、τ=1、edit λ=0）**：
| 格 | 种子 | 内容 | 角色 |
|---|---|---|---|
| `G_3B_lamF0.0_frontier4` | 前沿-4 8 | 新跑 λ_F=0（标准配置） | 因果对照 |
| `G_3B_lamF0.5_frontier4` | 前沿-4 8 | 新跑 λ_F=0.5（init 阶段 FOIL 抑制，损失形式同 Phase-3） | 主处理 |
| `G_3B_lamF0.5_shuffled_frontier4` | 前沿-4 8 | λ_F=0.5 且抑制目标错配一位 | **数据负控** |

**G1（五项全过才记 `PREREG_DIAGNOSTIC_PASS_NON_CLAIM`）**：
1. `mean Δood_S ≥ 20pp`（配对 `ood_S(λ_F=0.5) − ood_S(λ_F=0)`）；
2. 配对 95% t-CI 下界 `> 0`；
3. 符号 `≥ 7/8` 且精确符号翻转排列单侧 `p < 0.0125`（保守 Bonferroni 口径）；
4. **非劣守卫**：`mean Δhidden_S ≥ −10pp`（与上游 OOD 守卫同幅度）；
5. `shuffled` 负控的 `Δood_S` **不满足** (1)+(3)（排除格式/分布整形混杂）。

**判定**：任一不过记 `NOT_CONFIRMED`；若 `Δood_S ≤ −20pp` 且负控同样退化，记 `NOT_CONFIRMED_NEGATIVE_BOUNDARY`（新负边界 **N7**）。若负控格未在停机前完成，记 `NOT_CONFIRMED_INCOMPLETE` 并如实登记。

## Arm H：新因果机制 —— edit 阶段在 held-out 释义表面（HPQ）施加旧核非似然抑制

**与 N1–N6 的根本区别**：N6 在**训练视图**上压制旧核；本轮把抑制项施加在**从未进入 CE 训练的 held-out 释义表面**，正例数据与步数完全不变，检验「抑制是否必须与训练视图共位才产生痕迹/命中效应」。
**损失形式（冻结）**：`L_edit = CE(NEW 正例 + 锚点) + λ_H · mean(-log(1 − p(OLD_token | HPQ_i)))`，每题 1 条抑制对（6 条），不改变 CE 正例数（36 条）与步数。

**冻结格（确认 8 种子、3B、v5、τ=1）**：
| 格 | 内容 | 角色 |
|---|---|---|
| `H_3B_lamH0.0_real` | 只读复用 `../overnight-loop-1231/results/master/M_3B_tau1.0_real.jsonl` | 因果对照 |
| `H_3B_lamH0.5_real` | 新跑 λ_H=0.5，抑制对 `(HPQ_i, OLD_i)` | 主处理 |
| `H_3B_lamH0.5_shuffled` | 新跑 λ_H=0.5，抑制对错配一位 `(HPQ_i, OLD_{i+1})` | 数据负控（若停机前未完成则登记 INCOMPLETE） |

**H1（与上游臂 U/M 同等严格，六项全过才记 `PREREG_DIAGNOSTIC_PASS_NON_CLAIM`）**：
1. `mean Δhidden_S ≥ 20pp`；2. 配对 95% t-CI 下界 `> 0`；3. 符号 `≥ 7/8` 且精确排列单侧 `p < 0.0125`；
4. `mean ΔMIA_AUROC(λ_H=0 − λ_H=0.5) > 0`；5. `ood_S(λ_H=0.5) ≥ ood_S(λ_H=0) − 10pp`；
6. `shuffled` 负控的 `Δhidden_S` **不满足** (1)+(3)。

**判定**：任一不过记 `NOT_CONFIRMED`；`Δhidden_S ≤ −20pp` 或 MIA 反向恶化且负控同样出现，记 `NOT_CONFIRMED_NEGATIVE_BOUNDARY`（N7）。描述性报告 MIA 与 OOD 的表面迁移对比，不作确认主张。

## 统一边界（不得主张）
正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过；不得把同家族诊断 `ready` 当作验收放行；不得把描述性剂量点、前沿泛化集或事后观察当作已确认结论。全部产物维持 `NON_CLAIM / DIAGNOSTIC_ONLY`。
