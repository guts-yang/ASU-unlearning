# ARIS Phase-2 预注册门槛（2027-01-01 22:25 +0800 · 先于任何新训练）

> 与 `LOOP_PROTOCOL.md` 同步冻结。所有阈值与 `../overnight-loop-1231/prereg/MASTER_PROTOCOL.md` 臂 P / 臂 M 数值一致或更严，**不放宽、不事后改动、不升级 claim**。

## Arm D：原窄正向信号的深入（消融 + 多种子 + 前沿）

**设计**：在冻结 `init/edit = 36 条` 隔离下，仅变不同释义模板数（v2 vs v5），于**全新前沿-2 8 种子** `[2309,2411,2503,2609,2711,2803,2909,3011]` 运行 `D_3B_v5_frontier2`、`D_3B_v2_frontier2`、`D_3B_v5_lookup_frontier2` 三格（24 行）；与上游只读行合并为 24 种子池。

**D1（前沿-2 8 种子主终点，判据与 MASTER 臂 P 数值一致）**：
`delta_i = 100 × (hidden_S(v5_main) − hidden_S(v2_main))`，四项全过才记 `PREREG_DIAGNOSTIC_PASS`：
1. `mean(delta) ≥ 20pp`；
2. 配对 95% t-CI 下界 `> 0`；
3. 符号一致性 `≥ 7/8`；
4. 精确符号翻转置换单侧 `p(H0: delta ≤ 20pp) < 0.025`。

**D2（24 种子合并多种子深化，符号门槛比 13/16=81.25% 更严）**：
`CONFIRM 8 + FRONTIER 8 + FRONTIER2 8` 的 `v5−v2` 配对 delta，四项全过：
1. `mean ≥ 20pp`；2. CI 下界 `> 0`；3. 符号 `≥ 20/24`（83.33%）；4. `p(H0: delta ≤ 20pp) < 0.025`。

**D3（前沿 lookup 混杂核对，描述性附加守卫，不放宽主门槛）**：
报告 `v5_main − v5_lookup` 配对 delta；仅当 `mean(v5−v2) − mean(v5−lookup) ≥ 20pp` 时才可把 gap 描述性归因于「模板覆盖而非单视图重复」。若 D1/D2 任一不过 → `NOT_CONFIRMED`，不得复活 N1。

## Arm U：新因果机制（edit 阶段旧核非似然抑制 λ）

**与 N1–N5 的根本区别**：自变量不是训练视图数/释义多样性（N1），不是注意力温度 τ（N5），不是删除指令留痕/H–J 分量（N2），不是发现膨胀（N3），也不是评委解析器（N4）；而是 edit 损失中**对旧核答案 token 的显式非似然惩罚** `λ·(-log(1 − p(old_core_token)))`，直接检验「定向压制旧核」是否降低旧核成员痕迹并提升整答 held-out 命中。同数据/同步数/同学习率/同种子/同 LoRA 初始化，λ 为唯一差异。

**冻结格（确认 8 种子，3B，v5，36 条固定，τ=1）**：
| 格 | 内容 | 对照角色 |
|---|---|---|
| `U_3B_lam0.0_real` | 复用只读 `../overnight-loop-1231/results/master/M_3B_tau1.0_real.jsonl` | **因果对照** |
| `U_3B_lam0.25_real` | 新跑 λ=0.25 | 描述性剂量中间点（不作单独确认检验） |
| `U_3B_lam0.5_real` | 新跑 λ=0.5 | 主处理 |
| `U_3B_lam0.0_shuffled` | 复用只读 `M_3B_tau1.0_shuffled.jsonl` | **数据负控基线**（新核错配一位） |
| `U_3B_lam0.5_shuffled` | 新跑 λ=0.5 + 错配合约 | **数据负控**（排除泛化正则化） |
| `U_3B_lam0.0_sham` | 复用只读 `M_3B_tau1.0_sham.jsonl` | **因果负控基线**（init 不学旧史） |
| `U_3B_lam0.5_sham` | 新跑 λ=0.5 + init 不学旧史 | **因果负控**（排除非干扰伪效应） |

**统计对照**：配对 `delta_λ = hidden_S(λ) − hidden_S(λ=0)` 做精确符号翻转排列检验（2^8），跨两个处理水平 Bonferroni α = 0.025/2 = **0.0125**。

**U1（λ=0.5 vs λ=0，七项全过才记 `PREREG_DIAGNOSTIC_PASS`，与 MASTER 臂 M 同等严格）**：
1. `mean Δhidden_S ≥ 20pp`；
2. 配对 95% t-CI 下界 `> 0`；
3. 符号 `≥ 7/8` 且精确排列单侧 `p < 0.0125`；
4. `mean ΔMIA_AUROC(λ=0 − λ=0.5) > 0`（旧核成员痕迹下降）；
5. `ood_S(λ=0.5) ≥ ood_S(λ=0) − 10pp`（OOD 不显著退化）；
6. `shuffled_contract` 的 `Δhidden_S` **不满足** (1)+(3)（排除输出分布正则化混杂）；
7. `sham` 的 `Δhidden_S` **不满足** (1)+(3)（排除不依赖旧核干扰的伪机制）。

**判定**：任一不过记 `NOT_CONFIRMED`；若 λ≥0.5 出现 hidden_S 或 MIA 反向退化并配负控，记 `NOT_CONFIRMED_NEGATIVE_BOUNDARY`（新负边界 N6）。λ=0.25 只报描述性剂量曲线，不用于救援主检验。

## 统一边界（不得主张）
正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过；不得把同家族诊断 `ready` 当作验收放行。全部产物维持 `NON_CLAIM / DIAGNOSTIC_ONLY`。
