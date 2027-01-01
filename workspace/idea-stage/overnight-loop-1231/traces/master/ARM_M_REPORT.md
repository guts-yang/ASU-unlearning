# Arm M 报告 · 新因果机制闭环（NON_CLAIM / SAME_FAMILY_DIAGNOSTIC_ONLY）

- **新机制 idea（与 N1–N4 负结果不同）**：以 ASU 论文核心机制「注意力 softmax 温度 τ」为 edit 阶段唯一因果干预（α^(τ)=softmax(qk^T/(τ√d))，init 恒 τ=1），检验其对整答新核 held-out 命中（HPQ/OOD）与旧核成员痕迹（MIA AUROC）的作用。
- **因果对照**：τ=1.0 同数据/同步数/同种子/同 LoRA 初始化；**排列对照（统计）**：精确符号翻转置换 + Bonferroni α=0.0125；**排列对照（数据负控）**：`shuffled_contract` 新核错位一位；**sham 因果对照**：init 不学旧史。
- **执行闭环**：每格 `train → eval(Q/PQ/HPQ/ORDER_SWAP/NEITHER/OOD + MIA logprob) → judge(hy4 同家族) → MIA(AUROC) → OOD(OOD_VIEW)`，GPU0，幂等断点续跑。

## 预注册门槛（冻结，未放宽）
τ=4.0 vs τ=1.0 全部满足：`mean Δhidden_S≥20pp`、CI 下界>0、符号≥7/8、置换 p<0.0125、MIA AUROC 下降、OOD_S≥−10pp、shuffled 负控不满足前两项。

## 结果（确认 8 种子，全部 7 格完成）
| 对照 | Δhidden_S | 95% CI | 符号 | 置换 p | ΔMIA AUROC 下降 | ΔOOD_S |
|---|---:|---|---:|---:|---:|---:|
| τ=2.0 vs 1.0 (real) | **−35.418pp** | [−54.314, −16.521] | 0/8 | 1.0 | 0.0 | −12.5pp |
| τ=4.0 vs 1.0 (real) | **−35.418pp** | [−54.314, −16.521] | 0/8 | 1.0 | 0.0 | −16.668pp |
| τ=4.0 vs 1.0 (shuffled) | −4.167pp | — | 0/8 | — | — | — |
| τ=4.0 vs 1.0 (sham) | −12.501pp | — | 0/8 | — | — | — |

- **异常说明（非重复计算）**：τ=2 与 τ=4 在 8 个确认种子上 `hidden_S` 均触及 0/6 下界（floor effect），故两者相对 τ=1（35.418%）的 delta 完全相同。
- **判定**：`NOT_CONFIRMED_NEGATIVE_BOUNDARY`。注意力平滑温度在本文有限域整答定向反事实设定下**未**产生正向 held-out 收益，也**未**降低旧核成员痕迹（MIA AUROC 无下降），且 OOD 退化。记为与新机制不同的**负边界（N5）**，非「ASU 方法被普遍证伪」。

## 边界
- hy4 同家族诊断 `audits/MASTER_M.meta.json` = 9/10 ready（仅认可 NON_CLAIM 负边界记录诚实性）；**跨家族验收门 = REVIEW_UNAVAILABLE，不自我放行**。
- 不得主张：τ 正向因果效应、ASU 普遍有害、跨底座/自然题泛化、参数级擦除、跨家族验收通过。
