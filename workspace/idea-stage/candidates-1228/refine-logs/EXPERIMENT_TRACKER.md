# 实验登记　1228

**截至 2026-12-31，状态为 REVISE / NEGATIVE。** 两个方向的可行性诊断已跑；实验块 2 已在 Qwen2.5-0.5B-Instruct（GPU0、rank-8 LoRA）完成 9 种子三通宵轮验证并经 Hy4 三轮审计（均 3/10, not ready），核心排序反转主张撤回，仅保留校准有效的负结果。独立查新仍未取得回执，未跑 TOFU 正式新题库或跨架构复现。

| 项目 | 状态 | 可追溯输入与输出 | 决策 |
|---|---|---|---|
| 文献核验 | 已执行 | [33 条标识](../.aris/verify-papers/verified_papers.json)，30 arXiv，3 Crossref | 记录存在性通过，查新结论待外审 |
| 可控文本 | 已执行示范 | [build_examples.py](../idea-stage/build_examples.py)，默认 2 块，另试 24 块 | 只证明程序约束。完整记录含私有标签 |
| A 首轮 | 已执行 | [程序](../idea-stage/pilot.py)和[逐臂输出](../idea-stage/pilot_results.jsonl)，种子 17、23、41、59、83 | 诊断有信号，对称损失未过线 |
| B 自然题压力测试 | 已执行 | [程序](../idea-stage/tofu_probe.py)和[结果](../idea-stage/tofu_results.jsonl) | 14 条代理，只有注入误差，未形成正式块 |
| B 首轮 | 已执行 | 同一 CPU 脚本，固定重放、异值暴露对账、逐组分叉 | 逐组改善 2.92 pp，未过 5 pp |
| 新种子复查 | 已执行 | 101–110，见[汇总](../idea-stage/summarize.py) | A 判读反转复现。B 逐组改善 5.83 pp，联合未复现 |
| A 判据核验 | 已执行 | [核验脚本](../idea-stage/verify_a.py) 与[落地判据](FINAL_PROPOSAL.md#7已核实的先导设计与判据落地) | 结构核验与诊断信号 PASS；训练收益 FAIL，撤回对称校准损失的算法优越性表述 |
| 等批量重配 | 事后探索 | 两组一批，共 200/360 组参与，两次配对用相同 ID | 新增种子隔离后改善 1.65 pp，暂缓训练法主张 |
| 语言模型实验块 2（A 主线） | 已执行，负结果 | [LM_BLOCK2_REPORT.md](LM_BLOCK2_REPORT.md) 与 [lm_block2_evidence/](lm_block2_evidence/)（9 种子 387 行、3 份 Hy4 裁决） | 校准有效（双史 old_hit 100%、clean direct 100%、效用匹配），但排序反转区间含 0、`hidden=0`，撤回核心行为主张，保留合成诊断负结果 |
| Hy4 自动审计循环 | 已完成 3 轮 | `lm_block2_evidence/R1_RAW.md`–`R3_RAW.md`、`AUTO_REVIEW.md`、`REVIEW_STATE.json` | 3/10 → 3/10 → 3/10，均 not ready，未触发正门槛；R4 种子用尽干净停机 |
| 正式生成与判分 | 待执行 | [实验块 1](EXPERIMENT_PLAN.md) | 400 题全量漏斗、唯一性、独立根、排他、语义盲控缺一不可 |
| 语言模型块 3–5（迁移/保护/裁判） | 待执行 | [实验块 2–5](EXPERIMENT_PLAN.md) | 尚无 order-swap/都不对/等效带、跨架构复现与 TOFU 自然题库 |
| Hy4 独立查新/外审回执 | REVIEW_UNAVAILABLE | [查新](../.aris/traces/novelty-check.json) · [研究评审](../.aris/traces/research-review.json) | 批次 1228 原始阶段无正向身份回执，禁止记为已验收；通宵循环中的 Hy4 仅作审计，不等于独立查新通过 |

## 重放入口

GPU 实验块 2 的命令与 9 种子统计见 [LM_BLOCK2_REPORT.md §6](LM_BLOCK2_REPORT.md#6复跑)；脚本与原始行在 [lm_block2_evidence/](lm_block2_evidence/)。

在 `idea-stage/` 下，运行 `python3 summarize.py` 复算全部百分数和区间。`python3 pilot.py --cohort first` 仅跑最早五个种子，`--cohort repeat` 只跑后十个。`--task A` 是旧史试验，`--task B` 是保护题联合与逐组试验，`--task regroup` 只跑重配。全量命令和环境见[主报告](../idea-stage/IDEA_REPORT.md)。

后续逐次登记模型版本、输入批次、分支、实际可见字段、样本和作者数、曝光与重放次数、随机种子、预算、输出路径、原始指标、区间和是否触发停止。禁止根据测试结果替换原来的验收标准。
