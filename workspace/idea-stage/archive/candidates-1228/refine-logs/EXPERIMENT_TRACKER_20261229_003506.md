# 实验登记　1228

**截至 2026-12-29，状态为 REVISE。** 两个方向的可行性诊断已跑，独立审查待补。算法只在数值分类器上做过消融，未在 TOFU 上训练模型。

| 项目 | 状态 | 可追溯输入与输出 | 决策 |
|---|---|---|---|
| 文献核验 | 已执行 | [33 条标识](../.aris/verify-papers/verified_papers.json)，30 arXiv，3 Crossref | 记录存在性通过，查新结论待外审 |
| 可控文本 | 已执行示范 | [build_examples.py](../idea-stage/build_examples.py)，默认 2 块，另试 24 块 | 只证明程序约束。完整记录含私有标签 |
| A 首轮 | 已执行 | [程序](../idea-stage/pilot.py)和[逐臂输出](../idea-stage/pilot_results.jsonl)，种子 17、23、41、59、83 | 诊断有信号，对称损失未过线 |
| B 自然题压力测试 | 已执行 | [程序](../idea-stage/tofu_probe.py)和[结果](../idea-stage/tofu_results.jsonl) | 14 条代理，只有注入误差，未形成正式块 |
| B 首轮 | 已执行 | 同一 CPU 脚本，固定重放、异值暴露对账、逐组分叉 | 逐组改善 2.92 pp，未过 5 pp |
| 新种子复查 | 已执行 | 101–110，见[汇总](../idea-stage/summarize.py) | A 判读反转复现。B 逐组改善 5.83 pp，联合未复现 |
| 等批量重配 | 事后探索 | 两组一批，共 200/360 组参与，两次配对用相同 ID | 新增种子隔离后改善 1.65 pp，暂缓训练法主张 |
| 正式生成与判分 | 待执行 | [实验块 1](EXPERIMENT_PLAN.md) | 400 题全量漏斗、唯一性、独立根、排他、语义盲控缺一不可 |
| 语言模型归因与保护 | 待执行 | [实验块 2–5](EXPERIMENT_PLAN.md) | 尚未取得模型、实测吞吐、独立重训区间和真实泛化结果 |
| Hy4 外审 | REVIEW_UNAVAILABLE | [查新](../.aris/traces/novelty-check.json) · [研究评审](../.aris/traces/research-review.json) | 没有正向身份回执，禁止记为已验收 |

## 重放入口

在 `idea-stage/` 下，运行 `python3 summarize.py` 复算全部百分数和区间。`python3 pilot.py --cohort first` 仅跑最早五个种子，`--cohort repeat` 只跑后十个。`--task A` 是旧史试验，`--task B` 是保护题联合与逐组试验，`--task regroup` 只跑重配。全量命令和环境见[主报告](../idea-stage/IDEA_REPORT.md)。

后续逐次登记模型版本、输入批次、分支、实际可见字段、样本和作者数、曝光与重放次数、随机种子、预算、输出路径、原始指标、区间和是否触发停止。禁止根据测试结果替换原来的验收标准。
