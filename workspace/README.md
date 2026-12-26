# Benchmark 论文工作区

本分支用于整理机器遗忘评测基准的研究构想、算法方案与实验记录。当前选题是固定原始问题、整体生成反事实答案，并检验跨题排他约束能否减少串答。

## 当前研究

建议先读 [完整方案 A–E 与两周 MVP](idea-stage/candidates-1226/refine-logs/FINAL_PROPOSAL.md)，也可以打开 [HTML 阅读版](idea-stage/candidates-1226/refine-logs/FINAL_PROPOSAL.html)。

| 内容 | 入口 |
|---|---|
| 选题与文献 | [审稿报告](idea-stage/candidates-1226/idea-stage/IDEA_REPORT.md) · [HTML 阅读版](idea-stage/candidates-1226/idea-stage/IDEA_REPORT.html) |
| 研究范围 | [研究约定与最低证据](idea-stage/candidates-1226/idea-stage/docs/research_contract.md) |
| 实验 | [执行计划](idea-stage/candidates-1226/refine-logs/EXPERIMENT_PLAN.md) · [进度登记](idea-stage/candidates-1226/refine-logs/EXPERIMENT_TRACKER.md) |
| 数据诊断 | [脚本](idea-stage/candidates-1226/idea-stage/pilot.py) · [已记录结果](idea-stage/candidates-1226/idea-stage/pilot_results.jsonl) |
| 过程记录 | [论文核验](idea-stage/candidates-1226/.aris/verify-papers/verified_papers.json) · [审查状态](idea-stage/candidates-1226/.aris/runs/whole-answer-20261226.json) |

已完成旧数据诊断。新生成器与模型训练尚未运行，独立查新和审稿回执尚缺。方案中的验收线是拟议实验标准。

## 目录约定

每个研究方向放在 `idea-stage/<方向名>/` 下。其内部的 `idea-stage/` 保存选题报告、研究约定与先导诊断，`refine-logs/` 保存方案、实验计划与进度，`.aris/` 保留核验记录。无时间戳的文档为当前版本，同名带时间戳文档保留当时的快照。

## 重放数据诊断

在仓库根目录运行以下命令。脚本只使用 Python 标准库。

```sh
python3 workspace/idea-stage/candidates-1226/idea-stage/pilot.py | diff -u workspace/idea-stage/candidates-1226/idea-stage/pilot_results.jsonl -
```

本机的 TOFU 数据与 CF3 历史输出仅作本地输入。新工作区如缺少诊断输入且已有原仓库提交 `add8399`，可在对应文件不存在时从该版本取回。

```sh
git restore --source=add8399 --worktree -- workspace/tofu/LICENSE workspace/tofu/forget10.jsonl workspace/experiments/cf3-world/outputs/k3/ledger.jsonl workspace/experiments/cf3-world/outputs/k3/strict_pairs.jsonl
```
