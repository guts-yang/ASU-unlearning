# Benchmark 论文工作区

本分支整理「整答反事实（response-specified）遗忘评测基准」的研究构想、构造算法与实验记录。
当前定位：**可验证的有限域构造内核 + 可答性/保守评分契约 + 预注册复现纪律案例**；全部产物维持 `NON_CLAIM / DIAGNOSTIC_ONLY`，跨家族验收门 `REVIEW_UNAVAILABLE`。

> 已淘汰 / 已撤回 / 已被覆盖 / 显式推迟 / 已降级 / 已收口的想法，统一归档在 **[idea-stage/ARCHIVE.md](idea-stage/ARCHIVE.md)**。

## 当前活跃方向

| 方向 | 入口 | 状态 |
|---|---|---|
| Phase-4（Arm G + Arm H） | [`idea-stage/aris-loop-0103/`](idea-stage/aris-loop-0103/prereg/PREREG.md) | 运行中，停机 17:30 (+0800) |
| Phase-3（Arm F + N1 收口） | [`idea-stage/aris-loop-0102/MASTER_STATUS.md`](idea-stage/aris-loop-0102/MASTER_STATUS.md) | 已冻结：Arm F `NOT_CONFIRMED`；原 idea 正式收口 |
| Phase-2（Arm D + Arm U） | [`idea-stage/aris-loop-0101/reports/LOOP_ANALYSIS.md`](idea-stage/aris-loop-0101/reports/LOOP_ANALYSIS.md) | 已冻结：Arm D `NOT_CONFIRMED`；Arm U → 负边界 N6 |

## 可交付资产

| 内容 | 入口 |
|---|---|
| 构造内核（H1–H9 fail-closed、`verify_triple()`、`replay_proof()`、`score()`） | [`benchmark-builder-1231/idea-stage/builder.py`](idea-stage/benchmark-builder-1231/idea-stage/builder.py) |
| 单元/回归测试（13/13） | [`benchmark-builder-1231/idea-stage/test_builder.py`](idea-stage/benchmark-builder-1231/idea-stage/test_builder.py) |
| 研究约定与 gate-in/out 矩阵 | [`benchmark-builder-1231/idea-stage/docs/research_contract.md`](idea-stage/benchmark-builder-1231/idea-stage/docs/research_contract.md) |
| 方法介绍（MD / HTML） | [`benchmark-builder-1231/intro/METHOD_INTRO.md`](idea-stage/benchmark-builder-1231/intro/METHOD_INTRO.md) |
| 诚实论文初稿（C1/C2/C3） | [`benchmark-builder-1231/paper/main.md`](idea-stage/benchmark-builder-1231/paper/main.md) |
| 产物清单 | [`benchmark-builder-1231/MANIFEST.md`](idea-stage/benchmark-builder-1231/MANIFEST.md) |
| 通宵闭环（Loop A–D2 + MASTER Arm P/M） | [`overnight-loop-1231/MASTER_STATUS.md`](idea-stage/overnight-loop-1231/MASTER_STATUS.md) |

## 历史候选（只读，已归档至 `idea-stage/archive/`）

| 目录 | 内容 | 归档结论 |
|---|---|---|
| [`candidates-1226/`](idea-stage/archive/candidates-1226/idea-stage/IDEA_REPORT.md) | B0–B9 规范与 `build()` 接口、CPU `pilot.py` | 生成器未落地；外审 gate `BLOCKED` |
| [`candidates-1228/`](idea-stage/archive/candidates-1228/idea-stage/IDEA_REPORT.md) | 提案 A（75.5）/ B（70.5）、9 种子 LM block-2、4 轮评审 | 排序反转未复现，主张撤回；终态 `5.0 / not ready` |
| [`cf-assignment-1226/`](idea-stage/archive/cf-assignment-1226/idea-stage/IDEA_REPORT.md) | 跨题排他 / 来源切换 | 串答双零，无行为收益 |

## 目录约定

每个研究方向放在 `idea-stage/<方向名>/` 下：内部 `prereg/` 存冻结协议与预注册、`scripts/` 存可执行闭环、`results/` 存 append-only 原始行、`traces/` 存逐格报告与运行 trace、`reports/` 存总分析、`audits/` 存审计账本、`MASTER_STATUS.md` 存到期汇总。历史候选沿用 `idea-stage/` + `refine-logs/` + `.aris/` 三段结构，现统一置于 `idea-stage/archive/` 下。无时间戳的文档为当前版本，同名带时间戳文档保留当时快照。

**清理口径**：历史候选三目录已用 `git mv` 归档到 `idea-stage/archive/`（保留历史与重命名记录）；**冻结证据四目录（`aris-loop-0101/`、`aris-loop-0102/`、`overnight-loop-1231/`、`benchmark-builder-1231/`）与运行中的 `aris-loop-0103/` 不移动、不删除**（被后续预注册与运行中脚本以相对路径引用，且每轮冻结清单记录了文件哈希）。冻结 md 内部指向已归档目录的相对链接未批量改写，按 `idea-stage/ARCHIVE.md` §4 的映射表人工换算。

## 复现命令

```sh
# 构造器单测（13/13）
cd workspace/idea-stage/benchmark-builder-1231/idea-stage && PYTHONHASHSEED=0 python3 test_builder.py

# 复算某一轮预注册统计与状态汇总（以 Phase-3 为例）
cd workspace/idea-stage/aris-loop-0102 && python3 scripts/analyze_loop.py && python3 scripts/finalize_status.py

# 历史 CPU 诊断重放（仅标准库；归档后目录深一层，需把 pilot.py 的 root 改为 parents[4] 或先恢复输入）
python3 workspace/idea-stage/archive/candidates-1226/idea-stage/pilot.py | diff -u workspace/idea-stage/archive/candidates-1226/idea-stage/pilot_results.jsonl -
```

本机的 TOFU 数据与 CF3 历史输出仅作本地输入。新工作区如缺少诊断输入且已有原仓库提交 `add8399`，可在对应文件不存在时从该版本取回：

```sh
git restore --source=add8399 --worktree -- workspace/tofu/LICENSE workspace/tofu/forget10.jsonl workspace/experiments/cf3-world/outputs/k3/ledger.jsonl workspace/experiments/cf3-world/outputs/k3/strict_pairs.jsonl
```
