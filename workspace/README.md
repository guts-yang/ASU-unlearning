# Benchmark 论文工作区

本分支整理「整答反事实（response-specified）遗忘评测基准」的研究构想、构造算法与实验记录。
当前定位：**可验证的有限域构造内核 + 可答性/保守评分契约 + 预注册复现纪律案例**；全部产物维持 `NON_CLAIM / DIAGNOSTIC_ONLY`，跨家族验收门 `REVIEW_UNAVAILABLE`。

> 已淘汰 / 已撤回 / 已被覆盖 / 显式推迟 / 已降级 / 已收口的想法，统一归档在 **[idea-stage/ARCHIVE.md](idea-stage/ARCHIVE.md)**。

## 当前活跃方向

| 方向 | 入口 | 状态 |
|---|---|---|
| **TOFU 兼容构造（v1.3）** | [`idea-stage/tofu-compat-0102/reports/BUILD_V1.md`](idea-stage/tofu-compat-0102/reports/BUILD_V1.md) | 构造器已跑通、14/14 测试通过；**产出仅 5/400 条 EVAL 三元组**，瓶颈见下方「TOFU 方向当前问题」 |
| Phase-4（Arm G + Arm H） | [`idea-stage/aris-loop-0103/`](idea-stage/aris-loop-0103/prereg/PREREG.md) | 已完成（16:18 `ALL_DONE`），合成域 |
| Phase-3（Arm F + N1 收口） | [`idea-stage/aris-loop-0102/MASTER_STATUS.md`](idea-stage/aris-loop-0102/MASTER_STATUS.md) | 已冻结：Arm F `NOT_CONFIRMED`；原 idea 正式收口 |
| Phase-2（Arm D + Arm U） | [`idea-stage/aris-loop-0101/reports/LOOP_ANALYSIS.md`](idea-stage/aris-loop-0101/reports/LOOP_ANALYSIS.md) | 已冻结：Arm D `NOT_CONFIRMED`；Arm U → 负边界 N6 |

## TOFU 方向当前问题（必须先解决，否则不可用于评测）

数据源：`/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU/`（原始 locuslab/TOFU，JSONL，已核验条数与 sha256）。
口径：**relocate**（作者级一致改写）+ 题干冻结 + `retain90`/`world_facts`/`real_authors` 零改写。

| 问题 | 实测 | 后果 |
|---|---|---|
| **旧核抽取器召回不足（第一瓶颈）** | `NO_OLD_CORE=267/400` | 多数题抽不出类型化旧核，产出被压到 5 条；且抽取器**未经人工抽检**，所有计数仅为量级 |
| 前提锁定 | `PREMISE_LOCKED=164` | 旧值出现在同作者题干中，题干冻结下不可改写，只能拒收 |
| 值池耗尽 | `POOL_EXHAUSTED=16` | 职业池（19）已用尽，需扩充职业/奖项/机构/出生地/人物池 |
| 闭包不完整 | `CLOSURE_INCOMPLETE=13` | 抽取器漏掉同作者其他题对同一事实的断言，改写会留下不一致（门已正确拦截） |
| 不可约不足 | `IRREDUCIBILITY_FAIL=27` | 只有 1 处可改值，不满足「整答不可约（≥2 处独立改动）」 |
| 改写方式 | 字符串替换 | 仅用于可行性试算；正式版需句级重写 + 类型一致性与自然度校验 |

已验证不变量：题干字节未改、新值与 TOFU 全语料不相交且不在该作者题干中、前提锁定值从不改写、保护集字节 sha256 不变、同种子 manifest sha256 可复现（`cea761288ddd5386…`）、14/14 回归测试通过。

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
