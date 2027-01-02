# ARIS 想法归档与项目结构说明（ARCHIVE）

> 用途：把**已淘汰 / 已撤回 / 已被覆盖 / 显式推迟 / 已降级 / 已收口**的想法一次性归档，并说明当前目录结构与清理口径。
> 状态口径：全部记录维持 `NON_CLAIM / DIAGNOSTIC_ONLY`；hy4/hunyuan 仅 `SAME_FAMILY_DIAGNOSTIC`；跨家族验收门 `REVIEW_UNAVAILABLE`。
> 生成时间：2027-01-02（+0800）。所有判定均给出可核查路径与数字；**未删除、未移动任何证据文件**（理由见 §4）。

---

## 1　归档总表

### A. 已撤回 / 已淘汰的行为主张（有反证，不得复活为结论）

| # | 想法 | 来源 | 判定与证据 | 复活条件 |
|---|---|---|---|---|
| A1 | 训练视图多样性 → held-out 泛化**普遍**正向收益（N1） | `archive/candidates-1226` → `benchmark-builder-1231` → `overnight-loop-1231` → `aris-loop-0101` | 预注册 9 种子 `main hidden_S=33.33%`（需 ≥50%）、`delta=25.93pp` CI `[−2.1,53.9]`、符号 6/9；Loop A 3B `+33.33pp` 但严格 `p(H0:δ≤20pp)=0.0664>0.025`；0.5B 符号 6/8 且 `lookup` +29.17pp；Arm P 16 种子 `+32.292pp`、`p(H0:δ≤20pp)=0.038269>0.025`；Phase-2 全新前沿-2 `+12.5pp`、符号 3/8、`p=0.859` | 需**全新预注册**、≥2 模型族 × ≥2 视图数、样本量按 `sd` 反推、门槛不放宽；两轮全新种子已失败 → 已正式收口（见 E1） |
| A2 | push / write 排序反转（同一新答下旧史与删除指令分离） | `archive/candidates-1228` 提案 A | CPU 先导有信号（write 旧选率 71.09–75.00%），但 9 种子 Qwen2.5-0.5B block-2 未复现；`review-stage/REVIEW_STATE.json` 终态 `5.0 / not ready`、`MAX_ROUNDS=4` | 需在真实 LM 上以预注册终点复现，且效用匹配（`push` 盲保留低 9.861pp 曾被审计指出） |
| A3 | 跨题排他分配降低串答 | `archive/cf-assignment-1226` 顺位 1–2 | 共享仓库对 48/4560→0/4560，但两臂探针串答均 `0/48`（双零），注入 12 个串答全检出、36 个其他错误零误报 → **检测不到基率，无行为收益** | 需先证明串答基率非零（功效足够），再谈降低 |
| A4 | LM 级删除指令留痕 / H–J 分量分离（N2） | `benchmark-builder-1231` P1/P2 | 3B LM 3 种子：P1 `sham_single j_pick=50.0%`（无留痕）、P2 `D_H/D_J` 近零且符号不一致 | 仅在 CPU 分类器上成立；若要主张 LM 级，需重新设计探针与预注册 |
| A5 | 「发现膨胀」是可推广的方法学定律（N3） | `benchmark-builder-1231` §4.4 → `overnight-loop-1231` H_B | 跨配置复现失败：3B 探索−确认 `−27.08pp`（方向相反）、0.5B `+8.33pp`（<20pp） | 需 ≥2 底座 × ≥2 视图数均满足「探索−确认 ≥20pp 且方向一致」 |
| A6 | edit 阶段注意力平滑温度 τ 带来正向 held-out 收益或降低旧核痕迹（N5） | `overnight-loop-1231` Arm M | τ=2/4 相对 τ=1 均 `−35.418pp`（符号 0/8、置换 p=1.0、floor 0/6）；MIA AUROC 恒 1.0；OOD `−12.5/−16.668pp`；`shuffled` −4.167pp、`sham` −12.501pp | 需换机制位置或换指标；不得声称「ASU 被普遍证伪」 |
| A7 | edit 阶段压制**同一旧核**可同时降痕迹与保命中（N6） | `aris-loop-0101` Arm U | λ=0.5：`Δhidden_S=−31.25pp`（CI `[−50.147,−12.353]`、符号 0/8、p=1.0）；MIA AUROC 1.0→0.0243，但**同样下降出现在 `shuffled`（0.969）与 `sham`（0.913）** → 痕迹下降不具机制特异性 | 需证明 MIA 下降对真实旧核特异；或改为与训练表面共位的对照设计 |
| A8 | init 阶段压制**等频配对旧史 FOIL** 提升 held-out 严格命中（N7 候选） | `aris-loop-0102` Arm F | `Δhidden_S=+6.249pp`（CI `[−26.162,38.659]`、符号 3/8、置换 p=0.40625）；MIA 下降 0.0；负控 `shuffled` +4.166pp、`sham` +8.333pp（量级相近 → 无特异性）；前沿-3 `+12.5pp`、5/8 | 需更大样本量与特异性更强的对照；主终点已判 `NOT_CONFIRMED` |
| A9 | 「0.5B `hidden=0` 是结构性而非容量」 | `benchmark-builder-1231` C2 早期表述 | 被 `0.5B×v5 hidden_S=44.44%` 直接证伪 | 不复活；C2 已降级为可答性/保守评分契约（D2） |
| A10 | 「δ≥20pp 已统计确立」「符号 7/8 在 α=0.025 下显著」 | `overnight-loop-1231` R1 审计后 | `p(H0:δ≤20pp)=0.0664>0.025`；符号精确单侧 `p=0.0352>0.025` | 只能通过新预注册与更大样本确立 |

### B. 已被既有工作覆盖，不单独立项

| # | 想法 | 覆盖者 / 处置 | 证据 |
|---|---|---|---|
| B1 | 逐题替代答 + DPO | AltPO（COLING 2025）→ 降为基线 | `archive/candidates-1228/idea-stage/IDEA_REPORT.md` 其余八个想法表 |
| B2 | 整份画像一致重写 | LOKA（ACL 2026）、CFT-NoConf → 生成基线 | 同上 |
| B3 | 只加同答案保留题 | FaithUn、UNLamb → 作为 B 必须胜过的静态对照 | 同上 |
| B4 | 全局冲突图 + 来源切换（1226 已提） | 保留为**数据约束与诊断**，不重复立项 | `archive/candidates-1228` 表 + `archive/cf-assignment-1226` 负结果（A3） |
| B5 | 联合推理最小割 | 违反主集规则、无合规证明样本 → 只作非法构造压力测试 | `archive/candidates-1228` 表 |
| B6 | 一题多解 + 全局可满足性评分 | 改变任务定义 → 只允许同一语义不同措辞 | 同上 |
| B7 | 连续 A→B→C 对比 A→C | 中间答案与训练量同时改变、未建等剂量对照 → 待单次更新成立后再研究 | 同上 |
| B8 | 输出最小冲突核并拒收不可行请求 | 不能检验模型是否选择性遗忘 → 用作构造器单测 | 同上 |

### C. 显式推迟 / 范围外（OUT，非淘汰）

| # | 项目 | 状态 | 证据 |
|---|---|---|---|
| C1 | A1.3 / B4 自然语言成文反解 + 冻结语言评委 | OUT（推迟） | `benchmark-builder-1231/idea-stage/docs/research_contract.md` gate-in/out 矩阵 |
| C2 | B5 独立验证器校准的 min-score | OUT（用确定性质量分代替） | 同上 |
| C3 | B9 自然题 400 题 / ≥16 作者 / ≥30 叙事题 / TOFU full / 三候选口径 | OUT（推迟） | 同上 |
| C4 | 1226 评分 C/D/E（S、G、XTalk、非目标效用、难度单调、三种子排名） | OUT（由下游实验承担） | 同上 |
| C5 | 值池上的完整 CSP 枚举 | OUT（`consistency_filter` 仅检查给定原子） | `builder.py` + `research_contract.md` |
| C6 | 旧 TOFU / CF3 本地输入 | 回滚后不在工作树；`workspace/README.md` 指向 `add8399`（本 clone 无该提交） | 提交 `622c02b` 回滚记录 |

### D. 已降级 / 已改写的表述（保留但不得按原口径主张）

| # | 原表述 | 降级后 | 证据 |
|---|---|---|---|
| D1 | 「首个可认证内核」 | 「有限域可执行构造器」 | `benchmark-builder-1231/refine-logs/STORY_GAPS.md` A1 |
| D2 | C2 证明「语义泛化诊断」 | 「可答性与保守评分的操作性契约」 | `STORY_GAPS.md` B2 |
| D3 | 模板绑定规则验证器 = 独立盲验证器 | 明确 **NOT independent**（解析器与对照模板同源）；144 条误收 0/120 仅作对照诊断 | `ATTRIBUTION_RESULT.json`、`paper/main.md` C1 |
| D4 | 「零误收」「评委完美等价」 | 报 Clopper–Pearson 上界 0.0247；下游一致率**条件于弃权**（29/96 弃权全落在 `score_S=0`） | `overnight-loop-1231/RESULTS_AND_BOUNDARIES.md` §2 |
| D5 | permutation p 作为救援 | 预注册提到但未固定 α/多重校正 → 仅作参考 | `paper/main.md` Appendix B |
| D6 | 负结果「发现膨胀」作为主会贡献 | 降为「诚实 benchmark / 复现纪律案例」 | `STORY_GAPS.md` B4 |
| D7 | 论文主定位 | C1 构造器 + C2 评分契约 + C3 预注册确认失败案例 | `benchmark-builder-1231/paper/main.md` |

### E. 已正式收口（不再追加资源）

| # | 想法 | 收口文件 | 理由 |
|---|---|---|---|
| E1 | 训练视图多样性 → held-out 正向收益 | `aris-loop-0102/prereg/CLOSURE_N1.md` | 两轮全新种子复验未过冻结门槛；继续补种构成 HARKing 风险；维持 N1 撤回。构造层资产不受影响 |

### F. 进行中（**不可归档**）

| # | 方向 | 状态 |
|---|---|---|
| F1 | `aris-loop-0103` Phase-4：Arm G（把 Phase-3 的 OOD 描述性观察升格为**新预注册确认终点**，全新前沿-4 种子）+ Arm H（edit 阶段在 held-out HPQ 表面施加旧核抑制） | **已完成（16:18 ALL_DONE）**：5 格 × 8 行、评委 480 行、审计 2/10 not ready；Arm G `NOT_CONFIRMED`、Arm H `NOT_CONFIRMED_NEGATIVE_BOUNDARY`；未完成格 `[]` |

---

## 2　负结果清单速查（N1–N7）

| ID | 内容 | 判定位置 |
|---|---|---|
| N1 | 视图多样性普遍正向收益 | `benchmark-builder-1231/refine-logs/CONFIRM_RESULT.json`、`aris-loop-0101`、`aris-loop-0102/prereg/CLOSURE_N1.md` |
| N2 | LM 级删除指令留痕 / H–J 分离 | `benchmark-builder-1231/refine-logs/ATTRIBUTION_RESULT.json` |
| N3 | 发现膨胀跨配置复现 | `overnight-loop-1231/RESULTS_AND_BOUNDARIES.md` §1.3 |
| N4 | 评委弃权源于解析器缺陷（主因预算截断） | `overnight-loop-1231/prereg/PREREG_C_D.md` Loop D/D2 |
| N5 | edit 阶段注意力温度 τ | `overnight-loop-1231/traces/master/ARM_M_REPORT.md` |
| N6 | edit 阶段训练视图旧核抑制 | `aris-loop-0101/reports/LOOP_ANALYSIS.json` |
| N7 | init 阶段配对 FOIL 抑制（主终点 `hidden_S`） | `aris-loop-0102/MASTER_STATUS.md`（Phase-3 未登记为负边界；Phase-4 预注册保留该编号） |

---

## 3　目录状态表（`workspace/idea-stage/`）

| 目录 | 角色 | 状态 | 文件数 | 说明 |
|---|---|---|---|---|
| `aris-loop-0103/` | 冻结证据 | 已完成（16:18） | 16 | Phase-4（Arm G + Arm H），合成域 |
| `tofu-compat-0102/` | **ACTIVE（构造层）** | 已提交 | — | TOFU 兼容构造器 v1.3 + 效用门 + 可行性诊断；产出仅 5/400，瓶颈为抽取器召回（`NO_OLD_CORE=267`），见 `reports/BUILD_V1.md` |
| `aris-loop-0102/` | 冻结证据 | 已提交（`32c0020`、`efff418`） | 44 | Phase-3：N1 收口 + Arm F `NOT_CONFIRMED` |
| `aris-loop-0101/` | 冻结证据 | 已提交 | 47 | Phase-2：Arm D `NOT_CONFIRMED`、Arm U → N6 |
| `overnight-loop-1231/` | 冻结证据 | 已提交 | 123 | Loop A–D2 + MASTER Arm P/M；N1/N3/N5 |
| `archive/` | 归档容器 | 已提交 | — | 承载三个历史候选目录（见 §4 归档映射） |
| `benchmark-builder-1231/` | **可交付资产** | 已提交 | 134 | 构造器 `builder.py`、13/13 单测、`paper/main.md`、`METHOD_INTRO` |
| `archive/candidates-1228/` | 历史候选（已归档） | 只读 | 67 | A/B 提案、9 种子 LM block-2、4 轮评审（终态 5.0 not ready） |
| `archive/candidates-1226/` | 历史候选（已归档） | 只读 | 23 | B0–B9 规范与 `build()` 接口、CPU `pilot.py`；外审 gate `BLOCKED` |
| `archive/cf-assignment-1226/` | 历史候选（已归档） | 只读 | 22 | 跨题排他 / 来源切换；串答双零 |

---

## 4　清理动作记录（本次做了什么 / 没做什么）

**已做**
1. 新增本文件 `workspace/idea-stage/ARCHIVE.md`：一次性归档 A–F 六类想法、负结果清单、目录状态与复活条件。
2. 重写 `workspace/README.md`：原文仍写「当前选题是…跨题排他约束能否减少串答」「新生成器与模型训练尚未运行」，与现状不符；改为**当前活跃方向 + 冻结证据 + 历史候选 + 归档入口**的准确索引。
3. **物理归档三个历史候选目录**（`git mv`，保留全部历史与可追溯重命名）：

| 原路径 | 新路径 |
|---|---|
| `workspace/idea-stage/candidates-1226/` | `workspace/idea-stage/archive/candidates-1226/` |
| `workspace/idea-stage/candidates-1228/` | `workspace/idea-stage/archive/candidates-1228/` |
| `workspace/idea-stage/cf-assignment-1226/` | `workspace/idea-stage/archive/cf-assignment-1226/` |

**未做（刻意）**
- **不移动冻结证据四目录**（`aris-loop-0101/`、`aris-loop-0102/`、`overnight-loop-1231/`、`benchmark-builder-1231/`）。理由：① 后续预注册与运行中脚本以相对路径引用它们（如 `../overnight-loop-1231/scripts`、`benchmark-builder-1231/idea-stage/builder.py`），移动会直接破坏 Phase-4 正在运行的闭环；② 每轮 `prereg/FREEZE_MANIFEST.txt` 记录了冻结文件哈希，移动/改名会使审计链失效；③ 负结果与撤回记录本身是交付物的一部分。
- **不触碰 `aris-loop-0103/`**（Phase-4 已于 16:18 完成，未改动）。
- **不触碰仓库根目录的 `Right-to-be-forgotten/`、`muse/`、`open-unlearning/`、`wmdp/`**：它们是 ASU 论文的官方实现与基线代码，不属于 idea 归档范围。
- **不改写冻结文档内部的相对链接**：部分冻结 md（如 `benchmark-builder-1231/idea-stage/IDEA_REPORT.md`）以 `../../candidates-1226/…` 形式引用已归档目录，移动后这些链接失效。为保持冻结产物字节不变，**不做批量改写**；请按上表映射人工换算（把 `candidates-*` 视为 `archive/candidates-*`）。
- 已知遗留：`archive/candidates-1228/refine-logs/lm_block2_evidence/run_loop.py` 内含指向另一 clone 的绝对路径（`…/ASU-unlearning-benchmark/workspace/idea-stage/candidates-1228`），归档前即已失效，未修改。
- 已知遗留：`archive/candidates-1226/idea-stage/pilot.py` 用 `root = Path(__file__).resolve().parents[3]` 定位本地输入；归档后目录深一层，`root` 由 `workspace/` 变为 `workspace/idea-stage/`。**未修改归档脚本**（保持历史字节不变）；如需重放，把该行改为 `parents[4]`，或按 `workspace/README.md` 的 `git restore --source=add8399` 把输入恢复到 `workspace/{tofu,experiments}` 后再运行。注意本 clone 中这两处输入本就不存在（提交 `622c02b` 已回滚）。
- 未发现可清理的垃圾文件（无 `__pycache__`、`*.pyc`、`.DS_Store`、`*.log`；`aris-loop-0103/{reports,audits}` 现已落盘 Phase-4 报告与审计，保留）。

---

## 5　复活 / 重启规则（统一）

任一归档想法若要重新立项，必须同时满足：
1. **新预注册**：带时间戳与 SHA-256 的冻结文件，门槛不低于历史协议（`Δ=20pp`、CI 下界 >0、符号门槛、精确排列 `p(H0:δ≤Δ)<α`、Bonferroni、停止规则）；
2. **新种子**：与历史全部种子零交集；探索/确认严格分离；探索种子永不并入确认统计；
3. **样本量按功效反推**：以实测 `sd`（如 25–30pp）与 `Δ=20pp`、`α=0.025`、`power=0.8` 计算，确认臂建议 24–32 种子；
4. **机制必须与 N1–N7 不同**，并配齐因果对照 + 数据负控 + 因果负控 + 排列对照；
5. **范围声明**：明确 IN/OUT 与「不得主张」清单；跨家族验收门不可用时记 `REVIEW_UNAVAILABLE`，不得自我放行。

---

## 6　核查入口

- 归档判定：`benchmark-builder-1231/refine-logs/{STORY_GAPS.md,CONFIRM_RESULT.json,ATTRIBUTION_RESULT.json,AUTO_REVIEW.md}`、`overnight-loop-1231/{RESULTS_AND_BOUNDARIES.md,MASTER_STATUS.md}`、`aris-loop-0101/reports/LOOP_ANALYSIS.json`、`aris-loop-0102/{MASTER_STATUS.md,prereg/CLOSURE_N1.md}`、`archive/candidates-1228/{idea-stage/IDEA_REPORT.md,review-stage/REVIEW_STATE.json}`、`archive/candidates-1226/.aris/runs/whole-answer-20261226.json`、`archive/cf-assignment-1226/idea-stage/IDEA_REPORT.md`
- 结构索引：`workspace/README.md`
- 当前活跃循环：`aris-loop-0103/prereg/{LOOP_PROTOCOL.md,PREREG.md}`
