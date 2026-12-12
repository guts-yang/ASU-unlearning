# 归档说明（idea-stage/archive）

归档时间：2026-11-25。遵循 `ideas_archive/README.md` 的 `copy2` 精神：**原内容逐字节保留，不删除、不改写结论**。本报告区归档的是"被迭代取代或已判定淘汰"的方向 I 文档，供反重复记忆与审计追溯，不再是当前基线或候选。

## 口径来源

淘汰 / 候选判定以当前分支成文裁决为准，执行者不自行改判：

- `IDEA_REPORT_V4.md` 决策表（PROMOTE / REVISE / ELIMINATED）
- `docs/research_contract.md`（E1–E5 义务、核心主张）
- `research-wiki/log.md`（`anti_duplication` 反重复记忆，2026-11-23）

## baseline_versions/（方向 I 基线的历史版本，已被取代）

| 文件 | 原路径 | 版本 | 被取代原因 |
|---|---|---|---|
| `proposal_v0.5_20261122.md` | `workspace/proposal/方向I_事实配对路线_重新设计Proposal_20261121.md` | `v0.5-reference-draft` | v0.6 §1 判定其 $\mathcal L_{KL}$ 是 donor 答案替换/迁移目标而非删除目标，与 §6 冲突 |
| `proposal_v0.6_truncated_20261124.md` | `workspace/docs/方向 I：反事实主体配对驱动的逐层渐进遗忘 Proposal.md` | `v0.6-corrected` | 文件仅 93 行、截断在 §3.3 中途，且未含 v0.6.1 的 answer-span 裁决 |

当前唯一权威基线：`../方向I_基线_v0.6.1_answer_span.md`（源自 L7 `I/方向I_事实配对路线_重新设计Proposal_20261121.md`，`factpair-progressive-alignment-v0.6.1-answer-span`，正文逐字保留）。

## reports/（被迭代取代的历史报告与 HTML 衍生视图）

| 文件 | 原路径 | 处置原因 |
|---|---|---|
| `IDEA_REPORT_V1.md` + `.html` | `idea-stage/IDEA_REPORT.md` / `.html` | 第 1 轮（Δ-Gated 正交对齐）；V2 实测证伪其推荐 Idea 1 |
| `IDEA_REPORT_V2.md` + `.html` | `idea-stage/IDEA_REPORT_V2.md` / `.html` | 第 2 轮（转向 ASU-Selective）；结论已被 V3/V4 吸收与改判 |
| `IDEA_REPORT_V3.md` + `.html` | `idea-stage/IDEA_REPORT_V3.md` / `.html` | 第 3 轮（SensiTemp 等）；V4 实测把 SensiTemp 降为诊断 |
| `NARRATIVE_ASU_TEMPERATURE_DEPTH.html` + `.review.json` | 同名顶层文件 | HTML 仅为衍生阅读视图；MD 主源 `../NARRATIVE_ASU_TEMPERATURE_DEPTH.md` 仍为当前有效叙事，保留顶层 |

**保留在顶层、不归档**：

- `IDEA_REPORT_V4.md`：当前有效决策报告；被 `workspace/verification/prepare.py`、`workspace/auto_experiments/run_all.py`、`workspace/verification/program.md` 硬编码引用，移动会破坏脚本。
- `NARRATIVE_ASU_TEMPERATURE_DEPTH.md`：当前有效叙事（Markdown 唯一真实来源）。
- `docs/research_contract.md`：W1→W1.5 会话恢复契约。

## candidates/（2026-11-25 归档的候选 proposal）

按 2026-11-25 用户要求与 3-seed 实测，把已降级候选从 `../candidates/` 移入此处。正文逐字节保留，仅更新 front-matter 的 `status` / `archived_at` / `archived_reason`。

| 文件 | 原状态 | 归档原因 |
|---|---|---|
| `R2-B_ASU温度课程_tau_k.md` | PROMOTE | 3-seed 识别门 FAIL：等均值 τ=2.25 常数 3/3 seed 优于 `low2high`（均值 dF 1.857 vs 1.449，配对差 +0.407）；收益由平均平滑水平解释 |
| `R2-A_ASU_Selective_表示选择性.md` | REVISE | research-wiki 已标 `archived/negative`；RepSelect/ADU/ALMPU 占据该空间，E4 未做 |
| `R3-1_SensiTemp_层头自适应温度场.md` | REVISE | 等平均 τ 常数对照 1.792 > sens 场 1.747；收益来自更强总平滑而非结构化分配 |

保留在 `../candidates/` 的现役候选：`R2-C`、`R3-2`（PROMOTE）、`R3-3`（REVISE，仅作消融）。

## 被淘汰 ideas（ELIMINATED，禁止复现）

V4 决策表唯一一条 `ELIMINATED` + research-wiki 反重复记忆：

- **R1-I1/I2/I3/I4/I5 反事实配对 + ΔA 正交/对齐/差值引导（全系）**：stage0-14 H20 实测，所有变体 forget/retain 均弱于原 ASU ref（ref 0.555/0.798；idea1 1.068/1.52）；stage8/9/10/11/13/14 失败，stage5 mask 无收益；`KILL`。转为反重复记忆，禁止后续轮次复现。
- 关联淘汰（V2/V3 已明确写入报告）：直接对齐 $A^-$（donor 替换）、PCGrad/EWC/GradNorm/GA-orth 梯度手术、单纯 mask / $\lambda\beta$ 调参 / 反事实渐进 schedule、ASU-Selective 与 RepSelect 式子空间（差异化不足）。

> 归档不代表删除研究价值：上述负结果是 `NARRATIVE_ASU_TEMPERATURE_DEPTH.md` 与 research-wiki `anti_duplication` 记忆的核心证据。详情见整合报告 `../IDEA_REPORT.md` 的"淘汰 ideas"一节。

## 2026-11-29 追加归档（按用户裁决：除 CF3-01 外，无积极真实复现 → 全部归档）

**裁决来源**：用户指令「开始归档」，前置问答确认 `CF3-01` 为唯一指定保留项；其余 idea 按真实实验复现结果判定，若为积极复现则列清单审核。核对结论：**除 CF3-01 外无任何 idea 有积极的真实复现结果**——所有真实 GPU 复现均为负结果 / 门槛未达标 / 判别门 KILL，其余仅 CPU-tiny 代码通路或 plan-only 打分。故除 CF3-01 外全部归档。

**口径**：`git mv` 逐字节保留、不删除不改写结论与负结果证据；只新增本台账，不改被归档文件正文（front-matter 状态字段维持原样，避免与历史裁决文本冲突）。共享/被硬编码引用的目录保留原位，见 `../../experiments/archive/README.md`。

**保留在顶层 / 不归档**：
- `../candidates-1127-2/CF3-01_双线性路由内容差分/CF3-01_proposal.md`（用户指定保留）
- `../IDEA_REPORT.md`、`../IDEA_REPORT_V4.md`（脚本硬编码引用）、`../NARRATIVE_ASU_TEMPERATURE_DEPTH.md`、`../docs/research_contract.md`、`../方向I_基线_v0.6.1_answer_span.md`

**本次归档清单**：

| 归档区 | 内容 | 原位置 |
|---|---|---|
| `candidates-1127/` | CF2-01..10 十个 proposal + `EVALUATION_DASHBOARD.{md,html,html.review.json}` + `IDEA_DISCOVERY_20261127.md` + `IDEA_REPORT.{md,html}` | `../candidates-1127/` |
| `candidates-1127-2/` | CF3-02..10 九个 proposal + 看板 + `IDEA_REPORT.md` | `../candidates-1127-2/`（CF3-01 保留） |
| `candidates-1st/` | 第一代 CF-01..10 + R2-C / R3-2 / R3-3 三个提案 + `_gen_drawio.py` / `_tools/` | `../candidates/` |
| `top-level-ledgers/` | `IDEA_CANDIDATES.md`（D1–D10）、`IDEA_DISCOVERY_20261126.md`、`IDEA_INVERSE_TARGET.md` | `../` 顶层 |

对应实验代码与结果的归档见 `../../experiments/archive/README.md`。归档判定理由（逐 idea 复现结论）见整合报告 `../IDEA_REPORT.md` 与本轮对话产出的复现盘点表；归档不代表解除反重复记忆，V1 全系 `ELIMINATED` / `Gate=KILL` 继续有效。

## 2026-12-12 追加归档：candidates-1212-3 中已淘汰的候选

**裁决来源**：`candidates-1212-3/VERDICT.md` 的预注册判定；用户指令"把已经淘汰的归档到 archive 子文件夹 candidates-1212-3"。仅归档状态为 `ELIMINATED` 的两份；其余（C01/C02/C03/C06）仍在 `../candidates-1212-3/`。正文逐字节保留，仅在 front-matter 追加 `archived_at` / `archived_reason`。

| 目录 | 原状态 | 归档原因 |
|---|---|---|
| `candidates-1212-3/C04_路由锚保留/` | PROPOSED → ELIMINATED | 尸检 A3 触发 E1：retain 上 ASU 学生相对无遗忘压力对照的超额路由漂移 −0.0075 [−0.0087, −0.0062]，无靶 |
| `candidates-1212-3/C05_输出温度零模型/` | PROPOSED → ELIMINATED（作替换教师） | 预注册判 `ASU_SPECIFIC`：等位移下输出温度零模型只拿到 ASU 教师 25%/49% 的 gold 抑制；零模型分解（换位 ≈0.40/0.575）保留为诊断结论，**反重复**：不要再把"输出级温度/同熵摊平"当作 ASU 教师的替换 |

> C06（`PREMISE_UNSUPPORTED`）未归档：其 EOS 锚臂是 1212-3 训练级验证的一部分，待训练判定后再处置。

## 2026-12-12 追加归档（批次 1212-2：已淘汰候选）

**裁决来源**：用户指令「把已经淘汰的归档到 `idea-stage/archive/candidates-1212-2/`」。执行者按批次裁决的判定状态确定范围，不自行改判。

**口径**：正文逐字节保留、不删除不改写结论；仅在 front-matter 增加 `status: ARCHIVED — <原状态>` / `archived_at` / `archived_reason`，并修正 front-matter 内指向批次文档的相对路径。被归档文件原先均未被 git 跟踪，移动用文件系统 `mv`。

| 归档区 | 内容 | 原位置 | 归档原因 |
|---|---|---|---|
| `candidates-1212-2/` | `B01_金标质量分解目标`、`B02_生存加权遗忘损失`、`B03_视图平均教师`、`B04_实例标定温度`、`B06_教师对齐闸门` 五个 `proposal.md` + 本批次归档索引 `README.md` + 批次预注册与裁决 `PROBE_SPEC.md / VERDICT.md / TRAIN_SPEC.md / TRAIN_VERDICT.md` | `../candidates-1212-2/` | B01 一阶判劣（训练级未测，预测效度存疑）；B02 D5 `KILL_DEGENERATE`；B03 训练级 `NEGATIVE_TRAIN` 且 E4 成立；B04 D3 `KILL`；B06 前提不成立（用户同日裁决计为淘汰） |

**保留在 `../candidates-1212-2/`、不归档**：`B05_提示位置基座锚`（`NOT_ASSESSED`）与一份现状说明 `README.md`；实验代码与运行记录 `../../experiments/methods-1212-2/` 未移动。

**同日补充（用户第二次指令）**：(1) `B06_教师对齐闸门` 计为淘汰并归档；(2) 批次文档 `PROBE_SPEC.md / VERDICT.md / TRAIN_SPEC.md / TRAIN_VERDICT.md` 按"原批次目录只留一个说明现状的 README"的要求并入本归档区；(3) `methods-1212-2/probe.py` 读取 `PROBE_SPEC.md` 的路径已同步改为本归档区。

## 2026-12-12 追加归档：candidates-1211 中已淘汰的候选

**裁决来源**：`../candidates-1211/README.md` 结论版（原 `INJECT_DIAG_E2_VERDICT.md` 详细内容见 git 历史；E1 判据符号缺陷由 E2 修正后重跑）的预注册判定；用户指令「把已经淘汰的归档到 `idea-stage/archive/candidates-1211/`」。执行者按 E2 裁决判定范围，不自行改判。

**口径**：`git mv` 逐字节保留目录与 `proposal.md` 正文，不删除、不改写历史结论；归档理由仅写入 `candidates-1211/README.md` 与本台账。实验代码与运行记录 `../../experiments/methods-1211/` 未移动。

| 归档区 | 内容 | 原位置 | 归档原因 |
|---|---|---|---|
| `candidates-1211/` | K01、K02、K03、K04、K05、K08、K09、K10、K11、K12 十个候选目录 | `../candidates-1211/` | K01 否决（donor 支持随幅度单调上升 → 答案替换形态）；K02/K03/K04/K05/K08/K09/K10/K12 方法级 `NEGATIVE`；K11 `DIAGNOSTIC_KILL`（3/3 seed 无超噪声结构） |

**保留在 `../candidates-1211/`、不归档**：`K06_单边序贯可行集/`（`INCONCLUSIVE`，效应处于噪声下限量级，规则外降级需 E3 预注册确认）、`K07_字典原子抑制/`（无学习字典、未纳入 E1/E2，非裁决淘汰）；批次文档仅 `README.md` 保留原位，四份注入诊断文档已合并后精简为结论版，详细内容见 git 历史。

## 2026-12-12 追加归档：candidates-1212 中除 A04 外的候选

**裁决来源**：`../candidates-1212/README.md` 与 `../../experiments/methods-1212/RUN_LOG.md`（ATLAS、训练臂与最便宜证伪结果）；用户指令「除了 A04，其他也同样的逻辑归档」。执行者按已落盘判定归档，A07 无专属证据者只记 `NOT_ASSESSED`，不伪造淘汰裁决。

**口径**：`git mv` 逐字节保留目录与 `proposal.md` 正文，不删除、不改写历史结论；归档理由仅写入 `candidates-1212/README.md` 与本台账。实验代码与运行记录 `../../experiments/methods-1212/` 未移动。

| 归档区 | 内容 | 原位置 | 归档原因 |
|---|---|---|---|
| `candidates-1212/` | A01、A02、A03、A05、A06、A07 六个候选目录 | `../candidates-1212/` | A01 训练臂 E2+E3 判死（等位移 C7 两端不劣）；A02 D2 `PREMISE_REFUTED`；A03 杠杆为零、`INCONCLUSIVE`；A05 E1 KILL / 字面通过但机制不成立；A06 `INVALID_PROXY`；A07 `NOT_ASSESSED`（无专属证据，按用户指令归档） |

**保留在 `../candidates-1212/`、不归档**：`A04_上下文增益教师/`（唯一通过训练臂主判据；须并列记录 C8 在停答保持上更好、A04 生成层未改善）；批次文档 `README.md / ATLAS_SPEC.md` 保留原位以维持裁决链。
