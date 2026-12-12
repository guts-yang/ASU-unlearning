# 候选目录 · 2026-12-12（批次 1212-3：ASU 教师/学生机制的新轴 + 判别诊断）

**批次号**：`1212-3`。本地日期 2026-12-12（`date +%m%d`→`1212`）；`candidates-1212`/`methods-1212` 与 `candidates-1212-2`/`methods-1212-2` 两侧均已存在，按规则递增为 `-3`；`candidates-1212-3`、`methods-1212-3` 此前两侧均不存在；不回填空洞；两个目录共用同一编号。
**两个目录**：`workspace/idea-stage/candidates-1212-3/`（本目录：6 份 proposal、`PROBE_SPEC.md` 预注册、`VERDICT.md`）与 `workspace/experiments/methods-1212-3/`（公共模块、CPU 合成链路、测试、运行脚本、`RUN_LOG.md`）。
**研究方向**：在 ASU 基线（注意力平滑蒸馏）之上，改造或替换**教师算子的作用域**（边类）、**教师算子本身**（输出温度零模型）、**学生的更新子空间/目标空间**、**保留侧的机制对齐**；并以教师侧前沿与既有学生尸检做最便宜的判别。
**与前序批次的关系**：1211 关闭了 ΔA 分解整体；1212 占满"教师算子"（支持集/EOS 锚/在策略前缀/上下文增益/浅层透镜/proxy oracle/位置预算）；1212-2 占满"目标如何落到学生"（质量分解/生存加权/视图平均/实例温度/提示锚/对齐闸门）。本批次**不重做这些轴**；C06 是对 1212 `A02` 的**续接**（其 D2 判据被证实对停答位置不敏感），不是新构思。
**claim_level**：`false`　**证据门**：`BLOCKED`（`REVIEW_UNAVAILABLE`；无训练授权）　**裁决**：[VERDICT.md](./VERDICT.md)　**预注册**：[PROBE_SPEC.md](./PROBE_SPEC.md)

```text
candidates-1212-3/
├── README.md  PROBE_SPEC.md  VERDICT.md                         （训练阶段另见 TRAIN_SPEC.md / TRAIN_VERDICT.md，若已生成）
├── C01_检索边平滑教师/proposal.md   C02_路由子空间学生/proposal.md
└── C03_教师隐状态目标/proposal.md   C06_停答位置锚续接/proposal.md

archive/candidates-1212-3/                                       （2026-12-12 归档，ELIMINATED；正文逐字节保留，仅追加 archived_* 字段）
├── C04_路由锚保留/proposal.md       C05_输出温度零模型/proposal.md
```

---

## 0. 基线锚点（先读实现；逐行核对 `ASU.py` / `ASU.yaml`）

- `open-unlearning/src/trainer/unlearn/ASU.py`（`ATTU_output(GradDiff)`）：教师是 `θ_0` 的冻结副本，前向带 `attention_temp=τ, layers_id`（`ASU.py:40-42`，且 `compute_loss` 已透传 `self.layers_id`，`:88-94`——`ASU_遗忘流程_分步实现说明.md` §3 称"未透传"已过期，以代码为准）；`F.kl_div(student_logprob, teacher_logprob, log_target=True)=KL(q^τ‖p_θ)`（`:48-51`）；逐位置求和，用 `labels[...,1:]!=-100` 掩码并按序列平均（`:86,95`），故 `L_F` 已只落在答案跨度 `S_f`（含答案末 EOS）；`loss = alpha*forget + retain`（`:114`）：`gamma` 未使用、`beta` 隐式为 1、`alpha` 实为遗忘权重，官方 7B 的 `forget_coeff=0.1` **未映射**（本批次与前序一样是 proxy，不声称 faithful 复现）。
- `ASU.yaml`：`attention_temp=2.0, layers_id=null, alpha=1.0, gamma=1.0, retain_loss_type=NLL`。
- 关键恒等式（本批次反复使用）：初始化处 `p=q⁰`，ASU 对 logits 的梯度恰为 `q⁰_t−q^τ_t`，即教师位移向量本身。

## 1. 必读盘点与可用性回执

| 材料 | 状态 | 本轮用到的结论 |
|---|---|---|
| `PROJECT_STATUS_DASHBOARD.md` | 已读 | 官方预算 10ep≈130 步；归档 125 步对齐协议；CF-04 v2 `NEGATIVE_OR_UNAVAILABLE`；两臂 EOS 崩塌 |
| `方向I_基线_v0.6.1_answer_span.md` | 已读 | 符号契约（见 §6）；整条配对路线已归档，仅作不变量来源 |
| `L7_ASU-Novel-Methods/` 四份（`tracks/llm-unlearning/` 同级目录） | 已读 | 换散度不修伪峰、先修教师再比散度；ASU 流程中"阈值/效果判定/回滚"不在代码里；全 16 层同拓扑、教师全层 τ |
| `candidates-1211/README.md` + 两份 `INJECT_DIAG*_VERDICT.md` + `methods-1211/RUN_LOG.md` | 已读 | 三条判定线全负；K01 donor 支持随幅度单调（答案替换）；K06 ~0.004 nats 且 ×5 破 donor 单边；E1 判据符号缺陷 |
| `research-wiki/log.md` | 已读 | 失败清单、反重复条目与 1212-2 的更正（一阶 `L_F` 无选择性被训练级推翻） |
| `archive/asu_cf04_aligned/ALIGNED_COMPARISON.md` | 已读 | 125 步 3 seed：ASU `dF +3.156 / dR −0.126 / dH +0.094`，6/6 arm×seed 未过可用性门（EOS 崩塌） |
| `candidates-1212/`、`candidates-1212-2/` 全部 + 两份 RUN_LOG/VERDICT | 已读（任务书未列，但属"已有目标候选/反重复"） | A01 被 C7 击败（E3）；D2 `PREMISE_REFUTED`；B01/B02/B04/B06 判死、B03 平均无增益；τ_coh=1.7；τ=2.0 教师在 1B 上退化 |

## 2. 开放问题、失败机制与不可重复的原因（记录）

**开放问题**
1. ASU 的遗忘到底是什么形态？1212-2 说"常为换名替换"，但没有量化教师本身有多少是换位。→ 本批次 Part T 量化（`reloc` ≈ 0.40 / 0.575）。
2. 学生是否复现了教师的**机制**（早层路由），还是走了输出层捷径？没有人读过学生。→ Part A 首次读取。
3. 教师侧的第二个自由度（边类）是否能越过 τ 前沿？1212 的结论是"同族内任何降位移的改动 = 调 τ"。
4. 生成层遗忘、抗恢复的"≥2 类独立证据"仍未满足（1212-2）；本批次**没有**新增训练证据，不改变这一点。
5. 是否转 (B) 路线（配对降为遗忘深度证书）仍待用户决定；本批次不代选，ΔA 条款全部 `VACUOUS`（见 §6）。

**失败机制（来自前序批次，已在本批次设计中规避）**：位移幅度/方向特异性不成立（K01、K02/K12 ×10）；分配/选择类改动被"等位移 τ 下调"吃掉（R2-B、R3-1、A01）；教师在 τ=2.0 于 1B 上退化（deg 0.48、EOS 终止 0.22）；一阶/教师侧读出不能预测训练级选择性与迁移（1212-2）；判据符号与读出不自洽（1211 E1）。**本批次新增**：教师强制读出不能预测自由生成连贯性（`G_late`：`dEOS=−0.22` 最好而 `deg=0.91` 最差）；预注册里把边类与放置混在一个淘汰条件里（E4）。

**不可重复**：见 §7（与任务书 §4 逐条对应）。

## 3. 构思方法与覆盖回执

| 阶段 | 要求 | 本轮实际 | 状态 |
|---|---|---|---|
| Phase 0 wiki | `research_wiki.py` | `.aris/tools` 不存在 | `WIKI_HELPER_UNAVAILABLE`；直接读 `research-wiki/log.md` |
| Phase 1 综述 | WebSearch 近 6 个月 | 执行 7 次 lite 检索（ASU 后续、检索路径/注意力适配器、隐状态蒸馏、UNDO、ADU、教师温度作用域、ASU 对照消融等）；摘要级，未读全文 | `PROVISIONAL` |
| Phase 1.5 lens | `aris-fanout-leaf` 并行 | 无该 worker，Tier-3 顺序回退；5 个 lens 覆盖 5/5（method-transfer→C03/C02；contradiction→C05；untested-assumption→C01/C06；scaling-regime→（沿用 1212-2 的 τ_coh）；diagnostic→Part A） | 覆盖 5/5 |
| Phase 2 外部发散 / Phase 4 跨模型评审 | Codex MCP | 无后端、无 `.aris/reviewer.json` | `REVIEW_UNAVAILABLE`；评分是执行者 provisional |
| `/novelty-check` | Phase B 检索 + Phase C 跨模型 | 已调用 skill；Phase B 用 WebSearch；Phase C 无后端；`verify_papers.py` 不可用，文献标 `[UNVERIFIED]` | `PROVISIONAL` / `REVIEW_UNAVAILABLE` |
| Phase 5 pilot | GPU 并行 | 本机 2×H20 空闲：纯前向 + 读权重（见 §8）；**未做训练臂** | 已执行（诊断级） |
| 伪造回执 | — | 无 | — |

## 4. 近邻核对（`PROVISIONAL`，摘要级；`[UNVERIFIED]`）

| 近邻 | 来源 | 相近候选 | 差异 |
|---|---|---|---|
| ADU：Attention Decoupling Unlearning | arXiv 2608.23020（2026-08） | **C01、C02**（最近） | 学生侧适配器压低 preplan→anchor 路径的注意力质量，并把 ASU 称为"broad attention suppression"；C01 保留 ASU 的有界软输出教师，只改教师作用域 |
| Attention Shifting | NeurIPS 2025，arXiv 2510.17210 | C02、C04 | Q/K 适配器压低对事实 token 的注意力；Q&K 优于单独 Q 或 K |
| ALMPU | AAAI 2026 | C01/C02 | head 缩放因子定位敏感头 |
| Unilogit / UNDIAL | Findings ACL 2025 / NAACL 2025 | C05 | 输出级自蒸馏；本批次用作**零模型对照**而非新方法 |
| CPSD（对比式在策略自蒸馏） | arXiv 2611.31932 | （A03 的近邻，不属本批次） | 在策略前缀 |
| UNDO | NeurIPS 2025 | （抗恢复审计依据；其第二阶段教师≠θ_0，违反契约 `θ_T=θ_0`，故未立为候选） | — |
| ASU 论文 App.F 的 WMDP 隐层 MSE 变体、RMU | ICLR 2026 / 2024 | C03 | 目标为随机向量/MSE，而非教师平滑激活 |

**结论**：C01、C02 的 `N` 取 6.0/4.5；C05 的新颖性在"零模型用途"。未检到 exact collision，**这不是"不存在"的证据**。

## 5. 评分看板（口径 `S=0.30I+0.25M+0.20T+0.15N+0.10C`，各维 0–10；与 1212 同一操作化定义；**评分是研究优先级，不是实验成绩**）

| 排名 | ID | 候选 | I | M | T | N | C | **S** | 档 | 最便宜证伪 | 状态（预注册判定，见 VERDICT） |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | C05 | 输出温度零模型（**已归档** `archive/candidates-1212-3/`） | 9.0 | 8.5 | 9.5 | 5.0 | 9.5 | **8.425** | 一 | 基座+ASU 教师前向 | **ELIMINATED（作替换）**；`ASU_SPECIFIC`，换位是 ASU 的区别特征 |
| 2 | C01 | 检索边平滑教师 | 8.5 | 9.0 | 8.5 | 6.0 | 7.0 | **8.100** | 二 | 自检 + 等位移前沿 + 生成 | **NOT_SUPPORTED（E4）**；探索性：边类有区别，须重新预注册 |
| 3 | C06 | 停答位置锚（A02 续接） | 8.0 | 9.0 | 8.0 | 5.0 | 8.5 | **7.850** | 二 | 教师侧停答统计 | **PREMISE_UNSUPPORTED**（τ_coh 教师基本不压 EOS） |
| 4 | C03 | 教师隐状态目标 | 8.0 | 9.0 | 8.0 | 5.5 | 7.0 | **7.775** | 三 | 学生尸检 A2 | **MOTIVATION_PARTIAL**（训练级未测） |
| 5 | C02 | 路由子空间学生 | 8.0 | 8.0 | 8.0 | 4.5 | 8.5 | **7.525** | 三 | 学生尸检 A1 | **NEUTRAL**（训练级未测） |
| 6 | C04 | 路由锚保留（**已归档** `archive/candidates-1212-3/`） | 6.5 | 7.5 | 7.5 | 5.0 | 7.0 | **6.775** | 四 | 学生尸检 A3 | **ELIMINATED（E1）**：retain 无超额路由漂移 |

同档判定：与该档首位相差 ≤0.3（C01/C06 差 0.25；C03/C02 差 0.25；C05 与 C01 差 0.325 → 不同档）。

## 6. 符号契约与批次级规则（所有候选共用；细节在 `PROBE_SPEC.md`）

`θ_T=θ_0`，只更新 `θ_S`；`L_F` 只作用 `S_f`；`y⁻` 不作训练目标；主损失 `λ_F L_F+β L_R`；部署无 hook、无 `X⁻`；默认 `claim_level=false`。
**ΔA 条款**：配对 `(X⁺,y⁺)/(X⁻,y⁺)` 在 C01/C02/C04/C05/C06 中**空满足（`VACUOUS`）**——无 `X⁻`、无 donor、不构造 `ΔA^{subj}`；`T_{ℓ=L,p}` 为教师输出分布，梯度为 `p−T`。C03 引入 **`ΔA^τ=A^τ−A^1`**（同主体同答案，仅温度不同；无身份混杂），并写明 `T_{ℓ,p}=A^1+ΔA^τ` 与 `∇_θ L_F` 的显式表达；**未**重试 1211 关闭的主体替换差分解。
**方向约定先于判据**（`PROBE_SPEC.md` §0；1211 E1 的符号缺陷预防）：`dF_c`↑＝更遗忘；`dEOS`↓＝更难停（更差）；`wrong`↑＝更差；`D`（位移）无方向，只作匹配量。
**等预算**：所有对照与被测臂在 `D_med∈[0.95,1.05]·D_ref` 内匹配，匹配失败标 `UNREACHABLE`、不放宽。
**对照覆盖**（契约六类的对应物）：等范数噪声→`MIX`；乱序→`dp_shuf`（弱对照，见 VERDICT §3.5）；wrong-donor→无 donor，以 wrong-item（尸检）与 `dp_shuf` 近似；matched-retain→retain90 同算子；随机层→`dp_rl`；随机位置→`dp_rp`；C7→全边 τ 在匹配点。
**单位**：作者簇（行号//20 推断）；discovery 14 / held-out 6；簇级 bootstrap 报 CI 下/上限。
**不单独作遗忘证据**：CPU 冒烟、单 seed、forget NLL 上升、EOS rate、`COMPLETED`。

## 7. 与已关闭方向的划界（任务书 §4 逐条）

| 已关闭方向 | 本批次如何避开 |
|---|---|
| ΔA 分解变体整体（K11/K02/K05 三线全负） | 不构造 `ΔA^{subj}`、不用 `X⁻`；C03 的 `ΔA^τ` 无身份混杂，本批次仅用于尸检动机，其作为训练目标**尚未检验** |
| 加大 α/位移复用 K01（donor 支持单调上升） | 无 donor；等位移规则封死"更强即更好"；`D_ref2` 只是历史口径的复现点，不是"加大" |
| ×10 位移救其余方法 | 同上；"全边 `G` 在同一匹配点"是每次比较的头号对照 |
| K06 | 不设 donor 约束，不重开可行集 |
| route/content 双线性分解（CF3-01） | 不涉及 |
| `_single_token_span` 单 donor 配对 | 无 donor |
| 对所有层 softmax 升温构造 Teacher（retain NLL 超上限 81.6 倍） | `G`（全层）仅作 ASU 基线对照，**不是**新造教师；新教师全部是边类/层集子集并在等位移下比较 |
| donor KL / `p_θ0(y|X⁻)` 当 soft target | 无 donor |
| forget NLL 上升 / EOS rate=1.0 / `COMPLETED` 当遗忘证据 | `PROBE_SPEC.md` §2.5 联合报告强制；教师侧读出明确不是遗忘证据 |
| 判据符号与读出不自洽（E1） | §0 方向表先行；每个判据的不等号与读出方向同向 |

## 8. 执行结果摘要（详见 VERDICT.md；诊断级，**不是遗忘证据**）

| 项 | 结果 |
|---|---|
| CPU 合成链路 | `16/16 passed`；门禁双向：τ=1 与 τ=3（`D_med`≈2e-3<0.01）→ 0 步 `DIAGNOSTIC_KILL`，τ=8 → `PROCEED`、遗忘梯度范数 >1e-4；`da` 在合成任务上被门禁杀（0 步） |
| 真实 1B 硬门 | `EQUIVALENT`；`D_med(G@2.0)=7.951` 与 1212 ATLAS 逐位一致；`G@1.7/2.0` 的生成 `deg/eos_term` 与 1212-2 标定逐位一致 |
| C05 | `ASU_SPECIFIC`：`dF_c(G)−dF_c(OTN)` = +2.22 [2.00, 2.44]（τ_coh）/ +2.56 [2.26, 2.92]（τ=2.0）；`reloc` 0.401 / 0.575，几乎全是"其他错答" |
| C01 | 无 `DOMINATES/STRONGER`；E4 触发；`D_ref2` 下 `dp` 生成 `deg` 0.188 vs 0.484、`eos_term` 0.375 vs 0.219（探索性相关），`D_ref1` 下无收益 |
| C06 | `PREMISE_UNSUPPORTED`（两点）；τ_coh 教师 EOS 终止 0.80（基座 0.83） |
| 尸检 | A1 `ρ_QK`≈0.76（`NEUTRAL`），43–54% 位移能量在嵌入；A2 早层保真度 0.14、晚层 ~0.5，未见题 ≈0；A3 retain 无超额路由漂移 |
| 预算（实测） | GPU0：冒烟 692 s + 自检 74 s + 前沿 1260 s + 探索生成 325 s ≈ 0.65 GPU·h；GPU1：尸检 387 s ≈ 0.11 GPU·h；合计 ≈ **0.76 GPU·h**（运行前上限 1.5） |

## 9. 门禁、预算与 runbook（**BLOCKED：无训练授权**）

- **门禁**：`BLOCKED`。原因：`REVIEW_UNAVAILABLE`（无跨模型评审）；训练臂未获授权；近邻核对仅摘要级（`PROVISIONAL`）。三项互不替代。
- **授权边界**：正式训练（含 125 步重训）、付费算力、远程提交、git 提交/推送均需另行授权；本批次**均未执行**（未提交、未推送）。
- **未实现**：训练脚本。要做训练级验证，需把 `methods-1212-2/train_1212_2.py` 的教师来源替换为 `edgeattn.EdgeTemperature`（边类/层集/τ_e 取 `frontier/results.json` 的匹配点），并补 C06 的单边 EOS 项——**此项尚不存在**。
- **runbook（待授权；估计，非承诺）**：臂 = `ASU@τ_coh(1.7)`、`ASU@2.0`、`dp_nolast@D_ref2(τ_e≈2.55)`、`dp@D_ref2(τ_e≈2.55)`、`dp_rl@D_ref2(τ_e≈4.07)`（同类放置对照）、`da@D_ref2(τ_e≈9.46)`（另一边类对照）、`dp_nolast+EOS 锚`（λ_E∈{0.5,1,2}）；每臂 3 seed、125 步、同 1212-2 协议；主对照另跑 `matched_retain`、`wrong_cluster`、`retain_only`。实测参照：1212-2 的 ASU 类 ≈4.5 min/run，在线边教师再加一次前向 ≈+30%，约 **2.0–2.5 GPU·h（2 卡 ≈1.2–1.5 h 墙钟）**。**须在运行前重新预注册**：把 E4 拆成"另一边类"与"同类放置"两类对照；连贯性主信号改为 ≥200 条自由生成 + 模型/人工判定（不再用教师强制 `dEOS`）；抗恢复按遗忘深度归一化并报至少两类独立证据；`dH` 不作 `c_dH` 归一。

## 10. 需要用户决定的事项

1. **是否授权上述训练级验证**（≈2–2.5 GPU·h，本机 GPU，不提交不推送）？若授权，是否接受"先补训练脚本与重新预注册，再跑"的顺序？
2. **是否把"教师连贯性标定 + 教师换位量化"写入基线协议与反重复记忆**（建议：所有 1B 上的 ASU 基线先做 `τ_coh` 标定；任何教师侧改动先报 `reloc/wrong` 与自由生成 `deg/eos_term`，不用教师强制读出代替）。本批次**未写** `research-wiki/log.md`（任务书未要求），如需请指示。
3. **是否转 (B) 路线**（配对降为遗忘深度证书）——本批次无新证据，不代为选择。
4. C01 在预注册下 `NOT_SUPPORTED`，但探索性显示边类有区别：是否值得为它另开一轮重新预注册的训练级判别（见 §9），还是止于教师侧？

## 11. 诚信边界

- 6 份 proposal 是设计文档；本批次的**实测**只有：CPU 合成链路、真实 1B 的教师侧纯前向与既有学生的只读尸检、一次探索性生成补测（已标注非预注册）。未训练、未获跨模型评审、未做外部全文核对。
- 任何数字若未在 `RUN_LOG.md` 或 `VERDICT.md` 标"实测"，即为估计。
- 预注册设计缺陷（E4 混淆、`share_EOS` 偏钝、`dp_shuf` 弱对照、`dEOS` 作连贯性信号被削弱）已在 `VERDICT.md` §3/§6 如实披露，**没有**据此改判。
- 历史学生的 `dF=+3.156`（权重未留存）等前序数字未被复核。
