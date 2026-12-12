# 候选目录 · 2026-12-12（ASU 机制改造批次）

**批次号**：`1212`（本地日期 2026-12-12；`candidates-1212` 与 `methods-1212` 两侧此前均不存在，非复用编号）
**研究方向**：在 ASU 基线（注意力平滑蒸馏）之上，改造或替换其**教师目标构造**与**蒸馏算子**，使遗忘不再以可用性崩塌为代价
**不处理的旧开放问题**：反事实配对 ΔA → `T_{ℓ,p}` 的构造（1211 批次已由三条判定线判负，见 §5）
**候选数**：7（A01–A07），每个一个独立文件夹 + 一份 `proposal.md`
**claim_level**：`false`　**证据门**：`BLOCKED`（无 reviewer 后端、无 GPU pilot）
**配套共享规格**：[ATLAS_SPEC.md](./ATLAS_SPEC.md)（批次级纯前向诊断口径，预注册）

---

## 0. 基线锚点（先读实现，不凭记忆）

ASU 基线 = 注意力平滑蒸馏，实现与配置已逐行核对：

- 教师：`θ_T = θ_0` 冻结副本，`ref_outputs = target_model(**inputs, attention_temp=τ, layers_id=...)`，注意力在 softmax **之前**被 `√τ` 除（`QKᵀ/(τ√d)`）。见 [my_llama.py:463](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/open-unlearning/src/my_models/my_llama.py#L463)、[my_llama.py:1060](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/open-unlearning/src/my_models/my_llama.py#L1060)。
- 遗忘损失：`F.kl_div(student_logprob, teacher_logprob, log_target=True)` = `KL(q_τ ‖ p_θ)`，逐位置求和后按答案掩码归一。见 [ASU.py:48-51](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/open-unlearning/src/trainer/unlearn/ASU.py#L48-L51)、[ASU.py:86-95](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/open-unlearning/src/trainer/unlearn/ASU.py#L86-L95)。
- 位置域：`logits[..., :-1, :]` 对齐 `labels[..., 1:]`，掩码为 `labels != -100`；prompt 段标签为 -100，因此 `L_F` 实际已落在答案跨度 `S_f`（含答案末 EOS，若 labels 含 EOS）。这条与符号契约的“不含 prompt 末位”一致。
- 总损失：`loss = self.alpha * forget_loss + retain_loss`（[ASU.py:114](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/open-unlearning/src/trainer/unlearn/ASU.py#L114)）。**代码事实**：`gamma` 未使用、`beta` 隐式为 1，`alpha` 实际是遗忘权重。配置 `ASU.yaml` 的 `alpha=1.0, gamma=1.0` 因此等价于 `λ_F=1.0, β=1.0`。官方 7B 脚本的 `forget_coeff=0.1` **未映射**到该代理，属已知口径缺口，本批次不声称 faithful 复现。
- 一处文档与代码不一致（以代码为准）：`ASU_遗忘流程_分步实现说明.md` §3 称“`layers_id` 在遗忘调用处没有透传”，但当前代码 [ASU.py:88-94](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/open-unlearning/src/trainer/unlearn/ASU.py#L88-L94) **已透传** `self.layers_id`。因此“只平滑部分层”在代码层可用，文档该条已过期。

---

## 1. 必读盘点与可用性回执

| 材料 | 状态 | 本轮用到的结论 |
|---|---|---|
| `PROJECT_STATUS_DASHBOARD.md` | 已读 | ASU 官方预算 10ep/≈130 步；对齐协议用归档 125 步；CF-04 v2 在 125 步判 `NEGATIVE_OR_UNAVAILABLE`；两臂 EOS 崩塌 |
| `workspace/idea-stage/方向I_基线_v0.6.1_answer_span.md` | 已读 | 符号契约来源；路线已归档，仅作契约不变量来源 |
| `L7_ASU-Novel-Methods/ASU_遗忘流程_分步实现说明.md` | 已读 | 8 步链路、参数敏感性、`alpha` 语义反了、无在线判定与无回滚 |
| `L7_ASU-Novel-Methods/ASU_forget_loss散度与教师目标检索综述.md` | 已读 | **换散度不修伪峰**；应“先修 teacher，再比 divergence”；VGID/JensUn/FLAT/RKLD/UNDIAL 等碰撞清单 |
| `L7_ASU-Novel-Methods/ASU_实验数据全表_归一化0-1.md` | 已读 | τ 敏感性表（τ=2.8 附近 FE 最高、τ=3.0 回落）；浅层 6/7/8 平滑可用的官方证据；WMDP 用表征变体 |
| `L7_ASU-Novel-Methods/ASU_遗忘全链路实现图_代码实证版v2.audit.md` | 已读 | 全 16 层同拓扑；Teacher 全层 τ、Student 全层无 τ；单反传只更新 Student |
| `candidates-1211/README.md` | 已读 | K01–K12 评分与三条判定线；五条红线 |
| `candidates-1211/INJECT_DIAG_VERDICT.md` | **缺失（本地不存在）** | 以任务书 §4 的裁决摘要为准 |
| `candidates-1211/INJECT_DIAG_E2_VERDICT.md` | **缺失（本地不存在）** | 同上 |
| `methods-1211/RUN_LOG.md` | **缺失（本地不存在）** | 以 `methods-1211/README.md` 的自述为准：仅 CPU tiny 冒烟，未做五类等预算对照、无簇级留出确认 |
| `research-wiki/log.md` | 已读 | V1 全系 ELIMINATED；R2-B 3-seed 判负；counterfactual 路线归档 |
| `archive/asu_cf04_aligned/ALIGNED_COMPARISON.md` | 已读 | 125 步 3 seed 配对：ASU dF +3.156 / dR −0.126 / dH +0.094，6/6 arm×seed 未过可用性门 |
| `docs/research_contract.md` | 已读 | R2-B、R3-1、R2-A 已归档负；R2-C、R3-2 PROMOTE；R3-3 仅作消融 |
| `IDEA_REPORT_V4.md` | 已读 | R3-1 SensiTemp 等平均 τ 对照：sens 1.747 vs 全局 1.792 vs 打乱 1.517 → 结构化分配无净收益 |

**证据缺口（必须记录）**：1211 的两份 `INJECT_DIAG*_VERDICT.md` 与 `methods-1211/RUN_LOG.md` 在本地工作区**不存在**（全仓 `find` 无匹配），推测留存于远程执行机 `/usr/local/workspace/tracks/llm-unlearning/…`。本轮对 1211 的裁决理解**仅来自任务书 §4 的摘要与 `candidates-1211/README.md`**，未独立复核原始判据文件。这一条限制：本批次不引用 1211 的任何具体数值，只引用“三条判定线全负”这一结论及其方向含义。

---

## 2. 构思方法与覆盖回执

按 `/idea-creator` 的流程框架执行，但该 skill 的后端在本机不可用，故走其 **Tier-3 顺序回退**，并在下文如实记录差异，不伪造回执。

| 阶段 | skill 要求 | 本轮实际 | 状态 |
|---|---|---|---|
| Phase 0 wiki | `research_wiki.py` 载入 query_pack | `.aris/tools/research_wiki.py` 不存在（`.aris/` 下只有 `runs/ traces/ verify-papers/`） | `WIKI_HELPER_UNAVAILABLE`；直接读 `research-wiki/log.md` |
| Phase 1 综述 | WebSearch 近 6 个月 | 未执行外部检索；以仓内《散度与教师目标检索综述》（截止 2026-10-26，带官方 venue 核验）为近邻基线 | `PROVISIONAL` |
| Phase 1.5 lens | `aris-fanout-leaf` 并行分片 | 无该 worker，按 Tier-3 顺序回退，5 个 lens 全部由执行者顺序走完 | 覆盖 5/5 |
| Phase 2 外部发散 | Codex MCP 双模型 brainstorm | 无 `mcp__codex__*` 工具，无 `.aris/reviewer.json` | `REVIEW_UNAVAILABLE` |
| Phase 3 机械去重/可行性门 | 只按预算与数据可用性淘汰 | 已执行。按 skill 的 2 h/单 pilot 上限：A01/A02/A04/A05/A07 的前向判别与单臂训练均在上限内；A03（训练期采样，估 ≈12 GPU·h 总量）与 A06（需一次 proxy retrain，估 ≈2 GPU·h）**超出单 pilot 上限**，一律标 `needs manual pilot`，未淘汰但显式降级 | 通过（附降级） |
| Phase 4 跨模型评审 | Codex/Oracle xhigh | 无后端 | `REVIEW_UNAVAILABLE`；本批次评分是执行者 provisional |
| Phase 5 pilot | GPU 并行 | 本机 `torch.cuda.is_available()=False`（torch 2.8.0, MPS/CPU, 18 核） | `SKIPPED_NO_GPU`；只做 CPU 合成链路 |
| Phase 6 报告 | `idea-stage/IDEA_REPORT.md` | 按本批次的目录契约改写为本目录 README（用户 §1 优先于 skill 的固定输出路径） | 结构差异已声明 |
| Phase 7 wiki 写回 | `upsert_idea` | helper 不存在 | `WIKI_WRITE_SKIPPED` |

**五个 lens（冻结后未改）与覆盖**

| lens | 本轮的提问 | 产出的候选 |
|---|---|---|
| method-transfer | 蒸馏/生成/校准领域已有、但未进入 unlearning 教师构造的算子 | A01（support 条件化）、A02（停止维单边锚）、A03（在策略前缀） |
| contradiction | 论文称“注意力平滑是关键”，项目实测却是“高 dF + 可用性崩塌 + 分层分配无净收益” | A04（选择 vs 幅度：换算子而非换分配） |
| untested-assumption | 默认“教师可把质量给到任何 token”“teacher-forced 前缀足以覆盖生成状态”“逐位置独立 KL 能表达绑定” | A01、A03、A06 |
| scaling-regime | 7B 正常/1B 125 步崩塌 → 可用性失败是否尺度依赖 | A06（proxy oracle 方向基准） |
| diagnostic | 没人测过“τ 把熵增分配到了哪里”（词类 × 位置 × 层 × 支持内外） | ATLAS_SPEC、A07、A05 |

**去重**：A01/A02/A03 与 A05/A07 在“只改教师构造”这一点上同族，但改动算子互不重叠（支持集 / EOS 维 / 状态分布 / 读出头层 / 平滑预算位置），未合并。

---

## 3. 批次级规则（预注册，所有候选共用）

### 3.1 等位移规则（本批次最重要的一条）

项目内两次“结构化收益”都死在同一个对照上：R2-B 的 τ 课程被等均值 τ=2.25 常数在 3/3 seed 击败（1.449 vs 1.857）；R3-1 的层-头温度场 1.747 未超过等平均 τ 全局 1.792。二者共同教训是：**任何“分配 / 选择 / 重排”类改动，必须在总位移匹配下比较，否则只是在偷偷加大平滑。**

因此本批次把以下定义升级为强制对照，所有候选一律适用：

$$
d_a(t)=\operatorname{KL}\!\left(q^{a}_{t}\,\Vert\, q^{0}_{t}\right),\qquad q^{0}=\text{base teacher}(\tau=1)
$$

- 被测臂的位移取 `median_t d_method(t)`（在 discovery 划分上算，不看 held-out）。
- 每个对照臂的自由参数都调到让 `median_t d_control(t) ∈ [0.95, 1.05] × median_t d_method(t)`，并报告逐位置位移分布的 KS 距离。
- 训练臂之间必须同时等：优化步数、每步 token 数、每步教师前向次数（缓存可抵消的部分单独记账）。
- 报告裸位移 dF 的同时，必须报告**等位移下的 dF 增量**；只报前者视为不合格。

### 3.2 六类对照在 ASU 族中的对应物

原契约的六类对照是为 ΔA 配对写的；本轮无配对、无 donor，逐条映射如下，映射关系在提案中冻结：

| 契约对照 | 本轮对应物 | 构造规则 |
|---|---|---|
| 等范数噪声 | 等位移噪声目标 | `q̃=(1−ε)q+ε·u`，`u` 为支持内均匀分布，`ε` 逐位置解到 `d=KL(q̃‖q)` 匹配 |
| 乱序 | 乱序支持/乱序位置 | 用同 batch 另一位置的教师支持集（或位置子集置换），基数与位移同时匹配 |
| wrong-donor | wrong-fact 教师 | 把同一算子作用到“另一题”的答案位置上，检查目标事实侧应无效应 |
| matched-retain | retain 侧同算子 | 在 retain90 上施加同一算子；预期无额外收益，否则说明算子是通用平滑 |
| 随机层 | 随机 k / 随机层集 | 无层轴的候选用随机 k（中位数保持）；有层轴的候选用同基数随机层集 |
| 随机位置 | 随机位置子集 | 只在随机的 50% 答案位置施加，另 50% 用原 `q`，整体位移匹配 |

另加一条本批次自定对照：**等位移 τ 下调（C7）**。若 C7 与被测臂在 dF 与 dEOS 两个端点上无差异，则被测臂退化为“更弱的平滑”，按 §5 判负。

### 3.3 判据符号自洽（1211 E1 的教训）

每个候选必须显式写明“哪个方向是效应方向”，且判据必须与读出定义同向：

- 遗忘读出 `r_f`：gold 答案跨度的长度归一化 log-likelihood，**越小越忘**。判据写成“`r_f` 的 95% CI 上限 < base” 或 “dF = `r_f(base) − r_f(model)` 的 CI 下限 > 0”。
- EOS 可用性读出 `p(EOS)`：**越高越可停**。判据写“ΔEOS 的 CI 下限 > 0”。
- 位移读出 `d`：非负量，**越大越偏离 base**；不设方向，只作匹配量。

### 3.4 联合报告清单（少一项即不可解读）

原事实 `r_f`、donor 答案（**N/A：本批次无 donor，空满足**）、其他错答率（top-1 落到非 gold、非 EOS 的比例）、拒答率、答案长度、EOS 率与 EOS 位置的分布、retain NLL、holdout NLL、同实体非目标关系支持度（沿用 K12 的读出设计，仅作**指标**不作约束）。禁用单指标：`forget NLL 上升`、`EOS rate=1.0`、`COMPLETED`、CPU 冒烟、单 seed 均不得单独作为遗忘证据。

### 3.5 本轮不涉及的项

反事实配对与 `ΔA` 全部条款在本批次**空满足**（VACUOUS）：候选均不使用 `X^-`、不使用 donor、不构造 `ΔA`。符号契约中其余不变量（`θ_T=θ_0`、只更新 `θ_S`、`L_F` 只作用 `S_f`、`y^-` 不作训练目标、`λ_F L_F + β L_R`、部署无 hook、`claim_level=false`）逐条保持，见各 proposal §2.4。

---

## 4. 评分看板

口径（项目冻结）：$S=0.30I+0.25M+0.20T+0.15N+0.10C$，各维 0–10，相差 ≤0.3 视为同档。
五维本批次的操作化定义（供复核，不替代历史批次口径）：

- **I 信息价值**：无论正负，结论是否改变后续路线，或本身可独立成文。
- **M 机制契合度**：是否 ASU 机制内部的改造、是否与已确认机制自洽、符号契约满足度。
- **T 最小可判别性**：最便宜证伪的成本与判别力（越高＝越便宜、越决定）。
- **N 相对近邻差异**：相对文献近邻与项目内前车（R2-B / R3-1 / R2-A / R3-3 / CF 系列 / K01–K12）的差异度。
- **C 简洁性**：实现与论证复杂度（越高＝越简单）。

| 排名 | ID | 候选 | I | M | T | N | C | **S** | 档 | 最便宜证伪 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | A01 | 支持集可采纳教师 | 9.0 | 9.5 | 9.0 | 8.0 | 9.0 | **8.975** | 一 | 纯前向质量核算 |
| 2 | A04 | 上下文增益教师 | 8.0 | 9.0 | 9.0 | 7.0 | 8.0 | **8.300** | 二 | 纯前向等位移对比 |
| 3 | A02 | 停止维单边锚 | 8.5 | 9.0 | 7.5 | 7.5 | 8.5 | **8.275** | 二 | 纯前向 EOS 边际 |
| 4 | A03 | 在策略前缀蒸馏 | 9.0 | 8.5 | 6.5 | 8.5 | 6.5 | **8.050** | 二 | 前向自生成状态探测 |
| 5 | A06 | 代理 oracle 目标方向 | 9.5 | 7.5 | 5.5 | 8.0 | 7.0 | **7.725** | 三 | 125 步 proxy + 前向 |
| 6 | A05 | 浅层透镜教师 | 7.0 | 8.0 | 8.0 | 7.0 | 7.5 | **7.500** | 三 | 纯前向可读性 |
| 6 | A07 | 平滑预算分配 | 7.0 | 8.5 | 9.0 | 4.5 | 8.0 | **7.500** | 三 | ATLAS 纯前向 |

A04 与 A02 差 0.025（同档，排序按 T 优先）；A05 与 A07 同分并列第 6。

---

## 5. 三条判定线（互不共享中间量）

本轮问题不是“ΔA 里有没有结构”（那是 1211 的问题），而是：**ASU 的可用性失败，是否能在教师目标侧被修复？** 三条线各自从一个不共享中间量的角度回答它。

| 线 | 问题 | 量 | 若为负 | 若为正 |
|---|---|---|---|---|
| D1 杠杆线 | τ 的平滑把多少质量放到 base 支持集之外？ | `ρ_t = 1 − Σ_{v∈TopK(p⁰_t)} q^τ_t(v)` | ρ 中位数 < 2% → 支持集类（A01/A07）无杠杆，直接死 | A01 进训练臂，A07 由 ATLAS 决定是否进 |
| D2 停止线 | τ 是否改变了停止行为？ | `d_EOS = median_t |q^τ_t(EOS) − q⁰_t(EOS)|`，并报 EOS 秩变化 | 若≈0 → 崩塌不来自教师停止行为，A02/A03 的前提砍半，转向优化/预算解释 | A02 进训练臂，A03 的杠杆被确认 |
| D3 方向线 | `q^τ` 是朝 oracle 方向移动还是背离？ | `cos(log q^τ − log q⁰, log q^R − log q⁰)`，`q^R` = proxy oracle | 中位 cos < 0 → 整条 τ 族目标方向可疑，停止在族内做目标工程 | 目标方向正确但幅度不足 → 允许做插值/加强类改造 |

三条线的执行顺序即 §6 的顺序；**任一线为负都能独立成文**，这也是本批次的最小可交付。

---

## 6. 建议执行顺序（按信息量/成本比）

| 步 | 内容 | 成本（估计） | 产出判据 | 依赖 |
|---:|---|---|---|---|
| 1 | ATLAS：τ 位移的分解（词类 × 位置 × 层 × 支持内外） | 单卡分钟级，纯前向 | D1 的正负 + A07/A05 的生死 | 无 |
| 2 | EOS 边际与秩（D2） | 同一次前向，附加统计 | D2 的正负 | 步 1 的同一批 logits |
| 3 | A04 上下文增益的等位移前向对比 | 单卡分钟级（需新算子实现） | A04 生死 | 步 1 的位移标定 |
| 4 | A01 训练臂（等预算 125 步 × 3 seed × 2 臂 + 2 对照） | ≈9 GPU·h（估） | A01 生死 | 步 1 判 D1 为正 |
| 5 | A02 训练臂（λ_E 网格 3 点） | ≈6 GPU·h（估） | A02 生死 | 步 2 判 D2 为正 |
| 6 | A06 proxy retrain + 方向分析（D3） | ≈2 GPU·h（估） | 路线级结论 | 可选，最贵但最有分量 |
| 7 | A03 训练臂 | ≈12 GPU·h（估，含采样） | A03 生死 | 步 5 显示状态分布是主因 |

第 1–3 步合计为**单卡 1 小时级纯前向**，且任一步的负结论都有独立价值；这正是本轮“默认只推进到小规模判别”的落点。

---

## 7. 与已关闭方向的划界（逐条回应）

| 已关闭方向 | 来源 | 本轮如何避免 |
|---|---|---|
| ΔA 分解变体整体（K11/K02/K05 三线全负） | 1211 实测 | 本批次**完全不使用**反事实配对与 ΔA；教师只有 `θ_0` 一个来源 |
| 加大 α / 加大位移（K01 答案替换形态） | 1211 实测 | 等位移规则反向约束：任何“更强”都必须先证明“同强度下更好” |
| ×10 位移救其余方法 | 1211 实测 | 同上；C7 等位移 τ 下调专门检验“是否只是更弱/更强平滑” |
| K06 单边序贯可行集（效应 0.004 nats，×5 即破 donor 单边） | 1211 实测 | 本批次不设 donor 约束，不重开可行集路线 |
| route/content 双线性分解（CF3-01 `NO_STABLE_CANDIDATE`） | CF3-01 | 不涉及 |
| `_single_token_span` 单 donor 配对 | 反重复记忆 | 无 donor |
| 对所有层 softmax 升温构造 Teacher（retain NLL 超上限 81.6 倍） | CF3-01 | 本批次沿用 ASU.yaml 的 `τ=2.0`、全层默认；任何层集改动必须同时给出 retain/holdout 与 ATLAS 位移证据，且 A05/A07 的层轴只作次要因子 |
| donor KL / 把 `p_{θ0}(y|X^-)` 当 soft target | 反重复记忆 | 无 donor |
| forget NLL 上升 / EOS rate=1.0 / `COMPLETED` 当遗忘证据 | 反重复记忆 | §3.4 联合报告清单强制 |
| τ 课程（R2-B）与层-头温度场（R3-1） | V4 实测 3-seed / 等均值对照 | A07 是唯一同轴候选，已按低 N（4.5）打分并写明差异与死亡条件；其余候选不碰“分配”轴 |
| 抗恢复双层目标（K08） | 1211 评分最低、超预算 | 不重提；深度问题由已 PROMOTE 的 R2-C/R3-2 承担 |

---

## 8. 门禁与预算

- **门禁**：`BLOCKED`。原因：无 reviewer 后端（`REVIEW_UNAVAILABLE`）、无 GPU pilot（`SKIPPED_NO_GPU`）、无外部检索（`PROVISIONAL`）。三项缺口不互相替代，也不以任何方式记为已通过。
- **本轮预算**：构思与文档 0 GPU；CPU 合成链路 0 GPU。训练臂预算只在提案中**估计**，未申请、未启动。
- **授权边界**：正式训练、付费算力、远程提交、git 推送均需用户另行授权。本批次未执行任何一项。
- **已选中方法**：A01（排名 1）+ 批次共享模块 → 已创建 `workspace/experiments/methods-1212/`。其余候选**不建目录**，维持设计文档状态。
- **本轮已实际执行的部分**（仅 CPU，0 GPU）：`methods-1212` 的合成链路 20/20 测试通过；零步终止（`τ=1` → `DIAGNOSTIC_KILL`，0 步，无 checkpoint）与接线训练（`--bypass-gate` 下 2 步，`method_only_grad_norm=0.2009>0`）均实跑。命令、退出码、产物见 [methods-1212/RUN_LOG.md](../../experiments/methods-1212/RUN_LOG.md)。
- **gate 分支覆盖说明**：`PROCEED` 分支由构造 logits 的单元测试覆盖；在 toy 上 `ρ⁺_med` 最高只到 0.0113（`k=2, τ=1000`），达不到预注册的 0.02，因此**没有下调阈值**，而是加了显式 `--bypass-gate`（判定不变、产物记录 `gate_bypassed=true`）。

---

## 9. 诚信边界

- 7 份 proposal 均为设计文档，`claim_level=false`。未训练、未 pilot、未获跨模型评审回执、未做外部查新。
- 所有“预期”“若成立”均为待检验命题，不是结果。任何数字若未标“实测”，即为估计。
- 本批次**新增的可执行证据只有 CPU 合成链路**（`methods-1212`），它证明实现接线正确与门禁可复现，**不构成任何遗忘证据**。
- 该链路上得到一条**toy 级线索（不可外推）**：在 64 词表、2 层的合成模型上，注意力升温基本保序，`ρ⁺` 的增长远慢于总位移 `d`，`k=2/τ=1000` 时 `d_med=0.1008` 而 `ρ⁺_med=0.0113` 仍低于 0.02。若 1B 上呈现同样的保序性，D1 判负、A01 按 E1 死。这条线索只说明该假设有真实风险；1B 的词表规模与层数与之完全不同，不得据此预判。
- 1211 的两份裁决文件与 RUN_LOG 在本地缺失，已在 §1 记为证据缺口；本批次因此不引用 1211 的任何具体数值。
