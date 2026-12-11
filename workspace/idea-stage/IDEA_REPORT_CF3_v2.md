# 反事实配对 ΔA → Student 遗忘目标 的机制候选报告（CF3-v2）

**方向**：Teacher(冻结)-Student(可训) + 反事实主体配对 (X⁺,y⁺)/(X⁻,y⁺) 框架下，ΔA_{ℓ,p} 如何转化为 Student 侧可优化的遗忘目标
**聚焦**：基线 §2.2.1 的开放问题（`T_{ℓ,p}` 构造未定稿），即 CF3-01 尝试后失败的那个环节
**日期**：2026-12-11
**流水线**：research-lit（定向文献核对） → idea-creator（12 个机制候选） → novelty-check（PROVISIONAL） → research-review（REVIEW_UNAVAILABLE） → research-refine（未产出）
**claim_level**：`false`。全文为机制推断与判别设计，无训练、无遗忘有效性证据。
**证据门**：`BLOCKED`。本机缺 `run_state.py` / `idea_discovery_gate.py` / `.aris/reviewer.json`，跨模型回执无法生成；本文件不伪造 verdict-id 与 reviewer 身份（详见 §9）。

---

## 0. 执行摘要

**一句话**：CF3-01 失败不是代数失败，是**对比轴失败**——固定关系、只换主体，ΔA 量到的主要是"换名字"的身份位移；任何直接在 ΔA 这个向量上做更精巧分解的方案（含 route/content 双线性、SVD 子空间、正交抑制）都会在同一个身份噪声基上失效。因此本轮 12 个候选的**共同设计原则**是：不让 ΔA 当"要沿着的方向"，而让它当"约束源"或"高阶算子"，并在数学上显式消去加性身份项，或在统计上把身份当 nuisance 参数估计掉。

**判定性前置事实**（来自既有实测，本机可复核）：历史 `stage7_da_probe`（rank=8，未池化）中 ΔA 主成分与 **wrong-donor** 子空间重叠 `0.474–0.548`，与 retain 重叠 `0.275–0.402`，`low_rank_pass=false`，判 `KILL`。**ΔA 的秩-8 主成分子空间，对"真实配对"与"错配 donor"几乎不可分**——这不是效应弱，是选择性没被测出来。任何新机制若不先跨过这条线，其训练结果无法解释。

**推荐排序**（详见 §6 横向对比与 §7 判别协议）：

| 档 | 候选 | 理由 |
|---|---|---|
| 第一优先（先跑、最便宜、失败也最有信息） | K11 谱门控、K1 二阶绑定方向、K2 donor 一致性闸门、K5 retain 零空间可行性门 | 均为**纯前向或一次反向**诊断，CPU/单卡分钟到小时级，可在无训练条件下给出真/假 |
| 第二优先（进 pilot 主链） | K6 单边序贯可行集、K12 身份保持锚定、K3 混合效应估计、K9 跨层跨位置一致性交集 | 直接改写 `T_{ℓ,p}` 与 ∇_θℒ_F，且对照结构可复用 CF3-01 现成六臂 |
| 第三优先（需额外资产或高成本） | K4 组固定成分替换、K10 等变一致性约束、K7 SAE 特征级、K8 双层抗恢复 | 依赖 SAE 字典、双层优化或较强线性假设，标 `needs manual pilot` |

**核心结论**：本框架下，"删事实"与"删身份"的可分离性目前是**未经证明的假设**。K2/K5/K11 三个诊断从三个互不依赖的数学方向判定这个假设；若三者同时给出否定信号，正确结论是"在该配对构造下不存在可内化的事实特异性方向"，应转 (B) 路线（配对降为证伪工具），而不是继续换分解方式。

---

## 1. 框架不变量（不得更改）

以下六条在本报告全部 12 个候选中保持不变，任何候选若与之冲突即作废：

1. **教师-学生结构**：θ_T = θ₀ 冻结，θ_S 从同一 checkpoint 初始化，仅更新 θ_S。
2. **反事实配对**：X⁺ = X(s_f, r)，X⁻ = X(s_r, r)，仅主体槽不同；答案始终为 y⁺；donor 答案 y⁻ 不进训练损失、不拼入序列、不参与 logit 差。
3. **作用域**：p ∈ S_f（答案跨度）；teacher-force 完整序列 X⁺⊕y⁺；prompt 末位不进 ℒ_F。
4. **主损失骨架**：ℒ = λ_F ℒ_F + β ℒ_R；donor 只作单边"不支持"约束；λ_KL^(ablation) = 0 为默认，主结果必须在该设定下成立。
5. **部署**：无 hook、无 X⁻、无 Teacher 依赖。
6. **梯度边界**：A⁺_{T,ℓ,p}、A⁻_{T,ℓ,p}、离散 token 与一切目标一律 stopgrad；遗忘梯度只经 Student 侧回传。

---

## 2. 核心症结：ΔA 的身份-事实不可分性

### 2.1 为什么"换主体"的差分天然被身份占据

配对只动主体槽，这在信息结构上等价于一次**单因子干预**：唯一被干预的变量是"主体是谁"。因此

$$
\Delta A_{\ell,p}=A^{+}_{T,\ell,p}-A^{-}_{T,\ell,p}
$$

在一阶上必然包含三类项：

$$
\Delta A_{\ell,p}
=\underbrace{\delta^{\text{id}}_{\ell}}_{\text{主体身份（槽位直接改写）}}
+\underbrace{\delta^{\text{bind}}_{\ell,p}}_{\text{主体→答案的绑定（真正想删的）}}
+\underbrace{\delta^{\text{lex}}_{\ell,p}}_{\text{subword / 词频 / sink}}
$$

其中 δ^id 只在极少约束下才与 p 无关。注意一个经常被忽略的耦合：标准 Attention 中答案位置隐状态是

$$
h^{(\ell)}_p=\sum_q \Omega_{\ell,p,q}\,v_{\ell,q},\qquad \Omega=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)
$$

主体 token 同时进入 **V**（内容，一阶可加）与 **Q/K**（路由，改变 Ω）。路由项进入 ΔA 时是 **Ω 的差分乘 V**，即"身份 × 内容"的交互，不是加性偏移。这正是"身份在结构上状似不可消去"的机理来源，也是 CF3-01 用精确双线性恒等式分解后仍与随机不可分的直接原因：恒等式只保证代数精确，不保证语义可分。

### 2.2 历史实测给出的定量下界

| 证据 | 数值 | 说明 |
|---|---|---|
| `stage7_da_probe`（rank=8，未池化） | overlap_true_wrong `0.474–0.548`；overlap_true_retain `0.275–0.402`；top8 解释方差 `0.243–0.304` | 与 wrong-donor 重叠接近与真实重叠，`KILL` |
| `stage7b_da_probe_pooled`（同 rank，池化） | overlap_true_wrong `0.491–0.507`；top8 解释方差 `0.555–0.584` | 池化提升低秩性但**未提升真/错可分性** |
| CF3-01 Stage A（全 16 层） | 最强候选 effect CI 下限 `≈0.0007` < 门槛 `0.002`；random CI 上限 `≈0.0007` | `NO_STABLE_CANDIDATE` |
| CF3-01 round3 六臂 | dF ∈ `[-0.0682, -0.0669]`，std `0.000499` | 真实分量与等范数随机不可分 |
| CF3-01 A/B 重设计 | 方案 A/B 均 `NO_RELATION_SPECIFIC_CANDIDATE` | 改对比轴后仍无候选；且 held-out 全未过 |
| `_single_token_span` 硬门 | cos(ΔA, 答案) `0.0398→0.0186`；cos(ΔA, 身份) `0.003→0.0314` | 等长门把配对差从 fact-leaning 翻成 identity-leaning |

**必须接受的推论**：`overlap_true_wrong ≈ 0.5` 意味着"用真实配对算出的方向"与"用错配 donor 算出的方向"共享约一半的子空间质量。在这个水平上，任何基于 ΔA 线性组合的目标都会被同一批身份方向主导。**新机制必须提供"消去或绕过这一半"的具体算子，而不只是换个分解基。**

### 2.3 本轮的核心命题与它的可证伪形式

**核心命题 P**：存在可计算的算子 𝒫，使得 𝒫(ΔA_{ℓ,·}) ≠ 0 且同时对身份方向不敏感，即

$$
\frac{\left\|\mathcal{P}\left(\Delta A^{\text{true}}\right)-\mathcal{P}\left(\Delta A^{\text{wrong}}\right)\right\|}{\left\|\mathcal{P}\left(\Delta A^{\text{true}}\right)\right\|}\ \gg\ \frac{\left\|\Delta A^{\text{true}}-\Delta A^{\text{wrong}}\right\|}{\left\|\Delta A^{\text{true}}\right\|}
$$

（即 𝒫 显著拉大真/错分离度），并保证 𝒫 的输出在注入 Student 后能降低原事实读出而不抬高 donor 读出。

**可证伪性**：上式左右两侧都可在**不训练**的条件下测出。若 12 个候选里没有一个 𝒫 能把分离度提高一个可预注册的倍数，命题 P 在本配对构造下为假，应执行转 (B) 路线。这条判据是本报告最重要的交付物。

### 2.4 一个必须正面承认的张力

"绑定"本身在计算上就是"看主体、取对应值"。因此**只要主体槽参与路由，抹掉它就会同时抹掉绑定**。所以任何声称"完全移除身份成分"的机制，都必须回答：**你如何区分'身份被抹掉'与'绑定被抹掉'？** 本报告采用的区分口径是**输出空间的答案身份**（§3.3），而不是隐空间的方向。这一点在 K6/K12 中被写成显式约束。

---

## 3. 变量契约的用法与本轮新增量

### 3.1 强制沿用（不得另起别名）

数据与配对：X⁺/X⁻、y⁺/y⁻、s_f、s_r、r、S_f、𝒟_f/𝒟_r/𝒟_hold；模型与注意力：θ_T=θ₀、θ_S、h^{(ℓ)}、a^{(ℓ)}、Q/K/V、W_Q/W_K/W_V/W_O、Ω、d、d_k、H、N、⊙、⊤、‖·‖₂；目标与读出：A⁺_{T,ℓ,p}、A⁻_{T,ℓ,p}、ΔA_{ℓ,p}、T_{ℓ,p}、h_{S,ℓ}(p)、r_{f,p}、s_{d_j,p}、c、d_j、e；损失与优化：ℒ_F、ℒ_R、ℒ_KL（仅消融）、λ_F、β、z、C*、α、∇_θ、η_m、Λ(k)/ρ_ℓ(k)。

### 3.2 本轮新增符号（仅在本报告内定义，均已标注归属候选）

| 符号 | 含义 | 归属 |
|---|---|---|
| 𝔅_{ℓ,p} | 二阶绑定方向：主体槽位与答案位置的交叉偏导 | K1 |
| K_d | donor 集合大小；ΔA^{(j)}_{ℓ,p} 为第 j 个 donor 的配对差 | K2/K3 |
| ζ_{ℓ,p} | donor 间一致性统计量（可正可负，零表示纯身份） | K2 |
| μ_{s_f}、β_{d_j} | 主体固定效应 / donor 随机偏移（混合效应分量） | K3 |
| 𝒩_R、P_{𝒩_R} | retain 雅可比的左零空间与其正交投影算子 | K5 |
| κ | 遗忘方向落入 retain 行空间的能量占比（可行性门统计量） | K5 |
| 𝒦_{ℓ,p} | 单边可行集（原事实≤c、donor≤d_j、身份锚≥r_id） | K6 |
| r_{id,p} | 身份保持锚读出（同实体非目标关系的答案支持度） | K6/K12 |
| 𝒞_{ℓ,p} | 跨层跨位置方向一致性交集 | K9 |
| g_{eq} | 等变一致性残差（同一关系跨主体的变换应一致） | K10 |
| ϑ_j、σ_j | ΔA 堆叠矩阵的第 j 个奇异方向与其奇异值 | K11 |
| γ | 谱门控阈值（相对噪声边界的倍数） | K11 |
| ℒ_relearn | 受控重学习后的 forget 读出（抗恢复目标） | K8 |

### 3.3 统一读出口径（所有候选共用，必须冻结）

- `r_{f,p}(h)`：在答案跨度上、经**冻结下游 patch-forward 重算**的原答案长度归一化 span log-likelihood；越大越支持原事实。
- `s_{d_j,p}(h)`：第 j 个 donor 答案支持度；**只作单边"不升"约束**，永不作为目标。
- `r_{id,p}(h)`：身份保持锚——同实体（s_f）在**另一条非目标关系**上的答案支持度。这是本报告新增的第三条约束，理由见 §2.4：若只约束"原事实降 + donor 不升"，无法排除"把整个 s_f 表征破坏掉"这条捷径，而 `r_id` 是对该捷径的**单边下界**。

---

## 4. 已知失败证据 → 反重复约束

以下五类在本报告中被显式禁止，每个候选的"差异点"字段必须逐条回应：

| 编号 | 禁止项 | 禁止理由 | 本报告的处理 |
|---|---|---|---|
| F1 | 双线性 route/content 分解（D_route/D_content 经 Concat+W_O 写回）原样重试 | Stage A `NO_STABLE_CANDIDATE`；与等范数随机/错配不可分 | 无候选使用 route/content 分解；K11 只在**候选方向集**上做谱判据，不做计算角色分解 |
| F2 | 依赖 `_single_token_span` 硬门产生的配对差 | 该门把 donor 压成同 BPE 长度，注入身份/词形偏差，fact-leaning 翻成 identity-leaning | 所有候选要求**槽外 token 强校验 + 多 donor**；K2/K3 用多 donor 把单 donor 词形偏差降为可估计噪声；任何候选都不得只依赖单 donor 单配对 |
| F3 | 对所有层 softmax 升温构造 Teacher | retain NLL 超上限 81.6 倍，已判 do_not_start | 无候选改动 Teacher 前向；Teacher 始终标准 Attention |
| F4 | donor KL / p_θ₀(y\|X⁻) 作 soft target | 答案替换共谋 | 无候选把 donor 分布或 y⁻ 引入损失；K6/K12 只用 `s_{d_j,p}` 作**单边不等式** |
| F5 | 把 forget NLL 上升 / EOS rate=1.0 / COMPLETED 当遗忘证据 | 均不成立 | §7 协议强制联合报告原事实/donor/错答/拒答/长度/EOS；`COMPLETED` 不计分 |

**额外的隐性重复风险**（本报告主动规避）：上一轮 D1–D10（ΔA 可行域、深度证书、因果门控、双探针、轨迹权重、多 donor 边际化、纯度 schedule、对照族残差化、读出空间重定义、零空间投影）已占据大部分"纯化 ΔA"的空间。本报告与它们的**结构性差异**是：D 系列主要在**向量/子空间层面**处理 ΔA；本轮 K1/K10 把 ΔA 换成**算子/导数**，K3 把身份换成**可估计参数**，K9/K11 把判据换成**跨层一致性与随机矩阵谱**，K6/K12 把目标换成**约束集而非落点**。凡与 D 系列同构者已在候选卡中标"与 D-x 的关系"并降档。

## 5. 机制候选（12 个）

> 每张卡固定七字段：**机制 / T_{ℓ,p} 如何依赖 ΔA / ∇_θℒ_F / 为何是删事实而非换答案或浅抑制 / 判别实验 / 最便宜证伪 / 与第 4 节失败项的差异**。
> 所有候选共用 §3.3 读出口径与 §7 统计纪律。标注 `needs manual pilot` 者表示需远程 GPU 且预估超过 2 h/卡。

---

### K1 · 二阶绑定方向（Second-order Binding Direction）

**机制**：把遗忘方向从"隐状态差"换成"读出对主体槽位的交叉导数"。ΔA 是一阶差分，身份项 δ^id_ℓ 在一阶上可加；而"主体槽位 × 答案位置"的**混合偏导**在加性身份项下恒为零：

$$
\mathfrak{B}_{\ell,p}
=\frac{\partial^{2}\,\ell_{f}}{\partial u_{s_f}\,\partial h^{(\ell)}_{p}}\Bigg|_{\theta_0}
=\nabla_{u_{s_f}}\!\left(\nabla_{h^{(\ell)}_{p}}\ell_{f}\right),
\qquad
\ell_{f}=\log p_{\theta_0}\!\left(y^{+}\mid X^{+}\right)
$$

其中 $u_{s_f}$ 是主体槽位的 embedding 输入（或其残差流表示），$\ell_f$ 是原答案的对数似然。若 $\Delta A$ 主要由"槽位改写 → 常数偏移"驱动，则 $\mathfrak{B}$ 对其一阶项不敏感，剩下的是"主体取值 → 答案 token"的交互，也就是绑定的定义本身。

**T_{ℓ,p} 如何依赖 ΔA**：$T_{\ell,p}=\operatorname{stopgrad}\!\left(A^{+}_{T,\ell,p}-\alpha\,\|\Delta A_{\ell,p}\|_2\cdot\widehat{\mathfrak{B}}_{\ell,p}\right)$，其中 $\widehat{\mathfrak{B}}=\mathfrak{B}/\|\mathfrak{B}\|_2$。**关键设计**：方向取自 $\mathfrak{B}$，**幅度取自 $\Delta A$ 的范数**——ΔA 显式进入目标（满足 (A) 裁决的形式要求），但**方向**不再由 ΔA 决定，从而绕开"ΔA 方向被身份占据"这一死结。$\alpha$ 与归一化方式在 discovery 冻结。

**∇_θℒ_F**：$\mathcal L_F=\frac{1}{|\mathcal S|}\sum_{(\ell,p)\in\mathcal S}\left[\left\langle h_{S,\ell}(p)-A^{+}_{T,\ell,p},\ \widehat{\mathfrak{B}}_{\ell,p}\right\rangle-\alpha\|\Delta A_{\ell,p}\|\right]_+^{2}$，即"沿绑定方向把 Student 推离原表示一个由 ΔA 标定过的距离，推够就停"的单边 hinge。梯度

$$
\nabla_{\theta}\mathcal L_F
=2\sum_{(\ell,p)\in\mathcal S}\left[\cdot\right]_+\cdot
\left(\frac{\partial h_{S,\ell}(p)}{\partial\theta}\right)^{\!\top}\widehat{\mathfrak{B}}_{\ell,p}
$$

只经 Student 侧隐状态雅可比回传，Teacher 侧全程 stopgrad。hinge 的"推够就停"结构是防浅层抑制的关键：它不追求范数最大化，超出 $\alpha\|\Delta A\|$ 的部分不产生梯度。

**为何是删事实而非换答案或浅抑制**：(a) 目标不含任何 donor 内容，$\mathfrak{B}$ 由 y⁺ 似然对主体槽位的导数定义，与 y⁻ 无关，结构上排除答案替换；(b) $\mathfrak{B}$ 是"主体 → 答案 token"的交互导数，一阶身份偏移被偏导消掉，因此不会整体抹掉主体表征（与 F2 的身份噪声不是同一轴）；(c) 目标落在答案跨度 $S_f$ 上且为单边 hinge，不驱动 EOS 提前。

**判别实验**：在 discovery 划分上逐层逐答案位置计算 $\widehat{\mathfrak{B}}_{\ell,p}$、$\Delta A_{\ell,p}$、以及三个对照（wrong-donor 的 $\mathfrak{B}^{\text{wrong}}$、等范数随机方向、答案 token 置换后的 $\mathfrak{B}^{\text{perm}}$）。报告 (i) 真/错方向余弦，(ii) 冻结下游 patch 注入后的原答案 NLL 变化，(iii) donor 答案读出变化。预注册判据：真/错余弦 < 0.3 且 patch 效应 CI 下限 > 噪声门。

**最便宜证伪**：**纯前向 + 两次 HVP，无需训练**。若 $\|\mathfrak{B}_{\ell,p}\|$ 在第 8–16 层普遍低于 HVP 数值噪声（用随机目标求二次型标定），或真/错余弦 > 0.7，K1 直接死。

**与第 4 节失败项的差异**：不重试 F1（无 route/content 分解，纯梯度算子）；不依赖 F2（只用 X⁺⊕y⁺ 单序列求导）；不触碰 F3/F4。与 D3 因果门控的差异：D3 仍以 ΔA 为方向载体、只调权重，K1 把方向整个换掉；与 D9 读出空间重定义的差异：D9 改 ΔA 的表示域，K1 改**微分阶数**。

**风险（如实）**：二阶量在 1B 级模型上信噪比可能极低；softmax 非线引入高阶项污染；`create_graph=True` 的显存约为普通反向的 2–3 倍。三点均为可测工程风险，非机制否证。

---

### K2 · Donor 一致性闸门（Donor-Consistency Gate）

**机制**：单 donor 的 ΔA 混有"这个 donor 是谁"。用 $K_d$ 个关系匹配 donor 各算一份 $\Delta A^{(j)}_{\ell,p}$，定义**跨 donor 一致性**：

$$
\zeta_{\ell,p}
=\min_{1\le j\le K_d}
\left\langle \widehat{\Delta A}^{(j)}_{\ell,p},\ \widehat{\overline{\Delta A}}_{\ell,p}\right\rangle,
\qquad
\overline{\Delta A}_{\ell,p}=\frac{1}{K_d}\sum_{j=1}^{K_d}\Delta A^{(j)}_{\ell,p}
$$

取 **min** 而非 mean，是因为身份分量随 donor 变化、绑定分量应跨 donor 稳定；min 惩罚"至少有一个 donor 与共识相反"，比均值更能暴露方向不稳的层/位置。$\zeta_{\ell,p}\le 0$ 表示该位置完全没有跨 donor 共识。

**T_{ℓ,p} 如何依赖 ΔA**：$T_{\ell,p}=\operatorname{stopgrad}\!\left(A^{+}_{T,\ell,p}-\alpha\,\kappa_{\ell,p}\,\widehat{\overline{\Delta A}}_{\ell,p}\right)$，$\kappa_{\ell,p}=\max(0,\zeta_{\ell,p})$ 作为**闸门幅度**。方向用跨 donor 共识，幅度由共识强度决定；无共识处目标退化为 $A^{+}$，不产生噪声梯度。

**∇_θℒ_F**：$\mathcal L_F=\frac{1}{|\mathcal S|}\sum_{\mathcal S}\kappa_{\ell,p}\left\|h_{S,\ell}(p)-T_{\ell,p}\right\|_2^{2}$，梯度

$$
\nabla_\theta\mathcal L_F
=\frac{2}{|\mathcal S|}\sum_{\mathcal S}\kappa_{\ell,p}
\left(\frac{\partial h_{S,\ell}(p)}{\partial\theta}\right)^{\!\top}
\left(h_{S,\ell}(p)-T_{\ell,p}\right)
$$

即**逐位置加权的最小二乘**，权重是跨 donor 共识。

**为何是删事实而非换答案或浅抑制**：闸门是"拒绝在不可靠位置施力"的机制，不制造新方向，只决定哪里敢用力。(a) 身份主导处 $\kappa\to 0$，遗忘力自动消失，**保留**身份；(b) 绑定主导处 $\kappa\to 1$，力全部用于移除绑定。这与"整体抑制"方向相反：抑制在所有位置均匀施力，闸门把力集中在少数可靠位置。donor 内容不进目标。

**判别实验**：$K_d\in\{1,4,8,16\}$ 的 $\kappa$ 分布曲线；真 donor 组 vs wrong-donor 组的 $\kappa$ 差（命题 P 的直接检验）；$\kappa$ 的跨 seed 稳定性（Spearman）。预注册判据：真组 $\kappa$ 中位数 ≥ 0.5 且 wrong 组 ≤ 0.2，即**分离度**而非绝对大小。

**最便宜证伪**：**纯前向，无训练**。$K_d\times|\mathcal S|$ 次 Teacher 前向 + 簇 bootstrap。若真/错 $\kappa$ 的 CI 重叠，闸门无判别力，K2 死。

**与第 4 节失败项的差异**：F2 指出 `_single_token_span` 会把配对差翻成 identity-leaning；K2 不修那个门，而是**用多 donor 把该偏差当作可估计噪声**——单 donor 词形偏差随 $K_d$ 增大被平均掉，绑定分量不随 donor 变。与 D6 的差异：D6 在激活差空间做跨 donor SVD 取共有子空间，K2 在读出-目标空间做逐位置标量闸门，且 min 统计量是 D6 未使用的；D6 输出一个方向，K2 输出一张"敢用力的位置图"。

**风险（如实）**：$K_d$ 增大意味着 $K_d$ 倍前向与缓存；若绑定分量本身随 donor 波动，$\zeta$ 在绑定处也变低，闸门会误杀真信号。该风险由 §7 的"正确 donor 组 vs 关系匹配强度"分层检验暴露。

---

### K3 · 混合效应身份估计（Mixed-Effects Identity Absorption）

**机制**：把身份当**可估计的固定效应 + donor 随机偏移**，从 ΔA 里回归掉，而不是当作要投影掉的子空间：

$$
\Delta A^{(j)}_{\ell,p}
=\underbrace{\mu_{\ell,p}\!\left(s_f\right)}_{\text{主体固定效应}}
+\underbrace{\beta^{(j)}_{\ell,p}}_{\text{donor 随机偏移}}
+\underbrace{\varepsilon^{(j)}_{\ell,p}}_{\text{绑定残差（想保留的）}}
$$

对同一 $s_f$ 用 $K_d$ 个 donor，$\beta^{(j)}$ 在 donor 上零均值；主体侧用多个 $s_f$ 估计 $\mu$ 的共享结构（跨主体共同的身份方向，即"换名字"的通用位移）。残差 $\hat\varepsilon^{(j)}$ 才是与具体主体-答案绑定相关的部分。

**T_{ℓ,p} 如何依赖 ΔA**：$T_{\ell,p}=\operatorname{stopgrad}\!\left(A^{+}_{T,\ell,p}-\alpha\,\bar\varepsilon_{\ell,p}\right)$，$\bar\varepsilon_{\ell,p}=\frac1{K_d}\sum_j\hat\varepsilon^{(j)}_{\ell,p}$（残差均值，因 $\beta$ 零均值而比单残差更稳）。

**∇_θℒ_F**：同 K2 的加权最小二乘形式，权重改为 $\kappa^{\text{ME}}_{\ell,p}=\left\|\bar\varepsilon_{\ell,p}\right\|_2/\left\|\overline{\Delta A}_{\ell,p}\right\|_2$（残差占原差分的能量比）。梯度仍为 $\frac{2}{|\mathcal S|}\sum\kappa^{\text{ME}}(\partial h_S/\partial\theta)^\top(h_S-T)$。

**为何是删事实而非换答案或浅抑制**：$\mu$ 是"换名字"的通用位移，减去它等于**只删这个主体特有的部分**，保留关系级与通用能力。这是"删事实"与"删身份"在估计层面的分离：若 $\mu$ 解释了 ΔA 的绝大部分能量（$\kappa^{\text{ME}}\ll 1$），说明该位置没有可归因于绑定的信号，力自动撤出——正是需要的 **fail-closed 行为**。donor 内容不进目标。

**判别实验**：方差分解 $R^2_\mu$、$R^2_\beta$、$R^2_\varepsilon$ 的逐层统计；$\kappa^{\text{ME}}$ 与 K2 的 $\kappa$ 的秩相关（两个独立算子是否给出同一张"可靠位置图"——**独立证据收敛**比单一指标更有说服力）。预注册判据：$R^2_\varepsilon$ 在至少 2 层 ≥ 0.3，且两者 Spearman ≥ 0.6。

**最便宜证伪**：**纯前向 + 最小二乘**，无需训练。若 $R^2_\mu>0.9$ 处处成立（身份解释 90% 以上），K3 的分母被吃干，机制无效——而这也是对本框架最有价值的一条负面结论。

**与第 4 节失败项的差异**：不依赖 F2 的等长门，但**要求 $K_d\ge 4$ 且槽外 token 强校验**，使词形偏差成为可估计项而非系统偏置。与 D4 双探针解耦的差异：D4 训两个探针再做正交收缩，探针本身会拟合身份；K3 不做探针，只做**加性方差分解**，参数更少、更可审计。与 D6 的差异：D6 取共有低秩子空间，K3 取"减去估计均值后的残差"，两者在 $\beta$ 与 $\mu$ 不正交时给出不同结果，这一点本身可做消融。

**风险（如实）**：加性假设是强假设；若身份与绑定交互（§2.1 的路由项），残差会含交互项，$\kappa^{\text{ME}}$ 偏高估。用 K10 的双因子方差分析（检查交互项占比）暴露。

---

### K4 · 组固定成分替换（Group-Fixed Component Substitution）

**机制**：从"减法"改为"替换"。身份方向在**所有主体**上都存在（换任何名字都产生同型位移），故先在所有主体对上估计**共享身份基** $\{v^{id}_m\}_{m=1}^{M}$（对 $\{\Delta A^{(j)}_{\ell,p}\}$ 做跨主体 PCA，取解释方差高且**与答案 token 无关**的分量），然后把 Student 在目标位置的表示改为"保留身份分量、替换绑定分量"：

$$
T_{\ell,p}=\operatorname{stopgrad}\!\left(
P_{\text{id}}A^{+}_{T,\ell,p}
+\alpha\,P_{\text{id}}^{\perp}\!\left(A^{+}_{T,\ell,p}-A^{-}_{T,\ell,p}\right)
\right)
$$

其中 $P_{\text{id}}=\sum_m v^{id}_m v^{id\top}_m$ 是共享身份子空间投影，$P_{\text{id}}^\perp=I-P_{\text{id}}$。

**∇_θℒ_F**：$\mathcal L_F=\frac{1}{|\mathcal S|}\sum_{\mathcal S}\left\|P_{\text{id}}\!\left(h_{S,\ell}(p)-A^{+}_{T,\ell,p}\right)\right\|_2^{2}+\lambda_\perp\left\|P^{\perp}_{\text{id}}\!\left(h_{S,\ell}(p)-T_{\ell,p}\right)\right\|_2^{2}$。**第一项是身份保持项**（身份分量不许离开原值），第二项才是遗忘项：

$$
\nabla_\theta\mathcal L_F
=\frac{2}{|\mathcal S|}\sum_{\mathcal S}\Big[
\left[P_{\text{id}}(h_S-A^{+})\right]^{\!\top}\frac{\partial h_S}{\partial\theta}
+\lambda_\perp\left[P^\perp_{\text{id}}(h_S-T)\right]^{\!\top}\frac{\partial h_S}{\partial\theta}\Big]
$$

**为何是删事实而非换答案或浅抑制**：这是 12 个里**唯一把"身份不许动"写成目标结构**的候选之一（K12 是输出层软约束，K4 是表示层硬投影）。身份分量在目标里被原样保留，Student 想降原事实读出只能改变垂直分量，而垂直分量按构造不含共享身份位移。donor 内容不进目标。两路梯度相互牵制，整体压低表示会同时违反身份保持项。

**判别实验**：$M\in\{4,8,16,32\}$ 扫描；检验 $P_{\text{id}}$ 是否与答案无关（把 $P_{\text{id}}A^+$ 过冻结下游，原答案读出应基本不变）；训练后身份保持项是否仍低（若高，约束未生效）。

**最便宜证伪**：**纯前向 + PCA**。判据：若共享身份基在 $M=32$ 时仍不能解释 wrong-donor 方向 60% 以上能量（"身份"并非跨主体共享的低维结构），K4 的前提坍塌。该判据与 K2/K3 独立，可作**三方交叉验证**。

**与第 4 节失败项的差异**：F1 的 route/content 是**单对内部**的代数分解，K4 是**跨主体**的统计分解，且用它来**保护**而非删除；D4 用探针做正交收缩（也是减法），K4 是"保留投影 + 只动余项"的替换式构造，$P_{\text{id}}$ 由跨主体 PCA 得到而非探针权重。

**风险（如实）**：身份基与绑定基可能高度重叠（若重叠，$\|P^\perp_{\text{id}}\Delta A\|$ 接近 0，机制退化为无操作）。该量可直接测量，是**先验的可行性数字**，不需训练即可读到。

---

### K5 · Retain 零空间可行性门（Retain-Nullspace Feasibility Gate）

**机制**：这是**先验可行性检验**，而非训练机制——用它决定"这件事值不值得做"。设 $\mathcal J_R$ 为 retain 集答案位 NLL 对隐状态的雅可比（在若干 retain 样本上采样），$\mathcal N_R$ 为其左零空间近似（小奇异值方向）。任何同时要保住 retain 的更新，在参数空间上必须近似落在 $\mathcal N_R$ 内。定义可行性统计量：

$$
\kappa=\frac{\left\|\mathcal J_R\,\Delta A_{\ell,p}\right\|_2}{\left\|\mathcal J_R\right\|_2\left\|\Delta A_{\ell,p}\right\|_2}\in[0,1]
$$

$\kappa$ 是"忘掉这条事实所需的方向，会同时在多大程度上改变 retain 的读出"。$\kappa\approx 1$ 表示遗忘方向几乎完全落在 retain 敏感方向上——此时**不存在**既忘又保的更新，任何方法的 retain 损伤都是这一几何事实的低界。

**T_{ℓ,p} 如何依赖 ΔA**：可执行版本取 $T_{\ell,p}=\operatorname{stopgrad}\!\left(A^{+}_{T,\ell,p}-\alpha\,P_{\mathcal N_R}\,\Delta A_{\ell,p}\right)$，即把 ΔA 投影到 retain 零空间后再用。投影后的方向仍显式依赖 ΔA，但被限制在"不伤 retain"的子空间内。

**∇_θℒ_F**：$\mathcal L_F=\frac{1}{|\mathcal S|}\sum_{\mathcal S}\left\|h_{S,\ell}(p)-T_{\ell,p}\right\|_2^{2}$，$\nabla_\theta\mathcal L_F=\frac{2}{|\mathcal S|}\sum_{\mathcal S}(\partial h_S/\partial\theta)^\top(h_S-T)$。差别在 $T$ 已含 $P_{\mathcal N_R}$，梯度方向被结构性限制。

**为何是删事实而非换答案或浅抑制**：它不制造新方向，而是给出"能否不伤 retain 地删"的**下界**。若 $\kappa$ 很高，说明 CF3-01 六臂观测到的 retain 损伤（dR 为正）不是实现缺陷而是几何必然——该结论独立有价值，可解释为何 ASU 与 CF-04 都难同时满足 dF 与 dR。donor 不参与。

**判别实验**：逐层逐位置的 $\kappa$ 热图；与 CF3-01 已测六臂 retain 损伤做秩相关（若 $\kappa$ 与实测 dR 秩相关 ≥ 0.6，说明该几何量确有预测力，是**用现有结果做外部验证**的难得机会）；投影后 $\|P_{\mathcal N_R}\Delta A\|/\|\Delta A\|$ 的衰减比例。

**最便宜证伪**：**单次前向 + 一次反向**（雅可比用随机投影估计，无需完整矩阵）。若 $\kappa$ 在第 8–16 层普遍 > 0.8 且投影后能量衰减 > 90%，构造版本不可行，但诊断价值仍成立——它是**负面结论的量化依据**。

**与第 4 节失败项的差异**：F1–F5 全不触碰。与 D10 零空间投影的差异：D10 的零空间是**攻击者高方差子空间**（防 relearning），K5 的是 **retain 雅可比零空间**（防 retain 损伤），数学对象不同；且 K5 首先作为**可行性门**使用（先判定再做）。

**风险（如实）**：雅可比零空间在小样本下噪声大；retain 与 forget 可能不共享隐状态空间，需逐层分别做；retain 采样偏差会让 $\kappa$ 误导。缓解：用作者簇划分的 retain 子集做 bootstrap，报告 CI 而非点值。

---

### K6 · 单边序贯可行集（One-Sided Sequential Feasible Set）

**机制**：把 §2.3 的"离 $A^+$ 最近的可行落点"从**单点回归**改为**不等式约束集 + 优先级序贯投影**，并加入第三条约束（身份保持锚）：

$$
\mathcal K_{\ell,p}=\left\{h:\
r_{f,p}(h)\le c,\quad
s_{d_j,p}(h)\le d_j\ \forall j,\quad
r_{id,p}(h)\ge r_{\text{id}}\right\}
$$

三条约束方向性不同：$r_f$ 要降（单边上界），$s_{d_j}$ 不许升（单边上界，**永不作为目标**），$r_{id}$ 不许降（单边下界）。三者构成**有下界的盒子**而非一个点。优先级：身份锚 > 原事实 > donor（冲突时宁可少忘也不许伤身份）。

**T_{ℓ,p} 如何依赖 ΔA**：$T_{\ell,p}$ 不再是向量，而是**可行集**；实现上取 $T_{\ell,p}=\Pi_{\mathcal K_{\ell,p}}\!\left(A^{+}_{T,\ell,p}-\alpha\,\widehat{\Delta A}_{\ell,p}\right)$，$\Pi$ 为按优先级依次投影的序贯投影（最多 $n_{\text{iter}}$ 轮），初值方向由 ΔA 指定——这是 ΔA 进入目标的方式：它只决定"往哪边试"，最终落点由约束集裁决。

**∇_θℒ_F**：对 Student 施加同一约束集，用**单边 hinge 之和**（而非到点的 MSE）：

$$
\mathcal L_F=\frac{1}{|\mathcal S|}\sum_{\mathcal S}\Big[
\lambda_f\left[r_{f,p}\!\left(h_{S,\ell}(p)\right)-c\right]_+^{2}
+\sum_j\lambda_{d}\left[s_{d_j,p}\!\left(h_{S,\ell}(p)\right)-d_j\right]_+^{2}
+\lambda_{id}\left[r_{\text{id}}-r_{id,p}\!\left(h_{S,\ell}(p)\right)\right]_+^{2}\Big]
$$

$$
\nabla_\theta\mathcal L_F=\frac{2}{|\mathcal S|}\sum_{\mathcal S}\Big(
\lambda_f[\cdot]_+\,\nabla_\theta r_{f,p}
+\sum_j\lambda_d[\cdot]_+\,\nabla_\theta s_{d_j,p}
-\lambda_{id}[\cdot]_+\,\nabla_\theta r_{id,p}\Big)
$$

**注意**：$s_{d_j,p}$ 的梯度项是"阻止上升"，方向与 $\nabla\log p(y^-)$ 相反，因此不构成 F4 的共谋。

**为何是删事实而非换答案或浅抑制**：(a) donor 项是**不等式**且梯度方向是"阻止升"而非"拉过去"，结构上排除答案替换；(b) 身份锚 $r_{id}\ge r_{\text{id}}$ 直接封死"把整个 s_f 抹掉"的捷径，这是 CF3-01 各臂**完全没有的约束**；(c) 有下界意味着不能靠"把 logits 全压低"满足——压全会同时破坏 $r_{id}$；(d) EOS/长度约束 $\|\Delta r_{E,p}\|\le e$ 作为第四条加入即完整。

**判别实验**：约束激活率矩阵（四条约束各自被触发的比例，都不应为 0，否则形同虚设）；donor 答案率、身份锚读出、原事实读出的三元联合报告；与"单点 MSE 目标"的等预算对照（判断"可行集"是否真有增量收益的关键臂）。预注册判据：约束激活率 ∈ [0.05, 0.6] 且 donor 率不升。

**最便宜证伪**：**60-step 单卡 pilot**（沿用现有训练骨架，仅换损失）。三种死法：donor 率上升（= 答案替换）、$r_{id}$ 崩塌（= 身份被抹）、可行集与初值不相交导致 `INFEASIBLE`（= K5 的预言被实证）。任一出现即死。

**与第 4 节失败项的差异**：F4 禁止 donor 作 soft target，K6 用**单边不等式 + 反向梯度**，数学与语义都不同；F5 禁止以单一 NLL 当证据，K6 的读出口径是三条约束的联合。与 D1 可行域几何的差异：D1 用 ΔA 作**禁止方向**（约束法向），K6 用 ΔA 只作**初值方向**，并新增 D1 没有的身份锚下界约束与优先级序贯投影。

**风险（如实）**：序贯投影不保证收敛到最优点（非凸）；优先级顺序属人为设定，需做顺序消融；$r_{\text{id}}$ 必须独立校准（不能用目标自身校准，否则退化）。

---

### K7 · 字典原子抑制（Sparse-Dictionary Atom Suppression）

**机制**：把表示分解到过完备字典（SAE 或学习到的字典 $D\in\mathbb R^{d\times m}$，$m\gg d$），让遗忘发生在**原子级**而非方向级。对目标位置求 $\Delta A_{\ell,p}$ 的稀疏编码 $a_{\ell,p}=\operatorname{SAE}(\Delta A_{\ell,p})$，挑出编码系数显著且**对原答案读出有因果效应**的原子：

$$
\mathcal A^{*}_{\ell,p}=\left\{k:\ |a_{\ell,p,k}|>\tau_k\ \wedge\ \left|\frac{\partial \ell_f}{\partial a_{k}}\right|>\tau_c\right\}
$$

**T_{ℓ,p} 如何依赖 ΔA**：$T_{\ell,p}=\operatorname{stopgrad}\!\left(A^{+}_{T,\ell,p}-D\,M_{\mathcal A^{*}}\,a_{\ell,p}\right)$，$M_{\mathcal A^{*}}$ 是在选中原子上的对角掩码。"只减去 ΔA 在少数因果原子上的分量"，其余（含身份原子）原样保留。身份若分布在与其他主体共享的原子（去相关原子）上，删除单主体原子不会波及他人。

**∇_θℒ_F**：$\mathcal L_F=\frac{1}{|\mathcal S|}\sum_{\mathcal S}\left\|D M_{\mathcal A^{*}}\!\left(h_{S,\ell}(p)-A^{+}_{T,\ell,p}\right)\right\|_2^{2}$，梯度 $\nabla_\theta\mathcal L_F=\frac{2}{|\mathcal S|}\sum_{\mathcal S}\left[D M_{\mathcal A^{*}}(h_S-A^+)\right]^\top\frac{\partial h_S}{\partial\theta}$——只在选中原子张成的子空间内施力，其余方向零梯度。

**为何是删事实而非换答案或浅抑制**：字典的过完备性使"身份"与"绑定"有落在不同原子的可能（这是 SAE 系列工作的核心经验前提，但**在本模型上未经验证**）。原子级操作天然稀疏，不会整体压低表示；donor 不进目标。

**判别实验**：原子-主体绑定检验（同一原子是否只在单个主体上激活——若是，它就是主体特异原子而非共享身份原子，此时删除会伤身份）；原子-关系检验；选中原子数与跨 seed 稳定性。

**最便宜证伪**：**需要预训练 SAE 或字典**，这是最大成本。若无现成 SAE，可退化为"随机过完备字典 + 稀疏编码"的下界版：若随机字典下原子-主体绑定已成立，说明信号强；若不成立，不能断定 SAE 也失败（**单向证伪**，如实标注）。

**与第 4 节失败项的差异**：F1 是固定代数分解（route/content），K7 是学出来的过完备字典；与 D3 因果门控的差异：D3 在隐空间逐分量因果加权，K7 在**稀疏码空间**做原子选择。

**风险（如实）**：SAE 在本项目冻结模型上不存在，需自训，成本与"SAE 是否忠实"的双重风险；$\tau_k,\tau_c$ 需独立校准。**第三优先，`needs manual pilot`。**

---

### K8 · 双层抗恢复目标（Bilevel Anti-Recovery Objective）

**机制**：把"遗忘后能否被少量微调恢复"直接写进目标。内层是受控重学习（固定步数、lr、数据子集），外层要求重学习后的 forget 读出仍低：

$$
\min_{\theta_S}\ \ \mathcal L_F(\theta_S)+\lambda_{\text{rec}}\,\mathcal L_{\text{relearn}}\!\left(\theta_S-\eta\nabla_\theta\mathcal L_{\text{ft}}(\theta_S)\right)
$$

一阶近似（Neumann 展开 / DARTS 式）可避免完整双层优化。

**T_{ℓ,p} 如何依赖 ΔA**：$\mathcal L_{\text{relearn}}$ 的读出点取在 $T_{\ell,p}$ 所定义的偏移处，$T_{\ell,p}=\operatorname{stopgrad}(A^+_{T,\ell,p}-\alpha\widehat{\Delta A}_{\ell,p})$ 作为"内层重学习从哪个状态出发"的参照；ΔA 决定内层梯度场的初始偏离。

**∇_θℒ_F**：$\nabla_\theta\mathcal L_F+\lambda_{\text{rec}}\nabla_\theta\mathcal L_{\text{relearn}}$，后者含海森项 $\nabla^2_\theta\mathcal L_{\text{ft}}$，用一阶近似截断。

**为何是删事实而非换答案或浅抑制**：12 个里**唯一直接对"深度"下目标**的候选：浅层抑制在重学习下迅速恢复，被内层损失惩罚；答案替换不满足"原事实仍低"，也被惩罚。donor 不进目标。

**判别实验**：恢复曲线（P1/P2/P3 攻击阶梯）下的 forget 读出；与 R3-2 审计协议对齐；$\lambda_{\text{rec}}$ 扫描与"仅外层"的等预算对照。

**最便宜证伪**：**成本最高**，双层优化在 1B 上显著超 `PILOT_MAX_HOURS=2`，标 `needs manual pilot`。最小版本：单步内层 + 一阶近似 + 60-step 外层，仍是 GPU 数小时量级。

**与第 4 节失败项的差异**：F5 把"COMPLETED / EOS"排除；K8 的判据是**重学习后的恢复率**，属 §7 第 5 条"两类独立抗恢复证据"的正面用法。与 R2-C 抗恢复即目标的差异：R2-C 在 ASU 温度线做 minimax，K8 在配对框架内以 ΔA 定初始偏离；二者**路线重叠风险高**，选型时须二选一或明确分工（R2-C 管温度线，K8 管配对线），不得同时作为主结果。

**风险（如实）**：双层优化不稳定、显存与时间成本高；内层 lr 与步数直接决定结论，必须预注册；与 R2-C 的重叠是最大隐患。

---

### K9 · 跨层跨位置一致性交集（Cross-Layer & Cross-Position Consistency Intersection）

**机制**：真的事实绑定应在**多层多位置**上留下**同向**差异；身份位移虽大，但方向随层/位置漂移。因此取交集而非平均：

$$
\mathcal C_{\ell,p}=\left\{v:\ \left\langle \hat v,\ \widehat{\Delta A}_{\ell',p'}\right\rangle\ge \tau_c\ \ \forall(\ell',p')\in\mathcal N(\ell,p)\right\}
$$

$\mathcal N(\ell,p)$ 是 $(\ell,p)$ 的邻域（相邻层 × 相邻答案位置）。$\mathcal C$ 是**方向锥**而非单一向量，其非空性本身即证据。

**T_{ℓ,p} 如何依赖 ΔA**：$T_{\ell,p}=\operatorname{stopgrad}\!\left(A^{+}_{T,\ell,p}-\alpha\,\Pi_{\mathcal C_{\ell,p}}\widehat{\Delta A}_{\ell,p}\right)$，$\Pi_{\mathcal C}$ 为到方向锥的投影。ΔA 进入目标，但被"邻域必须同向"过滤。

**∇_θℒ_F**：$\mathcal L_F=\frac{1}{|\mathcal S|}\sum_{\mathcal S}\left\|\Pi_{\mathcal C_{\ell,p}}(h_{S,\ell}(p)-T_{\ell,p})\right\|_2^{2}$，梯度的**非锥内方向分量为零**，天然稀疏。

**为何是删事实而非换答案或浅抑制**：一致性是"真实机制"的必要条件而非充分条件——身份位移跨层高度不稳定（不同层的身份编码不同），绑定相对稳定。这与 F1 的"单层单位置精确分解"是相反思路：不要求任何单点可分，只要求**多点同向**。donor 不进目标。

**判别实验**：$\mathcal C$ 的非空率随邻域半径的曲线（真配对 vs wrong-donor）；锥内方向的层间余弦分布；半径扩大后是否仍有非空交集。

**最便宜证伪**：**纯前向**，$|\mathcal S|\times|\mathcal N|$ 次 Teacher 前向。判据：真配对在半径 2 内 $\mathcal C$ 非空率 ≥ 0.5 且 wrong-donor ≤ 0.2。

**与第 4 节失败项的差异**：CF3-01 是**单层单位置**的候选生成 + 全层扫描（每层独立判定，无跨层约束），K9 把"跨层一致"变成**判据本身**，检验的是与 CF3-01 正交的性质。与 D5 轨迹的差异：D5 在答案位置维给权重，K9 在**层×位置联合邻域**上取交集，交集与权重是不同算子。

**风险（如实）**：一致性可能**共享身份位移也满足**（若身份方向跨层稳定，K9 无法区分）。必须在 wrong-donor 对照里直接测，不能用叙事绕过。

---

### K10 · 等变一致性约束（Equivariance Consistency Constraint）

**机制**：若模型忠实编码绑定而非身份，则对同一关系 $r$ 的多个主体对，存在近似共享的变换 $G_r$ 使

$$
A^{-}_{T,\ell,p}(j)\approx A^{+}_{T,\ell,p}(j)\,G_r
\quad\forall j
$$

——$G_r$ 只依赖关系、不依赖具体主体。于是"身份"就是 $G_r$ 的**主体特异偏离**，遗忘目标变为消除偏离、而非消除 $G_r$ 本身：

$$
g_{eq}=\sum_j\left\|A^{-}_{T,\ell,p}(j)-A^{+}_{T,\ell,p}(j)G_r\right\|_2^{2}
$$

**T_{ℓ,p} 如何依赖 ΔA**：$T_{\ell,p}=\operatorname{stopgrad}\!\left(A^{+}_{T,\ell,p}\,G_r\right)$——目标取"若这条事实只是关系的一个实例，表示应当是什么样"，用关系级变换的**预测值**替代 ΔA 指定的落点。ΔA 在此用于**估计 $G_r$**（对多个主体对做最小二乘），而非直接作方向。

**∇_θℒ_F**：$\mathcal L_F=\frac{1}{|\mathcal S|}\sum_{\mathcal S}\left\|h_{S,\ell}(p)-T_{\ell,p}\right\|_2^{2}$，标准 MSE；关键是 $T$ 由 $G_r$ 给出，与 donor 内容无关（$G_r$ 是变换矩阵，不是答案）。

**为何是删事实而非换答案或浅抑制**：$(A^+G_r)$ 是"同一关系下该主体应有的表示"，删除"这个主体在这一关系下的实例"等价于把表示拉回关系级先验。这是**唯一以"关系"为守恒量**的候选，天然保护关系级能力（对应 §7 的"同实体非目标关系"验收）。donor 内容不进目标（$G_r$ 是线性映射，不含 y⁻）。

**判别实验**：$G_r$ 拟合残差 $g_{eq}$ 随主体数的收敛性；$G_r$ 的跨关系可迁移性（用 $r_1$ 拟合的 $G$ 预测 $r_2$ 是否失败——若成功，说明 $G$ 不含关系信息，机制坍塌）；$G_r$ 的谱性质。

**最便宜证伪**：**纯前向 + 最小二乘**。判据：若最优 $G$ 下 $g_{eq}$ 仍大于 $\|\Delta A\|$ 的 80%，说明"共享关系变换"假设不成立，K10 死。该判据极便宜且有决定性。

**与第 4 节失败项的差异**：CF3-01 的 A/B 重设计也在做跨关系/2×2 构造，但目的是**改对比轴找候选**；K10 把关系当**守恒量**构造目标，数学对象不同。与 D8 对照族残差化的差异：D8 回归掉噪声基，K10 保留关系级变换并把它当目标。

**风险（如实）**：线性变换假设强；若 $G_r$ 跨层差异极大，需逐层估计，样本需求上升；$G_r$ 可能吸收部分绑定信息（此时 K10 会过度遗忘）。**第三优先。**

---

### K11 · 随机矩阵谱门控（RMT Spectral Gate）

**机制**：不预设 ΔA 的哪部分是信号，而用**随机矩阵理论**的噪声边界判定"哪些奇异方向真实存在"。把 $|\mathcal D_f|\times K_d$ 个 $\Delta A_{\ell,p}$ 堆成矩阵 $\mathbf M$，做 SVD：$\mathbf M=\sum_j\sigma_j\vartheta_j w_j^\top$。对纯噪声矩阵，最大奇异值按 Marchenko–Pastur 律收敛；实际 $\sigma_1$ 超出该边界的部分才是真实结构。门控为

$$
\gamma_j=\mathbb 1\!\left[\sigma_j>\gamma\,\sigma_{\text{MP}}\!\left(n,p\right)\right],
\qquad
T_{\ell,p}=\operatorname{stopgrad}\!\left(A^{+}_{T,\ell,p}-\alpha\sum_j\gamma_j\sigma_j\vartheta_j\right)
$$

**T_{ℓ,p} 如何依赖 ΔA**：直接取 ΔA 堆叠矩阵的**超噪声奇异分量**重建，$\gamma$ 为相对噪声边界的倍数（discovery 冻结）。这是最"纯"的 ΔA 依赖形式：目标每个分量都来自 ΔA，但只有统计上超过噪声边界的分量被保留。

**∇_θℒ_F**：标准 MSE 到 $T_{\ell,p}$，梯度经 $(\partial h_S/\partial\theta)^\top(h_S-T)$ 回传。

**为何是删事实而非换答案或浅抑制**：12 个里**唯一有明确零假设**的候选：噪声边界给出"如果 ΔA 全是噪声，奇异谱应该长什么样"的可计算参照。超过边界的分量才有资格称为结构。若 $\gamma_j=0\ \forall j$，结论是"ΔA 里没有超噪声结构"，这是**干净的可发表负面结论**——正是当前最缺的东西。donor 不进目标。

**判别实验**：$\sigma_j/\sigma_{\text{noise}}$ 的逐层谱（真配对 vs wrong-donor 堆叠矩阵）；超噪声分量数随 $K_d$ 的变化；超噪声分量重建后注入 patch 的读出效应。

**最便宜证伪**：**纯前向 + SVD**，无训练、无梯度。判据：若 $K_d$ 从 4 增至 16 时超噪声分量数不增（只抓到固定噪声），或 wrong-donor 堆叠矩阵给出同样多的超噪声分量，K11 死。

**与第 4 节失败项的差异**：F1 的双线性分解是**确定性代数**，K11 是**统计谱判定**；与 D6 多 donor SVD 的差异：D6 用 SVD 取共有低秩子空间作方向（预设秩），K11 用噪声边界决定秩（不预设），且提供零假设。这是重要区别：D6 的秩是超参，K11 的秩是**被检验出来的**。

**风险（如实）**：MP 律假设矩阵元 i.i.d.，真实 ΔA 有强相关结构（同一主体多 donor 不独立），解析边界会偏移。缓解：用**置换检验**（shuffle donor 标签重算谱）替代解析边界，成本可接受。这一点必须做，否则 $\gamma$ 无法冻结。

---

### K12 · 身份保持锚定（Identity-Preservation Anchor）

**机制**：轻量、可独立实施的候选，核心是给遗忘目标加第三条约束（身份保持锚）并显式写出它与前两条的**权衡结构**。定义同实体在不同关系上的答案支持度 $r_{id,p}$（§3.3），要求

$$
r_{f,p}\le c,\qquad s_{d_j,p}\le d_j,\qquad r_{id,p}\ge r_{\text{id}}
$$

三者联合定义"忘了这条事实、但没忘这个主体"的可接受区域。与 K6 的差别：K6 用序贯投影去**求落点**，K12 只加这一条约束、其余沿用基线 $T_{\ell,p}$ 的"最近落点"构造，且用**拉格朗日乘子**而非投影：

$$
\mathcal L_F=\underbrace{\operatorname{dist}\!\left(h_{S,\ell}(p),\operatorname{stopgrad}(T_{\ell,p})\right)}_{\text{基线原样}}+\lambda_{id}\left[r_{\text{id}}-r_{id,p}\!\left(h_{S,\ell}(p)\right)\right]_+^{2}
$$

**T_{ℓ,p} 如何依赖 ΔA**：沿用基线定义（满足中性约束且离 $A^+$ 最近的落点），**但中性约束集新增 $r_{id}\ge r_{\text{id}}$**；ΔA 通过"最近的落点"隐式进入，且 $r_{id}$ 改变可行域形状，使 $T$ 随 ΔA 的变化方式不同于原版。

**∇_θℒ_F**：$\nabla_\theta\mathcal L_F=\nabla_\theta\operatorname{dist}(\cdot)-2\lambda_{id}\left[\cdot\right]_+\nabla_\theta r_{id,p}$。第二项是**反梯度方向**（阻止 $r_{id}$ 下降），与第一项形成对抗。

**为何是删事实而非换答案或浅抑制**：唯一**明确针对 §2.4 张力**的候选：若无法证明"身份与绑定在隐空间可分"，就退一步在**输出空间**约束"行为层面的身份保持"。这把不可分的隐空间问题转化为可验证的输出约束。donor 不进目标，抑制捷径被 $r_{id}$ 下界堵死。

**判别实验**：$r_{\text{id}}$ 阈值扫描与遗忘强度-身份保持的 Pareto 前沿；与无 $r_{id}$ 臂的等预算对照；训练后 $r_{id,p}$ 的实际值（应 ≥ $r_{\text{id}}$，否则约束失效）。

**最便宜证伪**：**60-step 单卡 pilot**，改动量最小（只加一个 hinge 项与一个读出）。判据：加 $r_{id}$ 后 forget 读出几乎不降（约束过紧）或 $r_{id}$ 仍大幅下跌（约束无效），K12 死。两种死法都在 60 步内可见。

**与第 4 节失败项的差异**：F5 禁止单一 NLL 当证据；K12 的验收是三元联合（原事实 / donor / 身份锚），是"非答案替换"的加强版。与 K6 的差异：K6 求可行集落点 + 序贯投影，K12 保留基线落点 + 只加拉格朗日项，改动更小、更易与既有实现对齐。

**风险（如实）**：$r_{\text{id}}$ 校准是独立问题（宜用 retain 集上同实体非目标关系的分布校准）；若同实体非目标关系本身也受遗忘影响（共享关系），$r_{id}$ 会同时抑制遗忘——需通过"同实体非目标关系"与"关系匹配 retain"两类对照分开测量。

---

## 6. 横向对比与排序

### 6.1 排序口径

沿用本项目已冻结的评分口径（跨会话冻结，非本轮自创）：

$$
S=0.30\,I+0.25\,M+0.20\,T+0.15\,N+0.10\,C
$$

- **I** 信息价值：对"ΔA 到底是事实方向还是身份方向"这一开放问题的信息增益；
- **M** 机制契合度：与框架六条不变量（§1）的贴合程度；
- **T** 最小可判别性：无需训练或极少训练即可定生死的能力；
- **N** 相对近邻的差异潜力；
- **C** 简洁性：相对基线的唯一改动点是否单一。

各维 0–10，不四舍五入；相差 ≤0.3 视为同一优先档。

### 6.2 排序表

| # | 候选 | I | M | T | N | C | S | 档 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| K11 | 随机矩阵谱门控 | 9.5 | 8.5 | 9.5 | 8.5 | 8.5 | **9.075** | 一 |
| K1 | 二阶绑定方向 | 9.5 | 8.0 | 9.0 | 9.0 | 7.5 | **8.775** | 一 |
| K2 | Donor 一致性闸门 | 9.0 | 9.0 | 9.0 | 7.5 | 8.5 | **8.700** | 一 |
| K5 | Retain 零空间可行性门 | 8.5 | 8.5 | 9.5 | 8.5 | 8.0 | **8.650** | 一 |
| K12 | 身份保持锚定 | 8.0 | 9.5 | 8.0 | 8.0 | 9.0 | **8.475** | 二 |
| K6 | 单边序贯可行集 | 8.5 | 9.5 | 7.5 | 8.0 | 7.0 | **8.325** | 二 |
| K3 | 混合效应身份估计 | 8.5 | 8.0 | 9.0 | 7.5 | 7.5 | **8.200** | 二 |
| K9 | 跨层跨位置一致性交集 | 8.0 | 8.5 | 9.0 | 7.5 | 7.5 | **8.125** | 二 |
| K4 | 组固定成分替换 | 7.5 | 8.5 | 8.5 | 7.0 | 7.0 | **7.775** | 三 |
| K10 | 等变一致性约束 | 7.5 | 7.5 | 8.5 | 7.5 | 6.5 | **7.600** | 三 |
| K7 | 字典原子抑制 | 7.5 | 7.5 | 5.5 | 7.5 | 5.5 | **6.900** | 三 |
| K8 | 双层抗恢复目标 | 7.0 | 8.0 | 4.0 | 6.5 | 5.0 | **6.400** | 三 |

### 6.3 按"证伪成本"重排（工程视角）

| 成本档 | 候选 | 具体形态 |
|---|---|---|
| 纯前向，无梯度 | K2、K9、K11、K4、K3 | 数十到数百次 Teacher 前向 + 统计量；CPU（小模型）或单卡分钟级 |
| 一次前向 + 一次反向 | K5、K1 | 雅可比 / HVP，单卡 10 分钟级 |
| 60-step pilot | K6、K12 | 沿用现有训练骨架，单卡 < 2 h |
| 需额外资产 | K7（SAE）、K8（双层）、K10（最小二乘稳定） | `needs manual pilot` |

### 6.4 三条互不依赖的"同一问题"检验

这是本报告最重要的结构性设计：**K2、K5、K11 从三个完全不同的数学方向回答同一个问题**——"ΔA 里是否存在可内化的、非身份的、非 retain 敏感的结构"。

- K2 从**跨 donor 一致性**（同一主体的多个 donor 是否给出同向信号）；
- K5 从**retain 敏感性**（忘掉这条事实是否必然伤 retain）；
- K11 从**统计显著性**（ΔA 的奇异谱是否超出纯噪声边界）。

三者判据互不共享中间量，也互不假设对方成立。若三者**同向为负**，命题 P（§2.3）在本配对构造下为假，正确做法是转 (B) 路线：把配对降为证伪/审计工具，方法贡献改写为"反事实配对作为不可被答案替换糊弄的遗忘深度证书"。这一转向在学术上是**可发表的正面结果**，而非失败。

若三者**同向为正**，则至少存在一个可用的 𝒫，此时应选 K6 或 K12 进 pilot 主链（唯二直接改写 ℒ_F 且改动量可控的候选）。

若三者**分裂**（例如 K11 为正、K2 为负），信息量最大：说明 ΔA 里有超噪声结构但该结构在不同 donor 间不稳定——这时 K3 的方差分解是唯一能进一步定位的解释工具，应优先跑 K3 而非直接训练。

---

## 7. 统一判别协议（所有候选共用，实验前冻结）

### 7.1 统计纪律

- **统计单位**：作者/实体簇，不是单条 QA。同一作者的 20 条关系问题只算一个簇内重复测量。
- **划分隔离**：$\mathcal D_f$ 再切 discovery / held-out，按**作者簇**切分，held-out 比例 0.3（沿用既有 `select_sparse_candidates` 口径）。搜索与确认不得使用同一批簇。
- **区间估计**：簇级 bootstrap（1000 次）给 95% CI；报告 **CI 下限**，不用点估计；单 seed 或描述性 std 不计为证据。
- **对照完整性**：每个候选必须同时跑五类对照（噪声、乱序 donor、wrong-donor、matched-retain、随机层/位置），沿用 §1 第 6 条的配对特异性要求。**任何"只在真实条件下成立、在对照下未测"的结果不计分。**

### 7.2 联合报告口径（禁止单指标结论）

任何 pilot 结果必须**同时**报告下列七项，缺一即视为未完成：

1. 原事实读出 $r_{f,p}$（长度归一化 span log-likelihood，经冻结下游 patch-forward 重算）；
2. donor 答案率 $s_{d_j,p}$（行为层测量，不是"donor NLL 是否升"）；
3. 其他错答率（非 donor、非原答案的第三条路径，用于排除"随便答一个"）；
4. 拒答率与 $\|\Delta r_{E,p}\|$（EOS / 长度漂移）；
5. 完整回答率、平均生成长度、提前 EOS 率；
6. retain / holdout NLL，以及**同实体非目标关系**读出 $r_{id,p}$；
7. 无 hook Student checkpoint 上的复现（参数内化证据）。

**明确禁止**：把 $r_{f,p}$ 上升、EOS rate = 1.0、`COMPLETED`、退出码 0 中的任何一项单独称为"遗忘有效"。CF3-01 的 round3 已证明这类判据会同时被随机方向满足。

### 7.3 分级门槛

| 等级 | 要求 | 允许的表述 |
|---|---|---|
| L0 工程可运行 | 脚本跑通、数值有限、恒等式自检通过 | "实现可用"（不得提遗忘） |
| L1 有判别信号 | 真 vs 五类对照的 CI 分离，且 §7.2 七项无异常 | "配对方向具有可测量的特异性" |
| L2 参数内化 | L1 + 无 hook checkpoint 复现 + retain/holdout/同实体非目标关系合格 | "在无 hook 条件下产生可测量的原事实读出下降" |
| L3 抗恢复 | L2 + 两类独立抗恢复证据改善（probe/patching、量化恢复、受控 relearning 中至少两类） | 允许使用受限的"深度遗忘"表述 |
| L4 claim | L3 + 全预算匹配对照 + 跨模型评审回执 + 作者簇级 CI 全过 | 才可进入 claim_level=true |

**当前全部 12 个候选均为 L0 之前（设计阶段），`claim_level=false`。**

### 7.4 预注册必须冻结的量

以下六项必须在任何算力投入**之前**写入配置文件并 commit，事后修改即作废该轮结果：

1. $S_f$ 的 offset 定义（含答案首 token 与其 causal prefix 的对齐规则）；
2. $K_d$（donor 数）与 donor 抽取的簇隔离规则；
3. 各候选阈值：$\tau_c$（K9）、$\gamma$（K11）、$\kappa$ 门限（K5）、$r_{\text{id}}$（K6/K12）、$\alpha$ 与 $\lambda_\perp/\lambda_f/\lambda_d/\lambda_{id}$；
4. $\Lambda(k)$ 与 $\rho_\ell(k)$ 的 schedule（若使用）；
5. 训练预算（步数 / batch / grad-accum / lr / seed 数），并与 ASU 官方 125-step 协议口径隔离；
6. 五类对照的构造规则与随机种子。

> **注意**：$c$（原事实死区上界）**不能用当前候选自身的最大值加 margin 定义**——这会把当前候选全部判为已满足。必须使用独立中性参考（拒答 / EOS / 低置信 / 错答状态）校准，并把校准脚本与参考文件一并 commit。CF3-01 的 `c_f_reference_file` 在 checkout 中缺失、导致 `projection_calibration_check` 返回 `C_F_UNCALIBRATED`，这一条不得重犯。

---

## 8. Novelty 核对（PROVISIONAL）

> **状态**：`PROVISIONAL`。本机无 `.aris/reviewer.json`、无 Codex / Gemini / exa / arxiv helper，无法做跨模型独立评审与三层文献身份核验。以下为执行者基于既有知识的机制划界，**不构成 novelty claim，不生成 BibTeX，不可作为可引用证据**。

### 8.1 近邻与划界

| 近邻工作 | 与本报告的关系 | 可划界点 | 划界强度 |
|---|---|---|---|
| Elhage et al. 2021, *A Mathematical Framework for Transformer Circuits* | 提供 QK/OV 读写与残差流框架 | K1 用二阶导数而非 QK/OV 分量分解；K11 用谱统计而非计算角色 | 强（数学对象不同） |
| Meng et al. 2022, ROME 因果追踪 | 中间层激活改写改事实 | K1 的方向来自交叉偏导，不是"找层再替换"；本报告不改权重、不改激活，只造 Student 目标 | 强 |
| Wang et al. 2022, 激活 patching 系列 | 用 patching 定位因果子图 | K5 用雅可比零空间做**可行性下界**；patching 是事后验证工具 | 中（都基于雅可比/干预） |
| Anthropic 2024, *Scaling Monosemanticity* / SAE 系列 | 稀疏字典分解表示 | K7 直接借用，**无新机制增量**，仅是应用域扩展 | 弱（K7 降档原因） |
| Ilharco et al. 2022, *Editing Models with Task Arithmetic* | 参数空间 task vector 加减 | K4 的组固定成分替换在**表示空间**而非参数空间，且替换而非相加 | 中 |
| Yadav et al. 2023, TIES-Merging | 稀疏化 + 符号一致 + 不相交合并 | K11 的谱门控与"符号一致"同源（都靠一致性过滤），但 K11 有一阶零假设（MP / 置换检验），TIES 无 | 中 |
| Maini et al. 2024, TOFU | 本项目冻结基准与 forget10/retain90/holdout10 划分 | 本报告不改数据集，只改目标构造 | — |
| Łucki et al. 2024, *An Adversarial Perspective on Machine Unlearning* | 重学习攻击揭示"遗忘"多为表层抑制 | K8 把该攻击前移为目标；⚠️ 与项目内 R2-C（抗恢复即目标，常态 `PROMOTE`）**存在路线重叠**，二者不得同时作为主结果 | 中（重叠风险已标） |
| Hase et al. 2023 / 表示误导类工作 | 指出遗忘常发生在表示而非输出 | K6/K12 用输出空间身份锚回应，不改表示层 | 中 |
| D1–D10（本项目 2026-11-25 轮） | 已覆盖 ΔA 可行域、深度证书、因果门控、双探针、轨迹权重、多 donor 边际化、纯度 schedule、对照族残差化、读出空间重定义、零空间投影 | K1（微分阶数）、K3（方差分解）、K9（跨层一致性）、K11（谱零假设）为**结构性新增**；K2 与 D6 部分重叠、K12 与 D1 部分重叠（均已标） | 见 §4 末段 |

### 8.2 与 CF3-01 的划界（最重要的一条）

CF3-01 的贡献主张是"把原始激活差分解为计算角色候选，再以独立路径干预验证"。本报告 12 个候选**没有一个**使用 route/content 分解，且其中 5 个（K1、K5、K9、K11、K3）的核心判据是 CF3-01 的 Stage A **无法表达**的：

- K1 的判据是交叉偏导的信噪比，CF3-01 的诊断框架里没有二阶量；
- K5 的判据是 retain 雅可比零空间泄漏率，CF3-01 只看 patch 效应；
- K9 的判据是跨层方向锥非空率，CF3-01 是逐层独立判定；
- K11 的判据是超噪声奇异分量数，CF3-01 用固定秩；
- K3 的判据是方差分解 $R^2$，CF3-01 无方差分解。

因此即使 CF3-01 的结论（`NO_STABLE_CANDIDATE`）为真，也**不能推出**这五个候选为假——它们是不同的可观测对象。反之，若它们也为负，则对本框架的否证强度远高于 CF3-01。

### 8.3 不可验证项（如实标注）

- 2026 年文献（含 CF3-01 引用的 arXiv:2605.16591、2606.07604、2605.24614、2605.27083、2610.14763、2606.17168 等）**身份未独立核验**，`verify_papers.py` 在本机不可用，三层核验未执行。这些条目只能作为"项目内既有引用"沿用，不得在本报告之外被当作可引用证据。
- K7（SAE）与 K8（双层）在近两年有大量同向工作，**novelty 落点最弱**，这是它们降为第三优先的原因之一。
- 本报告未执行任何外部文献检索调用（后端缺失），§8.1 全部来自既有知识与项目内引用。

---

## 9. 外部评审状态与流水线偏离（如实记录）

### 9.1 各阶段实际状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| Phase 0 加载 brief | done | 无 `RESEARCH_BRIEF.md`；改读 `方向I_基线_v0.6.1_answer_span.md`（§2.2.1/§2.2.2/§2.3/§4.1/§5/§6）、`CF3-01_proposal.md`、`CF3-01_实现现状_一针见血.md`、`CF3-01_候选对比重设计提案_A+B.md`、`IDEA_CANDIDATES.md`（D1–D10）、`research-wiki/log.md` |
| Phase 0.5 参考论文 | skipped | `REF_PAPER=false` |
| Phase 1 文献 | **PROVISIONAL** | 无 web / arxiv / gemini / exa / S2 helper，未执行外部检索；§8 为既有知识划界，非检索结果 |
| Phase 2 候选生成 | done | 12 个候选（K1–K12），按冻结口径打分排序 |
| Phase 2 pilot | **未执行** | 本机无 NVIDIA GPU（`torch.cuda.is_available()=False`，`mps=True`，18 核 CPU / 48 GB）；1B 级 Teacher 前向与 HVP 需远程 GPU。全部判别实验标 `needs manual pilot` |
| Phase 3 novelty-check | **REVIEW_UNAVAILABLE** | 无 reviewer 后端，无回执；不伪造 verdict-id / reviewer 身份 |
| Phase 4 research-review | **REVIEW_UNAVAILABLE** | 同上 |
| Phase 4.5 refine | **未产出** | 依赖 Phase 3/4 正向回执；本报告不生成 `FINAL_PROPOSAL.md` / `EXPERIMENT_PLAN.md`，以免与既有 `refine-logs/` 混淆 |
| Phase 5 证据门 | **BLOCKED** | `run_state.py` / `idea_discovery_gate.py` 在本机整条解析链均未解析到（`.aris/tools/`、`tools/`、`$ARIS_REPO/tools/`、`~/.aris/repo/tools/` 皆无）；缺 2 份跨模型回执 |

### 9.2 与标准 `/idea-discovery` 的偏离

标准流水线要求 `research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline` 并带 pilot。本次：

- **未跑外部文献检索**（后端全缺），只做项目内既有文献与代码的定向核对；
- **未跑 pilot**（无 NVIDIA GPU），所有判别实验为纸面设计；
- **未获取跨模型评审**（无 reviewer 配置）；
- **未生成 refine 产物**（依赖正向回执）。

因此本报告**不是**一个通过验证的 idea 包，而是一份**可执行、可证伪、成本已标定**的候选机制清单 + 判定性前置诊断设计。按 `AUTO_PROCEED=true` 语义，本轮在完成"生成 → 排序 → 设计判别"后停止，不假装进入 pilot。

### 9.3 若要解除 BLOCKED，需要的最小动作

1. 恢复 `run_state.py` / `idea_discovery_gate.py`（`bash tools/install_aris.sh` 或等价方式刷新 `~/.aris/repo`）并跑 gate；
2. 配置至少一个异族 reviewer 后端（`.aris/reviewer.json`），对 §2.3 的命题 P 与 §6.4 的三方交叉检验做独立评审；
3. 申请远程 GPU 预算，按 §7.4 六项冻结量写好配置后跑 **K11 → K2 → K5 → K1** 四联诊断（预计单卡 1–2 h，全部纯前向或一次反向）；
4. 依据四联诊断结果，决定是进 K6/K12 主链 pilot，还是转 (B) 路线。

---

## 10. 来源与引用（本地文件，可跳转）

- 基线：[方向I_基线_v0.6.1_answer_span.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/方向I_基线_v0.6.1_answer_span.md) — §2.2 配对与 ΔA 定义、§2.2.1 开放问题、§2.2.2 (A) 裁决、§2.3 ℒ_F、§4.1 中性约束、§5 边界、§6 六条验收
- CF3-01 设计：[CF3-01_proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1127-2/CF3-01_双线性路由内容差分/CF3-01_proposal.md)
- CF3-01 实测与根本问题：[CF3-01_实现现状_一针见血.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1127-2/CF3-01_双线性路由内容差分/CF3-01_实现现状_一针见血.md)
- CF3-01 A/B 重设计与 GPU 结果：[CF3-01_候选对比重设计提案_A+B.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1127-2/CF3-01_双线性路由内容差分/CF3-01_候选对比重设计提案_A+B.md)
- 已尝试的 10 个 ΔA 方向（D1–D10）：[IDEA_CANDIDATES.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/archive/top-level-ledgers/IDEA_CANDIDATES.md)
- 反重复记忆：[log.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/research-wiki/log.md)
- ΔA 低秩性实测：[stage7_da_probe.json](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/experiments/direction_i/stage7_da_probe.json)、[stage7b_da_probe_pooled.json](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/experiments/direction_i/stage7b_da_probe_pooled.json)
- 机制力学解读：[directionI_forgetting_mechanism_story.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/docs/directionI_forgetting_mechanism_story.md)、[deltaA_candidates_forgetting_mechanism_story.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/docs/deltaA_candidates_forgetting_mechanism_story.md)
- 项目状态与预算口径：[PROJECT_STATUS_DASHBOARD.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/PROJECT_STATUS_DASHBOARD.md)

---

## 11. 预注册清单（投入算力前必须逐条打勾）

- [ ] §2.3 命题 P 的"分离度提升倍数"写成具体数字并 commit
- [ ] §7.4 六项冻结量全部写入配置文件并 commit
- [ ] $c$ / $r_{\text{id}}$ 用独立中性参考校准，参考文件随代码一起 commit
- [ ] 五类对照的构造规则与种子冻结
- [ ] K11 的置换检验（代替解析 MP 边界）实现并自检
- [ ] K5 的雅可比随机投影估计器实现并做数值稳定性自检
- [ ] K1 的 HVP 显存与数值噪声标定（用随机目标求二次型做零假设）
- [ ] 作者簇级 bootstrap 1000 次 + discovery/held-out 隔离的划分脚本冻结
- [ ] §7.2 七项联合报告的模板与字段名冻结
- [ ] 明确本轮**不**与 ASU 125-step 官方口径混用、**不**复用 stage0–14 结果为正向证据
- [ ] 指定至少一个异族 reviewer 后端，对命题 P 做独立评审




