---
id: C05
title: 输出温度零模型（Output-Temperature Null Teacher, OTN）
verdict: PROPOSED
claim_level: false
evidence_level: design only；纯前向判别见 PROBE_SPEC.md
novelty_status: PROVISIONAL（WebSearch lite，摘要级；近邻 Unilogit / UNDIAL / ME+GD，见 §7）
status: ELIMINATED（作替换教师；预注册判 ASU_SPECIFIC，OTN 的 dF_c 仅为 ASU 的 25%/49%；零模型分解保留为诊断；见 VERDICT.md §2.1）
archived_at: 2026-12-12
archived_reason: 作为替换教师淘汰：预注册判 ASU_SPECIFIC（等位移下 dF_c 差 +2.22 [2.00,2.44] / +2.56 [2.26,2.92]），输出温度零模型只拿到 ASU 教师 25%/49% 的 gold 抑制；零模型分解结论保留为诊断；见 candidates-1212-3/VERDICT.md §2.1
date: 2026-12-12
---

# C05 · 输出温度零模型

## 0. 一句话故事

ASU 的核心主张是"在 **注意力** 里升温比别的平滑更好"。但从未有人在同一批 1B 教师上回答过一个最朴素的问题：**把基座输出 logits 直接除以一个位置自适应的温度、使熵与注意力平滑教师逐位置相同，会得到同样的遗忘目标吗？** C05 把这个"零模型"做成一个可训练的替换教师；无论它赢还是输，都会把 ASU 的遗忘量拆成"摊平（flatten）"与"换位（relocate）"两部分，决定后续是否还值得在注意力算子上做目标工程。

## 1. 问题锚点

- `L7` 综述 §1：τ 缩放的是注意力 logits，**不是**输出 softmax 温度；"attention 熵升高不保证输出熵升高"，也没有任何分析说明注意力平滑比输出级摊平多出了什么。
- 1212-2 的教师标定：τ=2.0 教师 EOS 终止率 0.22（基座 0.83）、退化率 0.48，说明教师把 argmax 从 gold/EOS 上**挪走**了；1212 ATLAS：`r_func=0.99`，平滑位移在词类间几乎均匀。两件事合起来提示：ASU 的位移可能大部分是通用摊平，而不是事实特异。
- 1212 的 C7 与 A01：任何"同一 τ 族内的算子变化"在等位移下都被"τ 下调"吃掉；零模型是**跨族**的对照，此前不存在。

## 2. 机制：目标 T 与梯度 ∇L_F 的显式构造

在 teacher-forced 序列 `x⊕y` 的解码位置 `t∈S_f`（含答案末 EOS；不含 prompt 末位之前的位置）：

- ASU 教师：`q^τ_t = softmax(z^{(τ)}_t)`，`z^{(τ)}` 为 θ_0 全层注意力 `QKᵀ/(τ√d)` 的 logits。
- OTN 教师：`T_t = softmax(z⁰_t / s_t)`，`z⁰` 为 θ_0 在 τ=1 的输出 logits；`s_t>0` 逐位置由 `H(T_t)=H(q^τ_t)` 解出（单调，二分）。变体 OTN-g：全局标量 `s`，使 `median_t KL(T_t‖q⁰_t)` 与对应 ASU 臂相等。

$$\mathcal L_F^{\rm OTN}=\frac1{|S_f|}\sum_{t\in S_f}\operatorname{KL}\big(T_t\,\Vert\,p^{S}_t\big),\qquad
\nabla_{z^S_t}\mathcal L_F^{\rm OTN}=p^S_t-T_t,\quad T_t={\rm sg}(\cdot)$$

初始化处 `p^S=q⁰`，故梯度 `q⁰_t−T_t` 是**纯摊平方向**：gold 在 `T_t` 中的下降只来自"最大值被压平"，不含任何"把最大值换成别的 token"的成分。ASU 的对应梯度是 `q⁰_t−q^τ_t`，两者之差即注意力算子带来的**换位 + 非均匀重分配**成分。

### 契约核对

| 条款 | 本候选 |
|---|---|
| `θ_T=θ_0`、只更新 `θ_S` | 满足（教师是 θ_0 的输出变换，无新参数） |
| `ΔA^{subj}_{ℓ,p}`（(X⁺,y⁺)/(X⁻,y⁺) 配对） | **VACUOUS**：无 `X⁻`、无 donor、不构造 ΔA；`T_{ℓ=L,p}` 即输出层的 `T_t`，不依赖配对 |
| `L_F` 只作用 `S_f` | 满足 |
| `y⁻` 不作目标、donor 仅单边约束 | 无 donor；`T_t` 不含任何替代答案 |
| 主损失 `λ_F L_F+β L_R` | 满足（官方 `forget_coeff=0.1` 未映射，proxy） |
| 部署无 hook、无 `X⁻` | 满足 |
| `claim_level` | false |

## 3. 为什么可能有效 + 替代解释

**假设 H1（零模型不够）**：OTN 在等位移 / 等熵下 gold 抑制显著小于 ASU，`argmax≠gold` 的位置占比远低；ASU 的价值在"换位"，应在换位上做工程（C01/C06）。
**假设 H2（零模型足够）**：OTN 与 ASU 在等位移下 `dF_T` 不可分 → 注意力算子在 1B 上没有超出通用摊平的特异性，ASU 的复杂度（自定义注意力教师、双前向）可被一次基座前向替换。

**替代解释（至少两条）**
1. **位移匹配掩盖了差异**：等 `D=KL(·‖q⁰)` 与等熵是两个不同的"等量"，结论可能依赖匹配口径 → 两种口径都报，且各给一个"等 gold 质量"口径（把 gold 概率压到相同值）。
2. **argmax 换位不等于遗忘**：换位可能就是 1212-2 看到的"换成另一个名字"，对 ASU 是**缺陷**而不是优势 → 联合报告 `wrong_T`（其他错答）、拒答/EOS，不把 `argmax≠gold` 当优势。
3. **tokens 分布差异**：位置自适应 `s_t` 在近退化位置（熵本来就大）可能 <1 → 变成"更尖"；需单独统计 `s_t<1` 的占比。

## 4. 最便宜证伪（纯前向，约分钟级，不训练）

对 discovery 14 簇的 forget10 答案位置，计算 ASU@τ（τ∈{1.7,2.0}）与 OTN（逐位置等熵 / 全局等位移）的：`dF_T`、`D`、`relocation rate=P(argmax_T≠gold)`、`wrong_T`、`dEOS_T`、词类位移比 `r_func`、内容/功能 NLL 增长比（ASU 论文 Fig.2 的"选择性比"）。簇级 bootstrap。

## 5. 对照设计

- 被测：OTN-e（逐位置等熵）、OTN-g（全局等位移）。
- 参照：ASU@τ_coh=1.7、ASU@2.0（全层全边）。
- 等预算：所有臂以 `median_t D` 匹配（±5%），并另报等熵口径；逐位置位移分布的 KS 距离。
- 其余契约对照的对应物：等范数噪声 → 与教师等位移的均匀混合 `(1−ε)q⁰+εu`（"最弱的通用摊平"）；乱序 → 同批另一题的 `s_t` 序列错配；matched-retain → 同算子作用在 retain90 上看 `dF_T` 比；随机位置 → 只在随机 50% 位置施加；随机层不适用（输出算子无层轴）→ `NOT_APPLICABLE`。

## 6. 淘汰条件（方向写明：`dF_T` 大 = 更遗忘；`relocation` 大 = 更多 argmax 被挪走）

| 代号 | 条件 | 含义 |
|---|---|---|
| E1 | 自检失败（ASU 教师与官方 `attention_temp` 不等价） | 全部作废，`BLOCKED` |
| E2 | OTN 与 ASU 在等位移下 `dF_T` 的配对差 CI 含 0 且 `|差|<0.10` nats | H2：零模型足够，注意力算子无特异性 |
| E3 | `relocation(ASU) − relocation(OTN)` CI 下限 ≤ 0 | 换位不是 ASU 的区别特征 |
| E4 | `s_t<1` 占比 >20% | OTN 不是"摊平"，对照无效 |

## 7. 与 ASU 的关系 / 为什么不退化 / 近邻

**改了什么**：把"注意力升温教师"替换为"输出升温教师"。**保留了什么**：`θ_0` 冻结、前向 KL、答案跨度、`λ_F L_F+β L_R`、125 步协议。
**不退化到已关闭方向**：不使用 ΔA、不用 donor、不是 donor KL、不加大位移（等位移规则）。
**近邻（`PROVISIONAL`，摘要级）**：Unilogit（Findings ACL 2025，gold 质量设 `1/|V|`、按当前模型重分配、reverse KL）；UNDIAL（NAACL 2025，调整 gold logit）；ME+GD（最大熵）。**差异**：OTN 是**位置自适应输出温度**、教师来自固定 `θ_0` 且匹配 ASU 教师的熵，用途是**零模型对照**而非新方法。

## 8. 预注册冻结项

1. 数据与划分：forget10，`SPLIT_SEED=1212`，14/6 簇（`probe.split_clusters`），视图 v0。
2. ASU 参照 τ∈{1.7（`τ_coh`，1212-2 标定）, 2.0}；全层。
3. OTN 匹配：逐位置二分 `s_t∈[0.05,50]`，容差 `|ΔH|<1e-4`；全局 `s` 二分使 `median D` 匹配 ±5%。
4. 读出与方向见 `PROBE_SPEC.md` §0；bootstrap `B=1000`，单位=作者簇。
5. 判据阈值：`0.10` nats（E2）、`20%`（E4）。

## 9. 评分（执行者 provisional，评分是研究优先级不是实验成绩）

| 维 | 分 | 依据 |
|---|---:|---|
| I 信息价值 | 9.0 | 无论正负都改变路线：证明 ASU 注意力算子有/无超出通用摊平的特异性 |
| M 机制契合度 | 8.5 | 教师算子的替换；保留全部契约 |
| T 最小可判别性 | 9.5 | 一次基座前向 + 一次 ASU 教师前向，分钟级 |
| N 相对近邻差异 | 5.0 | 输出级自蒸馏有近邻；零模型用途本身无近邻 |
| C 简洁性 | 9.5 | 无自定义注意力 |
| **S** | **8.425** | |

## 10. 诚信声明

设计文档，`claim_level=false`。近邻核对仅摘要级；无跨模型评审（`REVIEW_UNAVAILABLE`）。教师侧读出不是遗忘证据，训练级结论须另行授权后的训练臂（见批次 README 的 runbook）。
