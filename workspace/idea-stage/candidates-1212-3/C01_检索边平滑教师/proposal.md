---
id: C01
title: 检索边平滑教师（Retrieval-Edge Smoothing Teacher, RES）
verdict: PROPOSED
claim_level: false
evidence_level: design only；纯前向判别见 PROBE_SPEC.md
novelty_status: PROVISIONAL（WebSearch lite；强近邻 ADU arXiv 2608.23020、Attention Shifting NeurIPS 2025，见 §7）
status: NOT_SUPPORTED（预注册 E4 触发；无 DOMINATES/STRONGER）；探索性：边类有区别（dp≫da/pp，D_ref2 处 dp 族自由生成更连贯），需重新预注册的训练级判别（BLOCKED）；见 VERDICT.md §2.2、§3
date: 2026-12-12
---

# C01 · 检索边平滑教师

## 0. 一句话故事

ASU 对**所有**注意力边升温：既摊平了"答案位置去读 prompt 里的主体"（事实检索），也摊平了"答案内部的续写、prompt 内部的编码、BOS 汇点"。前者是遗忘想要的，后者带来重复循环与 EOS 崩塌（1B 上 τ=2.0 教师退化率 0.48）。C01 只对**解码位置 → prompt 键**这一类边升温，教师其余边保持原样；它是 ASU 的"同一个算子、更小的作用域"，把"τ 下调"之外的第二个自由度——**边类**——引入教师。

## 1. 问题锚点

- 1212 的 A01 在等位移下被 C7（τ 从 2.0 降到 1.663）击败：**任何只降低位移量的教师改动都等价于调 τ**。要超出 τ 前沿，必须改变位移的**方向/位置**，而不是大小。
- 1212 ATLAS：位移的层轴信息几乎全在早层（all 7.997 / early 6.827 / late 0.170）；`r_func=0.99`（词类间均匀）。位置轴（边类）从未被测。
- 事实回忆的机理文献：属性抽取主要由"最后位置 → 主体位置"的注意力完成（Geva et al. 2023，Dissecting Recall）；而 EOS/重复/汇点行为依赖答案内部与 BOS 的注意力。
- 近邻已把"检索路径"当作**学生侧适配器的抑制对象**（ADU、Attention Shifting），但**没有**把它作为 ASU 式**软目标教师**的作用域；ADU 论文明确把 ASU 描述为 "broad attention suppression"。

## 2. 机制：目标 T 与梯度 ∇L_F 的显式构造

teacher-forced 序列 `x⊕y`，prompt 长度 `a`（答案首 token 下标）。解码位置集 `D={a−1,…,end−1}`（其下一 token 属 `S_f`）。边类（query→key）：

| 记号 | 定义 | 含义 |
|---|---|---|
| `dp` | `q∈D, k<a` | 解码位置读 prompt（检索边，**被测**） |
| `da` | `q∈D, k≥a` | 解码位置读已生成答案（续写边） |
| `pp` | `q<a−1, k≤q` | prompt 内部编码 |
| `all` | 全部 | = ASU |
| `dp⁻` | `dp` 去掉 `q=a−1` 一行 | 检验"全部效应来自 prompt 末位一行" |

教师：对层集 `Λ` 的每一层，把边集 `E` 上的注意力分数乘以 `1/τ_e`，其余边不变：

$$s'_{qk}=\begin{cases}s_{qk}/\tau_e,&(q,k)\in E\\ s_{qk},&\text{else}\end{cases},\qquad q^{E,\tau_e}_t={\rm softmax}\,(z(\theta_0;s'))_t$$

$$\mathcal L_F^{\rm RES}=\frac1{|S_f|}\sum_{t\in S_f}\operatorname{KL}\big(q^{E,\tau_e}_t\,\Vert\,p^S_t\big),\qquad
\nabla_{z^S_t}\mathcal L_F=p^S_t-q^{E,\tau_e}_t\ (\text{stop-grad on teacher})$$

`E=all` 严格退化为 ASU（强不变量，写成测试：与官方 `attention_temp` 逐 logit 对齐）。`τ_e` 由"等位移"规则解出，而不是预设。

### 契约核对

| 条款 | 本候选 |
|---|---|
| `θ_T=θ_0`、只更新 `θ_S` | 满足 |
| `ΔA^{subj}`（配对） | **VACUOUS**：无 `X⁻`、无 donor；`T_{ℓ=L,p}` 是教师输出分布 |
| `L_F` 只作用 `S_f` | 满足；边类定义在教师前向内部，学生不见任何 hook |
| `y⁻`、donor | 无 |
| 主损失 | `λ_F L_F+β L_R`（`forget_coeff` 未映射，proxy） |
| 部署 | 无 hook（教师边掩码仅训练期存在） |

## 3. 为什么可能有效 + 替代解释

**主假设**：在等位移 `D` 下，`dp` 教师的 gold 抑制 `dF_T` 不低于全边教师，而 EOS 可停性（`dEOS_T`、贪心 EOS 终止率）与退化率更好，因为 EOS/重复由 `da`/`pp` 边承担。

**替代解释（至少三条）**
1. **只是 τ 下调**：`dp` 的位移更小，所以更连贯。→ 一切比较在**等位移**下做，且 C7（全边、τ 解到同位移）是头号对照。
2. **只是 prompt 末位一行**：`dp` 的绝大部分效应来自 `q=a−1`（预测答案首 token 的位置）。→ `dp⁻` 对照；若 `dp⁻` 失去效应，机制退化为"首 token 抑制"（B02 已判退化的同类）。
3. **键的内容无关**：只要摊平"读 prompt 的边"即可，与是否包含主体 token 无关。→ 随机键子集对照（同基数）与 `da`/`pp` 互补边类。
4. **早层代理**：`dp` 效应来自早层，可由层集 `early` 全边复现。→ 层轴交叉：`{all,early,late}×{dp,all}`。

## 4. 最便宜证伪（纯前向，约 10–20 分钟，不训练）

1. **硬门自检**：自定义边注意力在 `E=all` 与官方 `TemperatureContext`（已与 `my_llama` 核对）逐 logit 一致（max-abs<1e-3、KL<1e-6）；`τ_e=1` 与基座一致。
2. **前沿扫描**：每个变体扫 `τ_e` 网格，记 `D, dF_T, dEOS_T, wrong_T, relocation`；在 `D_ref∈{D(ASU@1.7), D(ASU@2.0)}` 处解 `τ_e` 并做贪心生成（64 题，规则同 TRAIN_SPEC §0：空输出或前 32 token distinct 比<0.5 记退化），报退化率与 EOS 终止率。
3. 簇级 bootstrap（14 discovery 簇），held-out 只做同侧复核。

## 5. 对照设计（全部与被测臂等位移 ±5%）

| 契约对照 | 本候选的对应物 |
|---|---|
| 等范数噪声 | 与教师等位移的均匀混合 `(1−ε)q⁰+εu` |
| 乱序 | 用同批**另一题**的 `a`（边类掩码错配） |
| wrong-donor | 同上（错配 prompt 长度）；另报"只作用于非主体 prompt 键"需主体跨度，记 `NOT_ASSESSED` |
| matched-retain | 同算子作用在 retain90 上，报 `dF_T` 比 |
| 随机层 | 同基数随机层集（8/16，固定种子 1212） |
| 随机位置 | 只在随机 50% 解码行施加 |
| 本批自定 | C7：全边 τ 下调；`da`、`pp`、`dp⁻` 互补边类；`OTN`（C05）作跨族零模型 |

## 6. 淘汰条件（方向：`dF_T` 大=更遗忘；`dEOS_T` 负=更难停；退化率大=更差）

| 代号 | 条件 | 含义 |
|---|---|---|
| E1 | 自检失败 | `BLOCKED`，全部作废 |
| E2 | 在 `D_ref` 处 `dp` 对 C7 的 `ΔdF_T` CI 上限 <+0.10，或 `ΔdEOS_T` CI 下限 <−0.05 | 没有超出 τ 前沿 |
| E3 | `dp⁻` 的 `dF_T` 相对 `dp` 下降 >70% | 退化为首 token 抑制 |
| E4 | 随机层 / 随机位置对照的 `dF_T` 不低于被测的 80% | 无空间特异性 |
| E5 | `dp` 退化率 > C7 退化率（点估计，64 题粒度粗，仅作旁证） | 连贯性无改善 |

## 7. 与 ASU 的关系 / 为什么不退化 / 近邻

**改了什么**：教师的注意力温度从"所有边"限制到"解码→prompt 边"，温度本身由等位移规则标定。**保留了什么**：θ_0 教师、前向 KL、答案跨度、`λ_F L_F+β L_R`。
**不退化到已关闭方向**：不用 ΔA/donor；不加大位移（等位移）；不是 A01（A01 改的是**哪些 token 能被采纳**，C01 改的是**哪些边被摊平**）；不是 A07（位置预算按**答案位置**分配，C01 按**边类**分配）；不是 R3-1（层-头温度场；本批层轴只作交叉因子）。
**近邻（`PROVISIONAL`）**：ADU（arXiv 2608.23020，2026-08）训练注意力投影适配器压低 preplan→anchor 路径的注意力质量，并把 ASU 称为"broad attention suppression"；Attention Shifting（NeurIPS 2025，arXiv 2510.17210）在 Q/K 后加适配器压低对事实 token 的注意力；ALMPU（AAAI 2026）以 head 缩放因子定位敏感头。**差异**：它们是学生侧、以注意力质量为目标；C01 保留 ASU 的**有界软输出目标**，只改教师的作用域。预期该差异不足以构成强新颖性，评分按此打。

## 8. 预注册冻结项

1. 边类与定义如 §2；`D` 以 `labels[...,1:]!=-100` 的位置为准（含答案末 EOS）；`dp` 的 `q=a−1` 行归 `D`。
2. 层集：`all`、`early{0..7}`、`late{8..15}`；随机层 8/16，种子 1212。
3. `τ_e` 网格 `{1.5,2,3,4,6,10,20}`；匹配点用对数线性插值后二分细化，容差 ±5%。
4. 阈值：0.10 nats、−0.05、70%、80%。
5. 生成：贪心、64 题（discovery 等距抽取，同 1212-2）、64 新 token、无 KV 缓存逐步重算。
6. seed：生成与读出确定性；随机对照种子 1212。

## 9. 评分

| 维 | 分 | 依据 |
|---|---:|---|
| I | 8.5 | 正：给出第二个自由度；负：证明教师侧无空间，路线转学生侧 |
| M | 9.0 | 教师算子的作用域改造，契约全保留 |
| T | 8.5 | 需自定义边注意力 + 自检；其余纯前向 |
| N | 6.0 | ADU/AS 近邻；教师侧软目标作用域未见 |
| C | 7.0 | 自定义注意力、网格扫描 |
| **S** | **8.100** | |

## 10. 诚信声明

设计文档，`claim_level=false`；近邻核对摘要级；教师侧读出不是遗忘证据。训练级验证需授权（runbook 见批次 README）。
