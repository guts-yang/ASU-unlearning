---
id: C02
title: 路由子空间学生（Route-Subspace Student, RSS）
verdict: PROPOSED
claim_level: false
evidence_level: design only；前提由"学生尸检"的权重位移能量读出（AUTOPSY A1）
novelty_status: PROVISIONAL（强近邻 Attention Shifting NeurIPS 2025 的 Q/K 适配器，见 §7）
status: NEUTRAL（尸检 A1：ρ_QK≈0.76，既非 binding 也非 not-binding；位移能量集中在嵌入；训练级未测）
date: 2026-12-12
---

# C02 · 路由子空间学生

## 0. 一句话故事

ASU 的教师与基座**只差注意力打分的缩放**。可是学生是全参数微调：它既可以改 `W_Q/W_K`（复现"摊平注意力"这一机制），也可以改 MLP/lm_head（只改输出）。C02 把学生的可训练参数限制在**与教师算子同类的参数——路由参数 `W_Q,W_K`（及可选层集）**，其余冻结：让"学生用什么机制去满足同一个 ASU 目标"成为被设计的对象，而不是 Adam 自己选的。

## 1. 问题锚点

- 1212-2：学生 125 步只达教师 `dF` 的 61%–73%，且遗忘深度与抗恢复混淆；没有人看过学生**把改动写在了哪里**。
- 1212 ATLAS：教师位移几乎全在早层注意力；而全参数学生的参数量 ~75% 在 MLP。若 Adam 把改动大量写进 MLP/嵌入，则"注意力平滑"只是目标的来源，不是学生的机制。
- 近邻（Attention Shifting）证明 Q/K 适配器足以做到遗忘（Q&K −98.8% / retain −1.6%，Q 或 K 单独 ≈ −88%），但它的**目标**是压低对事实 token 的注意力质量，而不是 ASU 的软输出目标。

## 2. 机制：目标 T 与梯度 ∇L_F 的显式构造

目标不变：`T_{ℓ=L,p}=q^{τ}_p`（ASU 教师输出分布；`τ` 取连贯性标定值 `τ_coh=1.7`，不取未标定的 2.0）。仅改参数子空间：令 `M` 为 0/1 掩码，选中 `{W_Q^{(ℓ)},W_K^{(ℓ)}:ℓ∈Λ}`：

$$\theta_S=\theta_0+M\odot\Delta,\qquad \mathcal L=\lambda_F\mathcal L_F+\beta\mathcal L_R,\quad
\nabla_\Delta\mathcal L=M\odot\nabla_\theta(\lambda_F\mathcal L_F+\beta\mathcal L_R)$$

`L_F` 为 ASU 的答案跨度前向 KL，`L_R` 为 retain NLL。`M≡1` 严格退化为 ASU。变体：`Λ=all`、`Λ=early{0..7}`；对照子空间：`W_V,W_O`、MLP、`lm_head`（均与 `W_Q,W_K` **同参数量**，随机抽取同参数量的 MLP 行子集）。

### 契约核对

| 条款 | 本候选 |
|---|---|
| `θ_T=θ_0`、只更新 `θ_S` | 满足 |
| `ΔA^{subj}` | **VACUOUS** |
| `L_F` 只作用 `S_f` | 满足 |
| `y⁻`、donor | 无 |
| 部署 | 学生权重本身即交付物，无 hook |

## 3. 为什么可能有效 + 替代解释

**主假设**：Q/K 子空间既能达到可比的 `dF`，又让改动落在教师所改变的机制上，使抗恢复更好、保留更稳。
**替代解释**
1. **只是容量更小**（更小的有效步长/更强正则）→ 对照：等参数量的 MLP 随机子集、`W_V/W_O`；只有 Q/K 优于等参数量的其他子空间才算机制特异。
2. **ASU 学生本来就主要改 Q/K**（子空间并不 binding）→ 尸检 A1 直接判：若 Q/K 能量富集比 ρ_QK≥2，则限制是顺势而为，不是新解。
3. **1B 上 Q/K 不足以承载**（`dF` 掉一大截）→ 一阶步长探针测"每单位 L2 步长的 `dF`"。
4. **retain 损害来自共享路由**：Q/K 是跨上下文共享的，限制到 Q/K 可能反而加重 retain 损害 → 报告 dR/dH 与 `matched_retain` 对照。

## 4. 最便宜证伪

**尸检 A1（纯读权重，无前向）**：对 21 个既有学生，逐模块族（q/k/v/o/gate/up/down/embed/lm_head/norm）计算 `‖θ_S−θ_0‖²` 占比，再除以该族参数占比得**富集比** `ρ`；报告 `ρ_QK`（q+k 合并）。读法（方向：`ρ_QK` 大＝ASU 本来就大量改路由）：`ρ_QK≥2` ⇒ 子空间非 binding（E1，无新解）；`ρ_QK≤0.5` ⇒ 限制 binding（C02 有新解，但**不是有效的证据**）；其间中性。对照：`retain_only`（无遗忘压力）给出"优化器默认分布"，ASU 与它的差即遗忘特异的能量分配。

## 5. 对照设计

等参数量随机 MLP 子集、`W_V,W_O` 子空间、随机层集（Λ 随机 8/16）、`retain_only`（无遗忘压力）、`wrong_cluster`（在错误簇上训练）、`matched_retain`；等步长/等预算（125 步，同优化器同 lr 归一化，另做"等 L2 步长"一阶读出）。随机位置对照：L_F 只作用于随机 50% 答案位置。

## 6. 淘汰条件

| 代号 | 条件 | 含义 |
|---|---|---|
| E1 | `ρ_QK≥2`（尸检 A1，ASU@τc 三 seed 均成立） | 子空间非 binding，无新解 |
| E2 | （训练级）Q/K 子空间 `dF` < ASU 的 50% 且等参数量 MLP 子集更好 | 路由子空间没有特异性 |
| E3 | （训练级）dR/dH 相对 ASU 更差 | 共享路由伤保留 |

## 7. 与 ASU 的关系 / 近邻

**改了什么**：学生的可训练子空间。**保留了什么**：教师、目标、损失、协议。
**近邻（`PROVISIONAL`）**：Attention Shifting（NeurIPS 2025，arXiv 2510.17210）的 Q/K 适配器；ADU（arXiv 2608.23020）的注意力投影适配器；ALMPU 的 head 缩放。**差异**：子空间限制作用于 **ASU 的软输出目标**，且以等参数量其他子空间为对照来检验"路由特异"。预期 N 低。

## 8. 预注册冻结项

模块族划分按 HF Llama 名称（`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,embed_tokens,lm_head,norm`）；若 `lm_head` 与 `embed_tokens` 权重绑定则计一次并标注；富集比阈值 2 / 0.5；对象：`asu_c_{1001,1002,1003}`、`asu_2.0_*`、`retain_only_*`、`wrong_cluster_c_*`、`matched_retain_c_*`、`asu_mv_c_*`、`vat_c_*`。

## 9. 评分

| 维 | 分 | 依据 |
|---|---:|---|
| I | 8.0 | 尸检即"学生写在哪里"的首个数据 |
| M | 8.0 | 学生侧改造，教师不变 |
| T | 8.0 | 尸检零前向 |
| N | 4.5 | Attention Shifting 近邻 |
| C | 8.5 | 仅掩码 |
| **S** | **7.525** | |

## 10. 诚信声明

设计文档；尸检只描述既有学生的权重位移，不构成对 C02 的训练级检验。
