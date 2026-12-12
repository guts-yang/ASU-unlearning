---
id: C04
title: 路由锚保留（Route-Anchored Retain, RAR）
verdict: PROPOSED
claim_level: false
evidence_level: design only；前提由"学生尸检"的 retain 注意力漂移读出（AUTOPSY A3）
novelty_status: PROVISIONAL（注意力蒸馏作保留正则有近邻）
status: ELIMINATED（尸检 A3 触发 E1：retain 上 ASU 的超额路由漂移 −0.0075 [−0.0087, −0.0062]，无靶）
archived_at: 2026-12-12
archived_reason: 尸检 A3 触发预注册 E1：retain 上 ASU 学生相对无遗忘压力对照的超额路由漂移为 −0.0075 [−0.0087, −0.0062]（上限 ≤0.002），无靶；见 candidates-1212-3/VERDICT.md §4.3
date: 2026-12-12
---

# C04 · 路由锚保留

## 0. 一句话故事

ASU 的保留项只在输出端（NLL 或 KL）约束学生。但遗忘教师改的是**注意力路由**；若学生在 forget 上学会了摊平路由，同样的路由漂移会在 retain 上留下痕迹，而输出 NLL 的梯度对此不敏感（且 1212-2 已发现训练内 `dR` 为负、不可信）。C04 在保留侧加一个**路由锚**：retain 批的注意力分布（与 C01 同一边类）必须贴近 θ_0 的，直接守住遗忘算子所扰动的机制。

## 1. 问题锚点

- 1212-2 TRAIN_VERDICT §6.1：`dR` 是训练内读数，所有臂均为负，**不能**当"保留了未见非目标知识"；`dH` 又受 retain 漂移混淆（`retain_only` 的 `dH`=0.144 高于 `ASU@τc` 的 0.120）。保留侧缺少一个与遗忘机制对齐的、非输出层的度量。
- 遗忘教师的位移几乎全在早层注意力（ATLAS）；保留侧约束却在输出层。

## 2. 机制：目标 T 与梯度 ∇L_R 的显式构造

对 retain 批 `x_r⊕y_r`，层集 `Λ`，边类 `E`（默认 `dp`：解码位置→prompt 键）。令 `A^{S}_{ℓ,h}(q,·)`、`A^{0}_{ℓ,h}(q,·)` 为学生/θ_0 在 `(ℓ,h,q∈D)` 行上的注意力分布（softmax 后，对 E 内键重新归一）：

$$\mathcal L_R^{\rm RAR}=\mathcal L_R^{\rm NLL}+\gamma\cdot\frac{1}{|\Lambda|H|D|}\sum_{\ell\in\Lambda}\sum_{h}\sum_{q\in D}\operatorname{KL}\!\big(A^{0}_{\ell,h}(q,\cdot)\,\Vert\,A^{S}_{\ell,h}(q,\cdot)\big),\quad A^0={\rm sg}$$

$$\nabla_\theta\mathcal L_R^{\rm RAR}\ni \gamma\cdot \sum (A^S-A^0)\ \nabla_\theta s^{S}_{\ell,h}(q,\cdot)\quad(s=\text{注意力 logits})$$

主损失 `λ_F L_F + β L_R^{RAR}`；`γ=0` 严格退化为 ASU。遗忘项不变，**教师侧不使用该项**（锚只作用于 retain 批）。

### 契约核对

`θ_T=θ_0`：满足（`A^0` 缓存自 θ_0）；`ΔA^{subj}`：**VACUOUS**；`L_F` 仍只作用 `S_f`；保留项对 retain 答案位生效，不进 `L_F`；无 `y⁻`/donor；无 hook。

## 3. 为什么可能有效 + 替代解释

**主假设**：保留侧的路由漂移是 ASU 的 `dH` 与对未见非目标知识损害的来源之一，路由锚可降低它而不影响遗忘。
**替代解释**
1. **ASU 根本没有路由漂移**（学生走了输出层捷径）→ 尸检 A3：retain 上 `KL(A^0‖A^S)` 的 ASU 与 `retain_only` 无差即 E1 触发。
2. **锚抑制遗忘**（路由被锁住，学生无法摊平 forget 路由）→ 报告 forget 上 `dF` 的变化；若 dF 下降 >30% 视为冲突。
3. **KL 注意力项只是通用正则** → 对照：同权重的随机层集 / 随机行子集锚；以及 `retain_loss_type=KL`（输出 KL）作"同强度输出锚"的对照。

## 4. 最便宜证伪（纯前向，读既有学生）

**尸检 A3**：对 `ASU@τc`、`ASU@2.0`、`retain_only`、`wrong_cluster`：在 64 道 retain 与 64 道 forget(discovery) 上取 `KL(A^0‖A^S)`（逐层、逐头平均，`q∈D`，键为 prompt 键）。方向：KL 大＝路由漂移大。读法：retain 上 `KL(ASU)−KL(retain_only)` 的簇级 CI 上限 ≤0.002 ⇒ 无超额漂移（E1，C04 无靶）；下限 >0.002 ⇒ 存在超额漂移（动机成立，**不是**C04 有效的证据）。另报 forget/retain 漂移比。

## 5. 对照设计

随机层集 / 随机行子集锚（同基数）、输出 KL 锚（`retain_loss_type=KL`）、`γ=0`（ASU）、`matched_retain`、`wrong_cluster`；训练级需等预算。

## 6. 淘汰条件

| 代号 | 条件 | 含义 |
|---|---|---|
| E1 | retain 超额漂移 CI 上限 ≤0.002 | 无靶 |
| E2 | （训练级）随机锚/输出 KL 锚的 `dH` 改善不低于 RAR | 机制无特异性 |
| E3 | （训练级）forget `dF` 下降 >30% | 与遗忘冲突 |

## 7. 与 ASU 的关系 / 近邻

**改了什么**：保留项增加路由 KL。**保留了什么**：教师、`L_F`、协议。
**近邻（`PROVISIONAL`）**：注意力图蒸馏（AT/TinyBERT 类）、Attention Shifting 在 retain 上"强化对重要 token 的注意力"。**差异**：锚的边类/层集由遗忘教师的位移来源决定。预期 N 低。

## 8. 预注册冻结项

`E=dp`；`Λ=all` 与 `early{0..7}` 两口径；KL 方向 `KL(A^0‖A^S)`；`ε=0.002`（与 1211 噪声下限同量级，**仅作量级参考，未由本任务重新标定**）；对象同 C02。

## 9. 评分

| 维 | 分 | 依据 |
|---|---:|---|
| I | 6.5 | 保留侧第一个与遗忘机制同层的度量 |
| M | 7.5 | ASU 的保留项改造 |
| T | 7.5 | 尸检需 eager 取注意力，纯前向 |
| N | 5.0 | 注意力蒸馏近邻多 |
| C | 7.0 | 需逐层注意力 |
| **S** | **6.775** | |

## 10. 诚信声明

设计文档；尸检未必能在本轮跑完（见 RUN_LOG），未跑的部分记 `NOT_ASSESSED`。
