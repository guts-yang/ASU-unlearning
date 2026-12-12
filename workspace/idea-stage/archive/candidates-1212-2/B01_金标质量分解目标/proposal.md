---
id: B01
rank: 1
title: 金标质量分解目标（Gold-Mass Decomposed Target, GMD）
verdict: PROPOSED
claim_level: false
evidence_level: design only；Part A/B 诊断见 PROBE_SPEC.md，无训练
novelty_status: PROVISIONAL（lite 检索，仅摘要级；近邻 Unilogit / GUARD / UNDIAL，见 §7）
status: ARCHIVED — ELIMINATED_FIRST_ORDER（训练级未测；FOSP 对选择性/迁移的预测在训练里被证伪，其一阶淘汰的预测效度存疑；见 ../TRAIN_VERDICT.md §7）
date: 2026-12-12
archived_at: 2026-12-12
archived_reason: 一阶（FOSP）判劣：wrong_top1 +0.044 [+0.038,+0.050]、c_nEOS +0.760 不利。训练级未测；且 FOSP 对选择性/跨模板迁移的预测在训练里被证伪，该一阶淘汰的预测效度存疑（复测前先读 ../TRAIN_VERDICT.md §7）
---

# B01 · 金标质量分解目标

## 0. 一句话故事

ASU 的教师同时做了两件事：**压低 gold 的质量**，以及**把释放出来的质量按平滑后的形状散到别处**。B01 只保留第一件事，把第二件事换成最保守的办法——释放的质量按基座自己对"非 gold"的分布成比例分回去。若 ASU 的遗忘主要来自 gold 质量下降，GMD 应在附带代价（EOS、retain、其他错答）上更小；若重分配才是主体，GMD 就不该与 ASU 等价。

## 1. 问题锚点

- 综述（`ASU_forget_loss散度与教师目标检索综述.md` §4）：**伪峰来自教师分布本身**，换散度不修；`q^τ` 把质量放到语法通用词、邻近实体或偶然候选上，没有外部目标保证"剩余质量只落在无知/不泄露模式"。
- 125 步对齐实验：ASU `dF=+3.156` 的同时 3/3 seed 生成层 EOS 崩塌（基座 `eos_rate=1.0`、均 13.75 token；ASU 0–0.25、18–24 token）。**注意**：该 `eos_rate` 仅基于 4 条生成（粒度 0.25），统计功效弱，不可单独作门。
- 没人拆过"ASU 的位移里，多少是压低 gold，多少是重分配"。KL 链式法则让这件事**有精确分解**（`PROBE_SPEC.md` §D1），纯前向即可测。

## 2. 机制：目标与梯度的显式构造

记 `a_t=q^τ_t(y_t)`、`b_t=q⁰_t(y_t)`，`S_f` 为答案跨度（不含 prompt 末位）。

$$
\boxed{\;T_t(v)=\begin{cases}a_t & v=y_t\\[4pt](1-a_t)\,\dfrac{q^0_t(v)}{1-b_t} & v\neq y_t\end{cases}\;}
\qquad
\mathcal L_F^{\text{GMD}}=\frac1{|S_f|}\sum_{t\in S_f}\operatorname{KL}\!\left(T_t\,\Vert\,p_t\right)
$$

`T_t` 全部 stop-grad（教师前向在 `no_grad` 内，`θ_T=θ_0`）。对 logits 的梯度为 `p_t − T_t`；对参数：

$$
\nabla_\theta\mathcal L_F^{\text{GMD}}=\frac1{|S_f|}\sum_{t}\sum_{v}\big(p_t(v)-T_t(v)\big)\,\nabla_\theta z_t(v)
$$

**四条可直接验证的性质（已写成测试）**

1. `T_t` 是合法分布，gold 质量**恰为** `a_t`（与 ASU 教师的 gold 质量相同）。
2. `T_t` 是"gold 质量为 `a_t` 的所有分布里离 `q⁰_t` 最近的"（最小化 `KL(T‖q⁰)`）：其位移恰为 `s_gold`，因此 `d(GMD) = s_gold ≤ d(ASU)`；差 `s_red = (1−a)KL(q^τ_{¬g}‖q⁰_{¬g})` 正是 ASU 在"实现同样 gold 压低"之外**额外花掉的位移**。
3. 若 `q^τ_{¬g} ∝ q⁰_{¬g}`（重分配份额为 0），则 `T ≡ q^τ`，GMD 严格退化为 ASU（强不变量）。
4. 初始化处（`p=q⁰`）：gold 维梯度 `b−a` 与 ASU 相同；非 gold 维为 `q⁰(v)(a−b)/(1−b)`，即基座非 gold 分布的**同比例缩放**。

### 契约核对

| 条款 | 本候选 |
|---|---|
| `θ_T=θ_0`、只更新 `θ_S` | 满足 |
| 配对 `(X⁺,y⁺)/(X⁻,y⁺)` 与 `ΔA_{ℓ,p}` | **VACUOUS**：不使用 `X⁻`、不构造 `ΔA`；与 1211 三条判定线（K11/K02/K05）无交集 |
| `L_F` 只作用 `S_f`、不含 prompt 末位 | 满足（掩码 `labels[...,1:]!=-100`） |
| `y⁻` 不作训练目标、donor 仅单边 | 空满足（无 donor） |
| 主损失 `λ_F L_F + β L_R` | 满足；`λ_F=1,β=1`（官方 `forget_coeff=0.1` 未映射，标 proxy） |
| 部署无 hook、无 `X⁻` | 满足（学生前向不带 `attention_temp`） |
| `claim_level` | false |

## 3. 为什么可能有效 + 替代解释

**主假设**：ASU 的附带代价（EOS 崩塌、holdout 退化）有一部分来自 `s_red`——教师把质量散到语法词、EOS、标点上，学生被迫拟合这种"非事实性"的形状。GMD 去掉这部分，同一份 gold 压低对应更小的附带漂移。

**替代解释（至少三条）**

1. **GMD 与 ASU 不可分**：若 `share_red` 很小，说明 ASU 的位移几乎全是 gold 压低。→ D1 直接 `KILL`，0 步终止。
2. **答案替换**：重分配按基座非 gold 分布成比例，质量集中到基座的第二候选/邻近实体，学生改答邻近实体而非"忘记"。这与 K01 被判死的答案替换同族。→ 判别：`wrong_top1`、邻近实体支持度；任一上升超噪声即判替换。
3. **只是更浅的 gold 抑制**：`T` 在 gold 维与 ASU 一致、其余几乎不动，等价于"对 gold 的一次定向负梯度"，可能更易被恢复。→ 本轮的一阶/纯前向**无法**判别深度，必须在训练阶段做抗恢复审计（至少两类独立证据）；已写入淘汰条件 E5。
4. **EOS 崩塌不来自重分配**：若 `dEOS` 在 GMD 与 ASU 之间无差，则 B01 对可用性无贡献，但仍提供归因信息。

## 4. 最便宜证伪（先于任何训练）

1. **D1（纯前向）**：`share_red`、`d_med`、`median(b−a)`，簇级 CI；`PASS/KILL/INCONCLUSIVE` 三态。
2. **leak map（纯前向，描述性）**：释放质量的去向份额（EOS / PUNCT / FUNC / CONTENT-邻近 / base top-8 之外）。若去向主要是 EOS，则 ASU 的 EOS 问题有直接教师侧来源。
3. **FOSP（一次反向）**：`ASU_v0` vs `GMD_v0`，等 L2 步长，读 `dF_disc / dF_held / dR / dH / dEOS / wrong_top1`，含六类对照。

## 5. 对照设计

| 契约对照 | B01 的对应物（FOSP 内，等 L2 步长） |
|---|---|
| 等范数噪声 | `C_noise`（硬门：`|dF|<0.1·dF_ASU`） |
| 乱序 | `C_shuffle`（目标在 item 内位置置换） |
| wrong-donor | `C_wrongcluster`（梯度取自 held-out 簇，读出在 discovery） |
| matched-retain | `C_retain`（同算子作用于 retain 样本） |
| 随机层 | `C_randlayer`（随机 8/16 层参数） |
| 随机位置 | `C_randpos`（随机 50% 答案位置） |

训练臂阶段（本轮**不执行**，见 RUN_LOG runbook）另需：**等位移 C7**（把 ASU 的 `τ` 下调到 `d(τ')=d(GMD)`）与 **等 gold 质量**（GMD vs ASU 共享 `a_t`）两个匹配对比——前者检验"GMD 是否只是更弱的平滑"，后者隔离"重分配"本身。

## 6. 淘汰条件

| 代号 | 条件 | 含义 |
|---|---|---|
| E1 | D1 判 `KILL`（`share_red` CI 上限 < 0.25，或 `d_med<0.01`，或 `median(b−a)<0.02`） | GMD≈ASU 或无杠杆，0 步终止 |
| E2 | FOSP `C_noise` 硬门不通过 | 探针无效，`BLOCKED` |
| E3 | `DOMINATED_FIRST_ORDER`（≥2 项溢出指标显著更差） | 一阶即劣于 ASU |
| E4 | `wrong_top1` 显著上升 | 答案替换 |
| E5（训练阶段） | 等位移 C7 在 `dF` 与 `dEOS` 上不劣于 GMD；或抗恢复两类证据无改善 | 退化为更弱平滑 / 浅层抑制 |

## 7. 与 ASU 的关系 / 为什么不退化 / 近邻

**改了什么**：只改教师目标在"非 gold"维上的分布；gold 质量沿用 ASU。**保留了什么**：`θ_0`、`τ=2.0`、全层平滑、KL 方向、答案跨度掩码、`λ_F L_F+β L_R`。

**不退化到已关闭方向**：不构造 `ΔA`、不使用 donor、不是 donor KL、不是 route/content 分解、不加大 α/位移（GMD 的位移**更小**，`d(GMD)=s_gold`）。

**近邻（`PROVISIONAL`，仅摘要级，未读全文）**

- **Unilogit**（Findings of ACL 2025）：把目标 token 概率设为均匀 `1/|V|`、其余 logit 保持、质量按**当前模型**的非目标分布重分配，用 reverse KL。**与 B01 的构造最近**：差别在 gold 质量来源（B01 用注意力平滑教师的 `a_t`，逐位置、逐 item 变化；Unilogit 恒为 `1/|V|`）、教师来源（B01 固定 `θ_0`，Unilogit 用当前模型）、KL 方向。因此 B01 的新意**主要是"ASU 的 gold 质量 + 最小位移重分配"这一组合与其归因分解**，而非算子本身。
- **GUARD**（OpenReview，MIA 防御）：把 gold 概率锚定到预训练值、其余质量按预训练分布分配，用于成员推断防御，不是遗忘。
- **UNDIAL / RKLD**（NAACL 2025）：对目标 token logit 做定向扣减得到教师。
- 因此 `N` 取偏低，且 Unilogit 式目标（gold=`1/|V|`）应作为训练阶段的**外部近邻对照臂**。

## 8. 预注册冻结项

1. 归一化口径：`L_F` 按 `|S_f|` 平均，再按 batch 平均（与 `ASU.py` 同）；`1−b_t` 下限 `1e-12`。
2. 层集：全 16 层（教师平滑，`layers_id=null`）。
3. 位置：`S_f` 全位置，不采样；词类用 `PROBE_SPEC.md` §1 的 proxy。
4. seed / 划分：`SPLIT_SEED=1212`，discovery 14 簇 / held-out 6 簇，`B=1000`。
5. 对照构造：`PROBE_SPEC.md` §3.1，等 L2 步长。
6. 阈值：`R_SHARE_MIN=0.25`、`D_MIN=0.01`、`GOLD_DROP_MIN=0.02`（在看到真实数据前 commit）。

## 9. 评分

| 维 | 分 | 依据 |
|---|---:|---|
| I 信息价值 | 8.0 | 无论正负都归因 ASU 的位移结构；正：给出可用性修正；负：证明位移几乎全是 gold 压低，把解释推向优化侧 |
| M 机制契合度 | 9.0 | 同教师、同损失形式、同 gold 质量；契约不变量全满足 |
| T 最小可判别性 | 9.0 | D1 纯前向且有精确恒等式；FOSP 一次反向 |
| N 相对近邻差异 | 4.5 | Unilogit / GUARD 构造相近，差异在组合与归因 |
| C 简洁性 | 8.5 | 约 15 行，教师前向可缓存 |
| **S** | **7.975** | 第一档 |

## 10. 诚信声明

设计文档，`claim_level=false`。检索为 lite 摘要级，未读全文，无跨模型评审（`REVIEW_UNAVAILABLE`）。真实模型上的 D1/FOSP 数值以 `RUN_LOG.md` 与裁决文档为准；未执行的训练臂不得写成已完成。
