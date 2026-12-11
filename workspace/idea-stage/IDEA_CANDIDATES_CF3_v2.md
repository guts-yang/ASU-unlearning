# CF3-v2 候选速查卡（12 个机制的判定摘要）

**配套全文**：[IDEA_REPORT_CF3_v2.md](./IDEA_REPORT_CF3_v2.md)
**日期**：2026-12-11　**claim_level**：`false`　**证据门**：`BLOCKED`（无 reviewer 后端、无 GPU pilot）

一句话读法：本表只回答"每个候选**让 ΔA 以什么方式**进入目标，以及**最便宜怎么杀它**"。机制推导、公式完整形式、与 CF3-01 / D1–D10 的逐条差异化见全文 §5。

| # | 候选 | ΔA 的角色 | T_{ℓ,p} 形式（要点） | 最便宜证伪 | 档 |
|---|---|---|---|---|---|
| K11 | 随机矩阵谱门控 | 全部分量，但只留超噪声奇异方向 | $A^+-\alpha\sum_j\gamma_j\sigma_j\vartheta_j$，$\gamma_j=\mathbb 1[\sigma_j>\gamma\sigma_{\text{noise}}]$ | 纯前向 + SVD + 置换检验；wrong-donor 堆叠矩阵超噪声分量数若与真配对相同即死 | 一 |
| K1 | 二阶绑定方向 | 只提供**幅度**，方向来自交叉偏导 | $A^+-\alpha\|\Delta A\|\cdot\widehat{\mathfrak{B}}$，$\mathfrak{B}=\partial^2\ell_f/\partial u_{s_f}\partial h_p$ | 纯前向 + 2 次 HVP；层 8–16 的 $\|\mathfrak{B}\|$ 低于随机目标二次型噪声即死 | 一 |
| K2 | Donor 一致性闸门 | 跨 $K_d$ donor 共识方向 + 共识强度作闸门 | $A^+-\alpha\kappa\widehat{\overline{\Delta A}}$，$\kappa=\max(0,\min_j\cos)$ | 纯前向；真组与 wrong-donor 组 $\kappa$ 的 CI 重叠即死 | 一 |
| K5 | Retain 零空间可行性门 | 投影到 retain 雅可比左零空间 | $A^+-\alpha P_{\mathcal N_R}\Delta A$ | 一次前向+反向；$\kappa=\|\mathcal J_R\Delta A\|/(\|\mathcal J_R\|\|\Delta A\|)$ 普遍 > 0.8 即构造不可行（诊断价值仍在） | 一 |
| K12 | 身份保持锚定 | 沿用基线"最近落点"，但可行域新增身份锚下界 | $\operatorname{dist}(h_S,T)+\lambda_{id}[r_{\text{id}}-r_{id,p}]_+^2$ | 60-step pilot；forget 几乎不降或 $r_{id}$ 仍崩即死 | 二 |
| K6 | 单边序贯可行集 | 只提供**初值方向**，落点由约束集裁决 | $\Pi_{\mathcal K}(A^+-\alpha\widehat{\Delta A})$，$\mathcal K=\{r_f\le c,\ s_{d_j}\le d_j,\ r_{id}\ge r_{\text{id}}\}$ | 60-step pilot；donor 率上升 / $r_{id}$ 崩塌 / `INFEASIBLE` 任一出现即死 | 二 |
| K3 | 混合效应身份估计 | 分解为 主体固定效应 + donor 随机偏移 + 残差，只用残差 | $A^+-\alpha\bar\varepsilon$，权重 $\kappa^{\text{ME}}=\|\bar\varepsilon\|/\|\overline{\Delta A}\|$ | 纯前向 + 最小二乘；$R^2_\mu>0.9$ 处处成立即分母被吃干 | 二 |
| K9 | 跨层跨位置一致性交集 | 只保留邻域内同向的分量（方向锥投影） | $A^+-\alpha\Pi_{\mathcal C}\widehat{\Delta A}$ | 纯前向；真配对方向锥非空率 ≤ wrong-donor 即死 | 二 |
| K4 | 组固定成分替换 | 跨主体 PCA 得共享身份基，身份分量原样保留 | $P_{\text{id}}A^++\alpha P^\perp_{\text{id}}\Delta A$ | 纯前向 + PCA；$M=32$ 仍解释不了 wrong-donor 方向 60% 能量即前提坍塌 | 三 |
| K10 | 等变一致性约束 | 用于估计关系级变换 $G_r$，不作方向 | $A^+G_r$ | 纯前向 + 最小二乘；最优 $G$ 下残差仍 > 0.8‖ΔA‖ 即死 | 三 |
| K7 | 字典原子抑制 | 在 SAE 稀疏码上选因果原子，只减这部分 | $A^+-D M_{\mathcal A^*}a$ | 需预训练 SAE；随机字典下若无原子-主体绑定，只能单向证伪 | 三 |
| K8 | 双层抗恢复目标 | 决定内层重学习的初始偏离 | $\mathcal L_F+\lambda_{\text{rec}}\mathcal L_{\text{relearn}}(\theta-\eta\nabla\mathcal L_{\text{ft}})$ | 成本最高，`needs manual pilot`；与 R2-C 路线重叠 | 三 |

## 三条互不依赖的判定线

K11（统计显著性）、K2（跨 donor 一致性）、K5（retain 几何可行性）从三个方向回答同一问题：ΔA 里是否存在可内化、非身份、非 retain 敏感的结构。判据互不共享中间量。

- 三者同负 → 命题 P 假，转 (B) 路线（配对降为遗忘深度证书，作为可发表的正面结论）。
- 三者同正 → 至少存在可用算子，进 K6 或 K12 主链 pilot。
- 三者分裂 → 信息量最大，优先跑 K3 的方差分解定位，不直接训练。

## 不可越过的红线（继承反重复约束）

不得原样重试：route/content 双线性分解、依赖 `_single_token_span` 单 donor 配对、全层 softmax 升温 Teacher、donor KL / y⁻ soft target、以 forget NLL 上升或 EOS rate=1.0 或 `COMPLETED` 作为遗忘证据。
