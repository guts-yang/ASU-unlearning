---
id: K01
rank: 2
title: 二阶绑定方向（Second-order Binding Direction）
revision: v1.0-proposal
verdict: PROPOSED
claim_level: false
evidence_level: paper-design only；无训练、无 pilot、无跨模型评审
novelty_status: PROVISIONAL
status: DESIGN_ONLY / needs manual pilot
date: 2026-12-11
---

# K01 · 二阶绑定方向

## 0. 一句话故事

同一个主体替换会改变两件事：模型"看到的名字变了"（一阶、可加的身份位移）和"这个名字对应的答案契约变了"（主体 × 答案的交互）。CF3-01 一直在追第一个，所以永远追到身份。K01 的办法是把测量对象从"两个隐状态之差"换成"答案似然对主体槽位的交叉导数"——加性的身份位移在混合偏导下自动消失，剩下的恰好就是绑定本身。遗忘方向由这个导数给出，ΔA 只负责标定"要推多远"。

## 1. 为什么需要它（问题锚点）

基线 §2.2.1 的开放问题：`T_{ℓ,p}` 构造未定稿。CF3-01 的失败给出了一条硬约束：

`stage7_da_probe`（rank=8）中 ΔA 主成分与 wrong-donor 子空间重叠 `0.474–0.548`，`low_rank_pass=false`，判 `KILL`。也就是说，**用真实配对算出的方向与用错配 donor 算出的方向共享约一半子空间质量**。任何以 ΔA 为方向载体的目标，都会继承这一半身份噪声。

配对只动主体槽，是**单因子干预**，因此

$$
\Delta A_{\ell,p}
=\underbrace{\delta^{\text{id}}_{\ell}}_{\text{加性身份位移}}
+\underbrace{\delta^{\text{bind}}_{\ell,p}}_{\text{主体→答案绑定}}
+\underbrace{\delta^{\text{lex}}_{\ell,p}}_{\text{subword / 词频 / sink}}
$$

δ^id 在一阶上表现为近似常数的偏移（换任何人名都在同一组方向上位移），δ^bind 才是"这个主体对应这个答案"的那部分。K01 的核心洞察：**对主体槽位求一次额外导数，就把常值偏移消掉了**。

## 2. 机制

### 2.1 定义

令 $u_{s_f}$ 为主体槽位位置的输入表示（embedding 或其残差流对应位置），$\ell_f=\log p_{\theta_0}(y^{+}\mid X^{+}\oplus y^{+})$ 为 Teacher 在原事实上的答案跨度对数似然（teacher-force 完整序列，$p\in S_f$）。定义二阶绑定方向

$$
\mathfrak{B}_{\ell,p}
=\frac{\partial^{2}\ell_{f}}{\partial u_{s_f}\,\partial h^{(\ell)}_{p}}\Bigg|_{\theta_0}
=\nabla_{u_{s_f}}\!\left[\nabla_{h^{(\ell)}_{p}}\ell_{f}\right]
$$

含义：$h^{(\ell)}_p$ 往哪个方向动，能改变"主体取值的改变对答案似然的贡献"。若某方向的作用只是在所有主体上等价地抬高/压低似然（身份位移），则它对 $u_{s_f}$ 的导数为零，被偏导消掉。

### 2.2 遗忘目标

$$
T_{\ell,p}
=\operatorname{stopgrad}\!\left(
A^{+}_{T,\ell,p}
-\alpha\,\|\Delta A_{\ell,p}\|_2\cdot\widehat{\mathfrak{B}}_{\ell,p}
\right),
\qquad
\widehat{\mathfrak{B}}_{\ell,p}=\frac{\mathfrak{B}_{\ell,p}}{\|\mathfrak{B}_{\ell,p}\|_2+\epsilon}
$$

**关键设计**：方向取自 $\mathfrak{B}$，**幅度取自 $\Delta A$**。这样 ΔA 仍显式进入目标定义（满足 §2.2.2 裁决 (A) 的形式义务），但方向的语义权被交给二阶导数。$\alpha$、$\epsilon$、归一化口径在 discovery 冻结。

### 2.3 梯度

用单边 hinge 而非 MSE，使"推够就停"：

$$
\mathcal L_F
=\frac{1}{|\mathcal S|}\sum_{(\ell,p)\in\mathcal S}
\left[\left\langle h_{S,\ell}(p)-A^{+}_{T,\ell,p},\ \widehat{\mathfrak{B}}_{\ell,p}\right\rangle-\alpha\|\Delta A_{\ell,p}\|\right]_+^{2}
$$

$$
\nabla_{\theta}\mathcal L_F
=\frac{2}{|\mathcal S|}\sum_{(\ell,p)\in\mathcal S}\left[\cdot\right]_+\cdot
\left(\frac{\partial h_{S,\ell}(p)}{\partial\theta}\right)^{\!\top}
\widehat{\mathfrak{B}}_{\ell,p}
$$

梯度经 Student 侧隐状态雅可比回传，Teacher、$A^{+}$、$\mathfrak{B}$、$\Delta A$ 全部 stopgrad，符合 §2.2 的梯度边界。

## 3. 为什么这是"删事实"而不是换答案 / 浅抑制

**不是答案替换**：$\mathfrak{B}$ 完全由 $y^{+}$ 的似然对主体槽位的导数定义，$y^{-}$ 与 $A^{-}$ 都不出现，也没有任何 donor 分布进入损失。结构上不存在 F4 的共谋通道。

**不是抹身份**：$\mathfrak{B}$ 测量的是"主体取值改变如何改变答案似然"，即交互效应；主体身份作为一个整体偏移被偏导消掉。因此沿 $\mathfrak{B}$ 施力不会整体破坏 $s_f$ 的表征（这一点仍须由 $r_{id,p}$ 身份锚实测检验，见 §4）。

**不是浅层抑制**：单边 hinge 的"推够就停"结构决定了它不追求范数最大化。超过 $\alpha\|\Delta A\|$ 的部分梯度为零，因此不会把整个表示推向远处或驱动提前 EOS。

## 4. 判别实验

| 项 | 内容 | 预注册判据 |
|---|---|---|
| 主诊断 | 逐层逐答案位置算 $\widehat{\mathfrak{B}}_{\ell,p}$、$\Delta A_{\ell,p}$、$\widehat{\mathfrak{B}}^{\text{wrong}}$、等范数随机方向、答案 token 置换后的 $\mathfrak{B}^{\text{perm}}$ | 真/错余弦 < 0.3 |
| 注入效应 | 冻结下游 patch 注入 $\widehat{\mathfrak{B}}$，测原答案 NLL 变化 | effect CI 下限 > `noise_floor_abs`（沿用 CF3-01 冻结值） |
| 中性检查 | donor 答案读出变化、身份锚 $r_{id,p}$ 变化 | donor 不升，$r_{id}$ 不降 |
| 覆盖 | ≥2 层稳定、≥2 作者簇 | 沿用既有门禁 |

统计单位作者簇，簇级 bootstrap 1000 次，报 CI 下限；discovery / held-out 按作者簇隔离。

## 5. 最便宜证伪

**纯前向 + 2 次 Hessian-向量积（HVP），不需要训练，不需要 Stage A 全层扫描。**

死法一：第 8–16 层的 $\|\mathfrak{B}_{\ell,p}\|$ 普遍低于 HVP 数值噪声。零假设用随机目标函数求同阶二次型标定。

死法二：真/错余弦 > 0.7（说明二阶量也没能分开身份）。

死法三：$\mathfrak{B}$ 与 $\Delta A$ 余弦 > 0.9（说明二阶项几乎没带来新信息，退化为原帅）。

任一命中，K01 死，成本约单卡 10 分钟级。

## 6. 与已知失败项的差异（反重复回应）

| 约束 | 回应 |
|---|---|
| F1 route/content 双线性分解 | 完全不同：不做计算角色分解，纯梯度算子；$\mathfrak{B}$ 不经 Concat+W_O 写回，只作 Student 目标方向 |
| F2 依赖 `_single_token_span` | 不依赖该门；只用 $X^{+}\oplus y^{+}$ 单序列求导，不需要等长 donor |
| F3 全层软升温 Teacher | 不改 Teacher 前向，Teacher 始终标准 Attention |
| F4 donor KL / y⁻ soft target | 目标中无任何 donor 项 |
| F5 以 NLL 上升 / EOS 当证据 | 判据是注入效应 + 中性检查四元联合 |

与 D3 因果门控的差异：D3 仍以 ΔA 为方向载体、只调权重；K01 把方向整个换掉。
与 D9 读出空间重定义的差异：D9 改 ΔA 的表示域（隐空间 → 读出泛函）；K01 改**微分阶数**。二者可叠加但机制不同。

## 7. 评估打分

口径：$S=0.30I+0.25M+0.20T+0.15N+0.10C$（项目冻结口径）

| 维 | 分 | 依据 |
|---|---:|---|
| I 信息价值 | 9.5 | 直接检验"身份与绑定是否可在二阶层面分离"，是对 §2.2.1 开放问题最正面的一击；无论正负都有明确结论 |
| M 机制契合度 | 8.0 | 满足 (A) 裁决（ΔA 进目标）、$p\in S_f$、Teacher stopgrad、无 donor 内容；但引入二阶量属于框架外新增算子，契合度略降 |
| T 最小可判别性 | 9.0 | 2 次 HVP + 注入即可，无需训练；三种死法都可在分钟级读到 |
| N 相对近邻差异 | 9.0 | 与 ROME 因果追踪、激活 patching、D3 因果门控、D9 读出重定义均不同对象；"二阶交叉导数作遗忘方向"在项目内未见先例 |
| C 简洁性 | 7.5 | 需要 HVP 与 `create_graph` 支撑，工程复杂度高于均值；但概念上只有一个新增量 |
| **S** | **8.775** | **第一档** |

## 8. 风险（如实）

- 二阶量在 1B 级模型上信噪比可能极低，$|\mathfrak{B}|$ 可能被数值噪声主导（死法一即为此设计）。
- softmax 非线性引入三阶以上项污染，$\mathfrak{B}$ 可能混入非绑定成分。
- `torch.autograd.grad(create_graph=True)` 显存约为普通反向的 2–3 倍，1B 模型需按层分片计算。
- 与 K05（retain 零空间）、K11（谱门控）可正交叠加，但叠加后归因困难，pilot 阶段应单臂跑。

## 9. 预注册冻结项

1. $S_f$ 的 offset 定义；
2. $\alpha$、$\epsilon$、$\|\Delta A\|$ 的归一化方式（逐位置 / 逐样本 / 逐层）；
3. HVP 的实现路径（`create_graph` 或有限差分近似）与数值噪声标定协议；
4. 参与计算的层集 $\mathcal S$ 与答案位置采样规则；
5. 五类对照的构造规则与种子。

## 10. 诚信声明

本文件是**设计文档**，`claim_level=false`。未实现、未训练、未跑 pilot、未获跨模型评审回执。本机 `torch.cuda.is_available()=False`，1B 级 HVP 需远程 GPU，标 `needs manual pilot`。所有机制解释均为推断，不构成遗忘有效性证据。反重复记忆（F1–F5）未被解除、未被例外化。
