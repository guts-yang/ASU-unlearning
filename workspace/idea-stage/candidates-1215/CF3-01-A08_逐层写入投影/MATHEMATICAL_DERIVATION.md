# CF3-01-A08 · 逐层写入投影｜数学推导

[提案](PROPOSAL.md) · [数学](MATHEMATICAL_DERIVATION.md) · [机制](MECHANISM_EXPLANATION.md) · [案例](CASE_STUDY.md) · [实验](EXPERIMENT_PLAN.md)

## 1　确定一条轴后还能严格证明什么

对 $\ell$ 层 $t$ 位的预归一化 SwiGLU 输出，$m_{\ell,t}=W_\ell v_{\ell,t}$，$W_\ell\in\mathbb R^{4096\times m}$。在 $r=e-1$ 取 $w=m_r^+-m_r^-$。若 $w$ 非零，$d=w/\|w\|$，$P=dd^\top$。最小化 $\|m-sd\|^2$ 的标量 $s=d^\top m$，由此有唯一欧氏正交分解 $m=Pm+(I-P)m$。正反交换 $P$ 不变。设 $0\le\alpha\le1$，

$$
\tilde m=(I-\alpha P)m,\qquad
\|\tilde m-m\|^2=\alpha^2(d^\top m)^2,\quad
\|\tilde m\|^2=\|m\|^2-\alpha(2-\alpha)(d^\top m)^2 .
$$

推导只用 $P^2=P=P^\top$。$\alpha=1$ 才是完全移除该轴。$0<\alpha<1$ 是收缩。$\tilde W=W-\alpha d(d^\top W)$ 对**任意**局部输入都恰好产生 $\tilde m$。此处的右因子是由 $W^\top d$ 决定的原生读数，不是另采的预测键。若 $d^\top W=0$，则 $w^\top d$ 也应为零，与非零 $w$ 矛盾。故非零读后轴可由该模块写入，但未保证在预测前就会写入。

一个容易误报的结果是固定模块输入时 $\tilde m_r^+-\tilde m_r^-=(1-\alpha)w$。读后差的衰减纯属构造，不能当作独立证据。若只在该层动作，且 $d^\top m_t=0$ 对所有 $t\le p$ 成立，整个前缀此层输出相同，归纳得旧首 ID 概率**完全不变**。这是比“梯度近零”更强的单层零效应判据。

## 2　从写入到旧词选择

记 $b=f_x-\log\sum_{v\ne x}e^{f_v}$，$g_{\ell,t}=\partial b/\partial m_{\ell,t}$，包含跨位置和跨层传递。独立动作系数为 $\alpha_\ell$。在原网络处

$$
b(0)-b(\alpha)
=\sum_\ell\alpha_\ell\underbrace{\sum_{t\le p}
(d_\ell^\top m_{\ell,t})(g_{\ell,t}^\top d_\ell)}_{c_\ell}
+O(\|\alpha\|^2).
$$

第一因子测当前写入，第二因子测最终读出。只有和为正才预言首 ID 支持下降。若用对数支持，乘 $1-P_x>0$。完整旧值 $S$ 的梯度包含各自的先行位置，F364 还包括 50 位置对 391 的作用。对读后 51 的干预不能影响两项。首轮可用实际小步差商估 $c_\ell$，完全不做反向。令 $H$ 为动作系数空间 Hessian 范数的局部上界，则近似误差至多 $H\|\alpha\|^2/2$。此界不能由写入收缩不等式推出。

**最小反例。** 若当前写入是 $(1,0)$，轴是 $(1,0)$，但旧词读出为 $-m_1$，衰减使旧词更强。若读出只看 $m_2$，则写入变而支持不变。若所有作者都用 $m_1$ 读出职业，目标下降和同词异人的损伤可能完全相同。这里是代数示例，非实测向量。

## 3　跨层预算和保护

在校准输入上定义 $q_\ell^2=\mathbb E(d_\ell^\top m_{\ell,t})^2/\mathbb E\|m_{\ell,t}\|^2$，按问题等权。固定输入时相对写入 RMS 即为 $\alpha_\ell q_\ell$。选定总量 $B$，要求 $\sum_\ell(\alpha_\ell q_\ell)^2\le B^2$。均分表示每个可用层分 $B/\sqrt{k}$，并受 $\alpha_\ell\le1$ 约束。$q_\ell=0$ 不可除，校准覆盖不足时单列。实际输入因上游改变会漂移，另报重放能量。

若忽略上限、保护和高阶项，对于所有 $q_\ell>0$，最大化一阶下降的非负系数满足
$$
\alpha_\ell=\frac{B[c_\ell]_+/q_\ell^2}{\sqrt{\sum_j[c_j]_+^2/q_j^2}} .
$$
把变量替成 $x_\ell=\alpha_\ell q_\ell$ 后直接用 Cauchy 不等式可得。分母为零即无单层正信号。该式只做敏感度基线。默认按深度少量加入，以实际边际与保护门验收。检查所有子集，避免漏掉只有组合才成立的效应。

对每条保护前缀，$z_{c,\ell}=\partial_{\alpha_\ell}f_c$，二次 KL 是 $\frac12\mathbb E_c\operatorname{Var}_{v\sim P_c}(\sum_\ell\alpha_\ell z_{c,\ell,v})$。激活正交只说明写入的补空间不直接受改动。即使 $P m$ 很小，若下游放大该处变化，实际 KL 仍可很大。残差和还含 $2h^\top m$ 项，减小写入范数会改变与其它通路的抵消。独立重放优先于代数保护解释。

## 4　最小主张

无需额外梯度、语义字典、层间传输或学生蒸馏。只要每层用相同确定的轴作用于当前输入，合入权重与全位置临时操作就按深度归纳等价，有限精度另验。移除多层模块仍可检验同层跨时点复用。若原始差或梯度投影同样有效，则读后 MLP 差轴不是必要条件。
