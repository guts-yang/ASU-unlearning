# CF3-01-A01 · 共同前缀的差分回传｜数学推导

[提案](PROPOSAL.md) · [数学](MATHEMATICAL_DERIVATION.md) · [机制](MECHANISM_EXPLANATION.md) · [案例](CASE_STUDY.md) · [实验](EXPERIMENT_PLAN.md)

## 1　相同输入在两个未来分支中的导数

设 $p$ 为第一次分歧前最后一个位置，$r$ 为职业末 token。用 $X_\ell\in\mathbb R^{T\times d}$ 表示整层输出，$E_p$ 把列向量 $u\in\mathbb R^d$ 放入位置 $p$，$P_r$ 取出位置 $r$。固定读后层 $L=24$，施加微扰的层 $\ell<L$。对冻结网络

$$
Y^\pm(u)=P_r(B_L\circ\cdots\circ B_{\ell+1})(X_\ell^\pm+E_pu),\qquad
J_\pm=P_r\,DB_L^\pm\cdots DB_{\ell+1}^\pm E_p .
$$

在两分支各自的未扰轨迹求导。两侧前缀一致，但 $X^\pm_{\ell,\ge j}$ 不同。$J_\pm$ 是 $d\times d$ 的跨位置导数。因果掩码允许 $p$ 影响 $r$，反向不行。$\ell=L$ 时 $P_rE_p=0$。若之后只剩逐位置操作，同样无跨位置作用。不要把两个位置当成相邻层做 Jacobian 乘法。

## 2　把可响应部分与不可响应部分区分开

在 $u=0$ 记 $\Delta=Y^+-Y^-$，$A=J_+-J_-$。局部有
$$
Y^+(u)-Y^-(u)=\Delta+Au+O(\|u\|^2),\qquad
E(u)=\tfrac12\|\Delta\|^2+u^\top A^\top\Delta+O(\|u\|^2).
$$

固定欧氏度量，以半径 $\alpha$ 内最小化线性项。Cauchy 不等式得唯一解 $u=-\alpha d/\|d\|$，$d=A^\top\Delta\ne0$。若 $d=0$，一阶没有改动依据。$d$ 用正、负两支的向量–Jacobian 乘积相减，等价于对共同干预量求导。**不可先把两个分支状态当作互相独立的可训练输入**。交换标签时 $\Delta$ 与 $A$ 同时反号，$d$ 不变，因而方案明确不能单靠该式分辨何者是真值。

理论上 $\Delta=AA^\dagger\Delta+(I-AA^\dagger)\Delta$。第一项在局部线性可达子空间内，第二项在 $A^\top$ 的核内。用 $d$ 只感知第一项。它不是第一项本身，也不是最小二乘逆。若 $A=U\Sigma V^\top$，则 $d=V\Sigma^\top U^\top\Delta$，放大高增益路径，可能偏向易触发的错误检测。无需显式求 SVD。这个正交分解只涉及某个前缀自由度的可达性，未说明“词形”等于不可达或“知识”等于可达。

## 3　与更早一次预测的关系

新运行只输入至 $p$，把旧首 ID 与其余词的 log-odds 记为 $b(u)$，$g=\nabla b(0)$。在同一冻结模型、同一前缀、相同位置和确定性计算下，完整运行和截断运行的该位置输出相同。对 $u=-\alpha\hat d$ 令 $\gamma=g^\top\hat d$，有

$$
E(0)-E(u)=\alpha\|d\|+O(\alpha^2),\qquad
b(0)-b(u)=\alpha\gamma+O(\alpha^2).
$$

$\gamma>0$ 是**有待验证的符号条件**。若 $b$ 的局部 Hessian 范数上界为 $L_b$，则 $0<\alpha<2\gamma/L_b$ 足以保证 $b$ 下降。原模型未知此界，实际以真实重放和双尺度差分核对。对数支持的一阶降幅为 $\alpha(1-P_x)\gamma$，饱和时非常小。整个职业需要另算第二项，整句与自由生成没有此保证。

两个标量反例足以推翻自动迁移。取 $Y^+=u+1,Y^-=u$，非零差却无响应。再取 $Y^+=u+1,Y^-=0,b=-u$，在零点 $d=1,g=-1$，负步使读后能量变小而旧词支持增加。若 $b$ 与 $E$ 仅通过一个全局置信变量耦合，二者可同时下降而损害所有职业。因此符号、特异性与可部署性三关缺一不可。

## 4　多层与参数移植

在 $8,16,20$ 的 $p$ 位设独立源 $u_\ell=-\alpha_\ell\hat d_\ell$。先在干净状态全部锁定，得 $b(0)-b(u)=\sum_\ell\alpha_\ell\gamma_\ell+O(\|\alpha\|^2)$。这里每项 $g_\ell$ 含后续传播，不能再乘一次传播后的状态偏差。若后层重新估向，在每步当前网络重算，另作固定方向消融。重放的条件效应可相加，按不同顺序分配的贡献可能不同。

将 $p$ 位动作写成 $W'_\ell=W_\ell-\alpha_\ell\hat d_\ell v_p^\top/\|v_p\|^2$。这是使该输入得到指定改变量的最小 Frobenius 范数矩阵。证明是将其余满足同一映射的矩阵差 $N$ 写成 $Nv_p=0$，与该外积的 Frobenius 内积为零。对时刻 $t$，动作系数变成 $r_t=v_p^\top v_t/\|v_p\|^2$。真实首 ID 降幅导数因此换为

$$
\gamma_\ell^{\rm shared}=\sum_{t\le p}r_t\,
(\nabla_{m_{\ell,t}} b)^\top\hat d_\ell .
$$

$t=p$ 项等于单点结果，其余可翻转符号。单点成功而权重形式失败是关键的负结果。对保护前缀的算子诱导 logit 响应 $z_c$，则平均 KL 局部为 $\alpha^2\mathbb E_c\operatorname{Var}_{P_c}(z_c)/2$ 加高阶量。与任何激活向量欧氏正交都不足以令此方差小。只用真实保护上限和条件边际筛选，不再添加显式投影。

## 5　可删减性

最低配置只做两支 VJP 和一次独立截断重放。去掉多层、Fisher 和参数拟合，响应符号问题仍在。去掉任一支导数改成单支，或将 $\Delta$ 换成等范数随机读出，若仍同样成功，说明双轨迹没有必要。完整公式的存在不会拯救没有增量的计算。
