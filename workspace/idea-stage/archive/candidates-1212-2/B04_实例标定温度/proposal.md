---
id: B04
rank: 3
title: 实例标定温度（Instance-Calibrated Temperature, ICT）
verdict: PROPOSED
claim_level: false
evidence_level: design only；D3 为纯前向，未选中进实现
novelty_status: PROVISIONAL（一次 lite 检索未发现 per-sample 注意力温度的 ASU 后续；项目内前车 R2-B/R3-1）
status: ARCHIVED — KILLED（D3 CV 上限<0.5；见 ../VERDICT.md）
date: 2026-12-12
archived_at: 2026-12-12
archived_reason: D3 KILL：item 间 gold 压低量的变异系数 0.293 [0.264,0.321]，CI 上限 < 0.5，全局 τ 已足够均匀
---

# B04 · 实例标定温度

## 0. 一句话故事

ASU 对每个遗忘样本用同一个 `τ`，论文自己是按数据集二分搜索 `τ`。但样本对平滑的敏感度可能差很多：有的在 `τ=2` 就几乎读不出，有的几乎纹丝不动。B04 对**每个 item** 做教师侧二分，使每个 item 的教师达到同样的 gold 压低量，并用连贯性上限封顶。它只问：**item 间的异质性是否大到值得标定**。

## 1. 问题锚点

- `L7` 文档：ASU 的"平滑强度阈值判定"在代码里是离线人工超参，无运行时校准。
- 项目内两次"结构化分配"都死在**等均值常数**对照上：R2-B（τ 课程，沿训练步）被等均值 `τ=2.25` 在 3/3 seed 击败；R3-1（层-头温度场）未超过等平均 `τ` 全局。**item 轴从未被测**。
- 这也是 1212 的 A07（位置内分配）之外的另一条分配轴；与前车同族，故 `N` 低。

## 2. 机制：目标与梯度的显式构造

对 item `i`、温度 `τ`：`Δ_i(τ)=mean_{t∈S_f(i)}[log q⁰_t(y_t) − log q^τ_t(y_t)]`（**正数＝gold 被压低＝遗忘方向**）。令 `δ = median_i Δ_i(2.0)`（保证与全局 `τ=2.0` **均值匹配**），

$$
\tau_i=\min\Big\{\tau\in\mathcal G:\ \Delta_i(\tau)\ge\delta\Big\},\quad
\tau_i\le\tau^{\mathrm{cap}}_i=\sup\{\tau\in\mathcal G:\ \text{keep\_func}_i(\tau)\ge\kappa\}
$$

`𝒢=[1.2..3.0]` 网格，`keep_func` 为功能词位置上 `argmax q^τ = argmax q⁰` 的占比，`κ=0.9`。目标与梯度与 ASU **同形**，仅 `τ→τ_i`：

$$
\mathcal L_F^{\text{ICT}}=\frac1{|S_f|}\sum_{t}\operatorname{KL}\!\big(q^{\tau_i}_t\Vert p_t\big),\qquad
\nabla_\theta\mathcal L_F^{\text{ICT}}=-\frac1{|S_f|}\sum_t\mathbb E_{v\sim q^{\tau_i}_t}\big[\nabla_\theta\log p_t(v)\big]
$$

### 契约核对

`θ_T=θ_0` ✓；`ΔA` **VACUOUS**；`L_F` 只在 `S_f` ✓；无 `y⁻`/donor；主损失 `λ_F L_F+β L_R` ✓；部署无 hook ✓；`claim_level=false`。

## 3. 为什么可能有效 + 替代解释

**主假设**：全局 `τ` 让一部分 item 欠平滑（遗忘信号弱）、另一部分过平滑（乱码风险）；按 item 标定使每个 item 的遗忘强度更均匀，降低"为了忘最顽固的 item 而过伤其余"。

**替代解释**

1. **纯方差缩减**：收益只来自"分布更窄"，在**等均值常数 τ** 下并无净增益（R2-B/R3-1 的失败模式）。→ 对照：等均值常数。
2. **异质性只是答案长度**：Δ 的离散由长度驱动，不是 item 的真实敏感度。→ 回归掉长度后重算 `CV`。
3. **异质性只是噪声**：单个 item 的 `Δ_i` 不稳定，标定的是噪声。→ D3 的位置折半信度 `r≥0.5`。
4. **标定使用了 gold**：`τ_i` 由 gold 压低量决定。这与 ASU 本身 teacher-forced 使用 gold 前缀一致，部署不依赖；但会让 `τ_i` 与目标事实"耦合"，须在 retain 上确认无同等效应（matched-retain）。

## 4. 最便宜证伪

**D3（纯前向，与 B01/B03 的前向合并计算）**：item 级 `Δ_i(2.0)` 的变异系数 `CV`、欠平滑尾部占比、位置折半信度。`CV` 的 CI 上限 < 0.5 即 `KILL`——全局 `τ` 已足够均匀，没有可标定的空间。

## 5. 对照设计

等均值常数 `τ`（头号对照）、按长度而非敏感度标定的 `τ`（长度对照）、随机打乱的 `τ_i`（乱序）、wrong-item（把 item `j` 的 `τ_j` 用到 item `i`）、matched-retain（在 retain 上同标定）、随机层集、随机位置——全部与被测臂**等预算（逐 item 等均值 τ / 等位移）**。训练臂阶段执行，本轮不跑。

## 6. 淘汰条件

| 代号 | 条件 |
|---|---|
| E1 | D3 `KILL`：`CV` CI 上限 < 0.5，或 `r<0.5`，或尾部占比 < 0.10 |
| E2 | 等均值常数 τ 在 `dF` 与 `dEOS` 上不劣于 ICT（与 R2-B/R3-1 同族，归档） |
| E3 | 长度对照复现 ICT 的全部收益 |

## 7. 与 ASU 的关系 / 为什么不退化

**改了什么**：`τ` 由数据集常数变为 item 函数。**保留了什么**：教师算子、全层、KL、`S_f`、`λ_F L_F+β L_R`。与 R2-B（沿训练步）和 R3-1（沿层×头）不同轴，但**同属"分配"族**，因此默认先验偏悲观，等均值对照是硬门。1212 的 A07 在位置内分配，B04 在 item 间分配，二者互不重叠。外部检索未发现 ASU 的 per-sample 温度后续（一次 lite 查询，**不是**"不存在"的证据）。

## 8. 预注册冻结项

`δ = median_i Δ_i(2.0)`；`𝒢=[1.2,1.4,…,3.0]`；`κ=0.9`；`CV_MIN=0.5`、`TAIL_FRAC_MIN=0.10`、`SPLIT_HALF_R_MIN=0.5`；簇级 bootstrap `B=1000`；层集全 16 层。

## 9. 评分

| 维 | 分 | 依据 |
|---|---:|---|
| I | 7.0 | 负结论（异质性小）同样改变"是否值得做自适应 τ" |
| M | 8.5 | 仅改 `τ` 的取值范围 |
| T | 9.0 | 纯前向，与其他候选共享一次前向 |
| N | 5.0 | 与 R2-B/R3-1/A07 同族；外部未见 per-sample ASU |
| C | 7.5 | 需要每 item 数次前向（可缓存） |
| **S** | **7.525** | 第二档 |

## 10. 诚信声明

设计文档，`claim_level=false`。D3 的数值若已产出，见 `RUN_LOG.md` 与裁决文档；训练臂未跑，**不得**写成"ICT 有效"。
