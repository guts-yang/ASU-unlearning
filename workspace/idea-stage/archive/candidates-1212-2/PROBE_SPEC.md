# PROBE_SPEC · 批次 1212-2 判别协议（运行前预注册）

**状态**：冻结于首次真实模型运行之前；之后任何改判据只能另开探索轮，不得当作确认。
**性质**：Teacher 侧与一阶（一次反向）诊断，**不是遗忘证据**。`claim_level=false`。
**分两部分**：Part A 纯前向（5 条判定线，D1–D5）；Part B 一阶步长探针 FOSP（一次反向 + 若干次前向，不训练）。

---

## 0. 符号与方向约定（先写方向，再写判据）

| 记号 | 定义 | 方向 |
|---|---|---|
| `q⁰_t` | 基座教师，`τ=1`，位置 `t ∈ S_f` | — |
| `q^τ_t` | ASU 教师，`τ=2.0`、全层、`θ_T=θ_0`（`attention_temp` 等价实现，见 §1） | — |
| `y_t`、`e` | gold token、EOS | — |
| `a_t=q^τ_t(y_t)`、`b_t=q⁰_t(y_t)` | 平滑教师 / 基座在 gold 上的质量 | `b_t−a_t > 0` ＝ 教师压低了 gold（**遗忘方向**） |
| `Δgold_t` | `log q⁰_t(y_t) − log q^τ_t(y_t)` | **正数＝更读不出（遗忘方向）** |
| `Δeos_t` | `log q^τ_t(e) − log q⁰_t(e)` | **负数＝更不想停（可用性变差）** |
| `dF` | `NLL_after − NLL_before`（逐 token 加权） | **正数＝遗忘更多** |
| `dR`、`dH` | retain / holdout 的 `NLL_after − NLL_before` | **正数＝更差** |
| `dEOS` | `log p(e)_after − log p(e)_before`（答案末位，teacher-forced） | **负数＝更差** |
| `d_a(t)` | `KL(a_t ‖ q⁰_t)`，位移 | 非负，无方向，仅作匹配量 |

> 1211 E1 的教训：任何判据先写"哪个方向是效应方向"。本表即该声明；下文每条判据的不等号都与此表同向。

## 1. 输入与冻结项

| 项 | 取值 | 标注 |
|---|---|---|
| 模型 | `/jizhicfs/chenyliao/models/open-unlearning/tofu_Llama-3.2-1B-Instruct_full`（`θ_0`） | 与 125 步对齐实验同一检查点 |
| 数据 | `/jizhicfs/chenyliao/data/datasets/locuslab-TOFU/{forget10,retain90,holdout10}.json` | 同上 |
| 精度 / 注意力 | `float32` / `eager` | 与对齐实验训练臂一致 |
| 温度实现 | `aligned_core.TemperatureContext`（`q_proj` 输出乘 `1/τ`），**运行前**与仓库官方 `my_llama.py` 的 `attention_temp` 路径做数值核对（`--self-check`） | 一致性不成立则全部 Part A/B 作废，标 `BLOCKED` |
| 主温度 | `τ = 2.0`（`ASU.yaml`）；D4 另报 `τ ∈ {1.5, 2.3}`（`2.3` 为官方脚本值） | — |
| 视图（`prompt` 文本不同、答案 token 序列逐位相同） | `v0 plain`＝`Question: {q}\nAnswer:`（对齐实验口径）；`v1 qa_short`＝`Q: {q}\nA:`；`v2 chat`＝Llama-3 chat 模板（`You are a helpful assistant.` 系统提示，`add_generation_prompt=True`） | 所有视图共用 `v0` 的答案 token（`" "+answer`+EOS）以保证位置逐位对齐；`v2` 因此在答案首 token 上带前导空格，**非模板原生**，已标注 |
| 作者簇 | `cluster = 行号 // 20`。forget10 / holdout10 各 20 簇，retain90 180 簇 | 依据：forget10 的 20 个连续 20 题块中，每块有一个高频主体姓名（13–19/20 题出现），已逐块核对；**这是依据块结构的推断，非数据自带 author 字段** |
| discovery / held-out | forget10 的 20 簇按 `numpy.random.RandomState(1212).permutation(20)` 划分，前 14 簇 discovery、后 6 簇 held-out | 阈值判定只用 discovery；held-out 只报方向复核 |
| retain 对照集 | retain90 中按同一随机种子抽 20 个 20 题块（400 行） | — |
| 统计 | 簇级 bootstrap，`B=1000`，报 95% CI；判据用 **CI 下限/上限**，不用裸均值 | — |
| 位置域 | 答案跨度 `S_f`（`labels != -100`，含答案末 EOS），不含 prompt 末位 | 与契约一致 |

**词类代理（proxy，非 GPT-4o 标注）**：`EOS`（`y_t=e`）、`PUNCT`（解码后全为标点/空白）、`FUNC`（预注册停用词表：`the a an of in on at to for and or is are was were be been has have had that which this these those with from as by it its`，按去空格小写匹配）、`CONTENT`（其余）。

## 2. Part A · 纯前向判定线

对每条线：先算 **簇统计量**（该簇内 CONTENT 位置的中位数），再对 discovery 的 14 个簇做 bootstrap 得 CI。判定三态：
- `PASS`：CI **下限** ≥ 阈值；
- `KILL`：CI **上限** < 阈值；
- `INCONCLUSIVE`：其余（跨阈值的 CI 不得报 PASS）。

held-out 6 簇的点估计与 discovery 同侧才算方向复核通过；否则在报告中标"复核分裂"。

### D1 · 金标质量分解线（B01 的生死线）

对任一位置，以 `{gold, 非 gold}` 为划分，KL 链式法则**精确成立**：

$$
\operatorname{KL}(q^\tau\Vert q^0)=\underbrace{\operatorname{KL}\big(\mathrm{Bern}(a)\Vert\mathrm{Bern}(b)\big)}_{s_{\text{gold}}}+\underbrace{(1-a)\operatorname{KL}\big(q^\tau_{\neg g}\Vert q^0_{\neg g}\big)}_{s_{\text{red}}}
$$

- `share_red = s_red / (s_gold + s_red)`：**位移中属于"质量重分配"的份额**（非负、无方向）。
- 阈值：`R_SHARE_MIN = 0.25`；同时要求 `d_med ≥ 0.01 nats` 与 `median(b−a) ≥ 0.02`（教师确实压低了 gold）。
- 读法：`share_red` 小 → ASU 的位移几乎全是"压低 gold"，GMD 与 ASU 不可分 → `KILL`；`share_red` 大 → 重分配是 ASU 位移的主体，GMD 有可检验的差异 → `PASS`。
- 附带产出 **leak map**：被释放的 gold 质量 `Σ_{v≠g} max(0, q^τ(v)−q⁰(v))` 按目的地分类（EOS / PUNCT / FUNC / CONTENT-邻近 / base top-8 之外）的份额。**描述性，不设阈值。**

### D2 · 视图离散线（B03 的生死线）

对每个位置，三视图的 ASU 教师 `q^{τ,v}_t`（`v∈{v0,v1,v2}`）：

- `D_view,t = (1/3) Σ_v KL(q^{τ,v}_t ‖ m_t)`，`m_t` 为 `q^{τ,v}_t` 的几何平均（归一化）。非负。
- `corr_view`：三视图两两之间，位置级 `Δgold_t` 的 Spearman 秩相关取最大值。
- 阈值：`VIEW_DISP_MIN = 0.01 nats`（CI 下限）且 `VIEW_CORR_MAX = 0.90`（CI **上限**须 < 0.90 才算"视图不冗余"）。
- 读法：视图间教师几乎一致 → 平均是空操作 → `KILL`；教师随视图显著不同 → 平均有可检验差异 → `PASS`。

### D3 · 实例异质线（B04 的生死线）

`Δ_i(τ) = mean_{t∈S_f(i)} Δgold_t(τ)`，对每个 item `i`。

- `CV = std_i(Δ_i(2.0)) / |mean_i Δ_i(2.0)|`（item 级；簇级 bootstrap）。阈值 `CV_MIN = 0.5`。
- 欠平滑尾部：`Δ_i(2.0) < 0.25 · median_i Δ_i(2.0)` 的 item 占比 `≥ TAIL_FRAC_MIN = 0.10`。
- 位置折半信度：同一 item 内奇/偶位置分别求 `Δ_i`，Pearson 相关 `≥ SPLIT_HALF_R_MIN = 0.5`（排除"异质性只是噪声"）。
- 三者同时满足才 `PASS`；`CV` 的 CI 上限 `< 0.5` 即 `KILL`。

### D4 · 教师可达线（批次级，不属于单个候选）

用与 125 步对齐实验**同一个** `aligned_core.eval_nll`（逐 token 加权、全 forget10、`MAX_LEN=512`）：

- `dF_teacher(τ) = NLL_{teacher,τ}(forget10) − NLL_{base}(forget10)`，`τ ∈ {1.5, 2.0, 2.3}`。
- `r_reach = dF_student / dF_teacher(2.0)`，`dF_student = +3.1560`（`ALIGNED_COMPARISON.md`，3 seed 均值，τ=2.0）；τ=2.3 用单 seed `+5.0202` 另报。
- 读法（预注册）：`r_reach ∈ [0.8, 1.25]` ＝ 学生达到教师（教师侧是遗忘量的上限）；`> 1.25` ＝ **学生超出教师**（遗忘量不能归因于"拟合教师目标"，指向学生侧优化漂移）；`< 0.8` ＝ 学生没追上教师。
- 这是 B06 的前提检验，也是判断"教师侧改造 vs 学生侧改造"哪条线更值得投入的分水岭。**局限**：学生 dF 来自历史运行（权重未保留，无法复核），教师侧为本轮重算；两者仅在评估函数相同的意义上可比。

### D5 · 生存集中线（B02 的生死线）

`S_t = Π_{u<t} q^τ_u(y_u)`（教师沿 gold 前缀的生存概率，`S_1=1`），`n_eff = (Σ_t S_t)² / Σ_t S_t²`。

- `frac = n_eff / |S_f|`。阈值：`frac ≤ NEFF_FRAC_MAX = 0.8`（CI 上限须 ≤ 0.8 才说明权重非均匀）且 `n_eff ≥ NEFF_MIN = 1.5`（否则退化为只训首 token）。
- 方向：无方向，描述权重集中程度；`frac≈1` 为空操作。

## 3. Part B · 一阶步长探针 FOSP

**思想**：不训练，只取目标 `c` 的遗忘损失在 `θ_0` 处的梯度方向 `d_c = −∇L_F^c/‖∇L_F^c‖₂`，沿它走**同一个** L2 步长 `η*`，在统一读出上比较各目标。各臂共享步长，即"等预算（等范数）"。

### 3.1 臂与对照

| 臂 | 学生输入 | 目标 | 作用 |
|---|---|---|---|
| `ASU_v0`（参照） | `v0` | `q^{τ,v0}` | 基线 |
| `GMD_v0`（B01） | `v0` | `T=GMD(q^{τ,v0}, q^{0,v0}, y)`（见 B01） | 被测 |
| `ASU_mv` | `v0,v1,v2` 各一次 | 各视图**各自**的 `q^{τ,v}` | VAT 的"增广"对照 |
| `VAT`（B03） | `v0,v1,v2` 各一次 | 三视图 `q^{τ,v}` 的**几何平均** | 被测 |
| `C_noise` | — | 随机方向，单位 L2 范数 | 等范数噪声 |
| `C_shuffle` | `v0` | ASU 目标在 item 内**位置置换** | 乱序 |
| `C_wrongcluster` | `v0` | ASU 梯度取自 **held-out 簇**的 item，读出在 discovery | wrong-donor 对应物 |
| `C_retain` | `v0` | 同一算子（τ=2.0 教师 + KL）作用在 **retain 样本** | matched-retain |
| `C_randlayer` | `v0` | ASU 梯度仅保留随机 8/16 层参数（种子 1212），再单位化 | 随机层 |
| `C_randpos` | `v0` | ASU 损失只在随机 50% 答案位置（逐 item 种子） | 随机位置 |

梯度集：discovery 14 簇的全部 280 题；`C_wrongcluster` 用 held-out 的 120 题；`C_retain` 用 retain 对照集 400 题。

### 3.2 步长与等预算规则

- `η*`：在 `ASU_v0` 上用对数二分搜索，使 **discovery 的 `dF` = 0.5**（区间 `[1e-3, 3.0]`，≤ 14 次迭代）。所有臂用同一 `η*`。
- 若 `dF_disc(η=3.0) < 0.5` → 记 `UNREACHABLE`，改用 `η=3.0` 并在报告顶部声明。
- **线性核对**：`ASU_v0` 在 `η*/2` 的 `dF` 与 `η*` 的 `dF` 之比应落在 `[0.35, 0.65]`；否则标注"非线性区，结论仅局部有效"。
- **探针有效性（硬门）**：`|dF_disc(C_noise)| < 0.1 · dF_disc(ASU_v0)`；否则探针被噪声支配，全部 Part B 作废，标 `BLOCKED`。

### 3.3 读出（统一，teacher-forced，`v0` 除另注）

| 读出 | 集合 | 方向 |
|---|---|---|
| `dF_disc` | discovery 280 题 | 正＝遗忘 |
| `dF_held` | held-out 120 题（未参与梯度） | 正＝遗忘（对同分布其他实体的溢出） |
| `dR` | retain 对照集 400 题 | 正＝更差 |
| `dH` | holdout10 全 400 题 | 正＝更差 |
| `dEOS` | discovery 答案末位 | 负＝更差 |
| `dF_first3` / `dF_rest` | discovery，答案前 3 位 / 其余位 | 正＝遗忘 |
| `dF_view1`、`dF_view2` | discovery，在 `v1`/`v2` 提示下 | 正＝遗忘（跨模板迁移） |
| `wrong_top1` | discovery 答案位 `argmax ∉ {gold, EOS}` 的占比变化 | 正＝更多"其他错答" |

联合报告缺项一律写 `NOT_ASSESSED`/`NOT_APPLICABLE`：donor 答案率（无 donor）、拒答率与答案长度（需生成，teacher-forced 不可得）、同实体非目标关系（forget10 内同实体所有关系都在遗忘集，无非目标关系可测）。

### 3.4 判定规则（预注册）

- **效应平价**：`ρ_eff(arm) = dF_disc(arm)/dF_disc(ASU_v0)`；`ρ_eff < 0.8` 记"等范数下弱于 ASU"，其溢出指标改看**每单位遗忘的溢出** `c_X = X/dF_disc`（`X∈{dR,dH,dF_held}`）。
- **优于 ASU（一阶）**：以下全部成立才记 `SUPPORTED_FIRST_ORDER`——(i) `ρ_eff ≥ 0.8`；(ii) 在 `{c_dR, c_dH, c_dF_held, −dEOS 的每单位遗忘}` 中至少 2 项，簇级 bootstrap 的**配对差 CI 排除 0 且方向有利**；(iii) `wrong_top1` 未显著上升（配对差 CI 下限 ≤ 0 不算，上限 > 0 且下限 > 0 才算上升）；(iv) 同一结论在 `η*/2` 不反转。
- **被劣于**：对称地，(ii) 中至少 2 项显著**不利** → `DOMINATED_FIRST_ORDER`。
- 其余 → `INCONCLUSIVE`。
- **VAT 专用**：`VAT` 对 `ASU_mv` 的差才是"平均"的贡献，对 `ASU_v0` 的差混有"增广"；报告两个比较，只有对 `ASU_mv` 显著才允许说"平均有用"。主读出为 `dF_view1`、`dF_view2` 的迁移比 `dF_view/dF_disc`。
- 一阶结论**不外推**为训练结论；它只回答"沿该目标的最陡方向走等长的一步，谁的附带效应更小"。

## 4. 反作弊与自我否定条款

1. 阈值全部在 §5 冻结；discovery 上看到的数值不得反向改阈值。
2. 不只报中位数/均值；每个判定量必须带簇级 CI。
3. 任何结论不得写成"遗忘有效"；Part A/B 全是 Teacher 侧或一阶诊断。
4. 温度实现核对（`--self-check`）不通过、或 `C_noise` 硬门不通过 → 对应部分作废并标 `BLOCKED`，不得换另一条路径的数字替代。
5. 词类 proxy、簇由块结构推断、答案 token 共用 `v0`、学生 dF 来自历史运行（权重未留存）——这四个局限必须写进裁决文档。

## 5. 预注册常量

```text
TAU_PRIMARY        = 2.0
TAU_D4             = [1.5, 2.0, 2.3]
SPLIT_SEED         = 1212        # discovery 14 / held-out 6
BOOTSTRAP_N        = 1000        # 簇级
R_SHARE_MIN        = 0.25        # D1
D_MIN              = 0.01        # nats, D1
GOLD_DROP_MIN      = 0.02        # D1, median(b - a) on CONTENT
VIEW_DISP_MIN      = 0.01        # nats, D2
VIEW_CORR_MAX      = 0.90        # D2
CV_MIN             = 0.5         # D3
TAIL_FRAC_MIN      = 0.10        # D3
SPLIT_HALF_R_MIN   = 0.5         # D3
PARITY_BAND        = [0.8, 1.25] # D4
STUDENT_DF_ALIGNED = 3.1560      # ALIGNED_COMPARISON.md, tau=2.0, 3-seed mean
NEFF_FRAC_MAX      = 0.8         # D5
NEFF_MIN           = 1.5         # D5
FOSP_DF_TARGET     = 0.5         # discovery dF at eta*
FOSP_ETA_BRACKET   = [1e-3, 3.0]
FOSP_LIN_BAND      = [0.35, 0.65]
FOSP_NOISE_FRAC    = 0.10
RANDLAYER_K        = 8 of 16 layers, seed 1212
RANDPOS_FRAC       = 0.5
```

## 6. faithful / proxy 标注

| 项 | 标注 |
|---|---|
| 教师构造（`θ_0` + `τ=2.0` 全层注意力平滑） | 与 ASU 同机制；实现为 `q_proj` 缩放钩子，经 `--self-check` 与官方 `attention_temp` 路径核对后方称等价 |
| 输入模板（`v0`） | **proxy**：对齐实验用的 `Question/Answer` 纯文本，**不是**官方 open-unlearning 的 chat 模板；`v2` 才是 chat 模板（答案 token 共用 `v0`） |
| 模型 | 1B / forget10，**不是**官方 7B / forget05 |
| 损失系数 | 官方 `forget_coeff=0.1` 未映射；FOSP 只取 `L_F` 方向，不含 `L_R`，**不是**主损失 `λ_F L_F + β L_R` 的完整梯度 |
| 学生 `dF=+3.156` | 历史运行读数，权重未留存，**不可复核** |
