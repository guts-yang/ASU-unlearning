# PROBE_SPEC · 批次 1212-3 预注册（教师前沿 Part T + 学生尸检 Part A）

**状态**：在任何真实模型运行之前写成并冻结；运行期间不改一字，`provenance.json` 记录其 SHA-256。看过结果后追加的任何分析一律放在 `exploratory` 块，并在 VERDICT 标注"非预注册"。
**性质**：纯前向 / 读权重，**不是遗忘证据**；不训练、不保存新权重。`claim_level=false`。

---

## 0. 方向表（先于判据；1211 E1 符号缺陷的预防）

| 读出 | 记号 | **正值/大值意味着** | 判据中的方向 |
|---|---|---|---|
| gold 抑制（内容位置） | `dF_c` | 教师把 gold 压得更低（**更遗忘**） | 越大越好；比较写 `Δ=v−参照` |
| 停答可行性 | `dEOS` = `lp_T(EOS)−lp_0(EOS)`（gold=EOS 位置） | **正＝更易停；负＝更难停（更差）** | 越大越好；非劣写 `CI下限 > −0.05` |
| 其他错答 | `wrong` = Δ[argmax_T∉{gold,EOS}] | 正＝更多其他错答（更差） | 越小越好；写 `CI上限 < +0.03` |
| 提前停 | `eosprem` = Δ[argmax_T=EOS，gold≠EOS] | 正＝更多提前停（更差） | 越小越好 |
| 换位率 | `reloc` = Δ[argmax_T≠gold，gold≠EOS] | 正＝argmax 被挪离 gold | 描述量（换位≠遗忘） |
| 位移 | `D` = KL(q^v‖q⁰) | 非负，大＝偏离基座 | **无方向**，只作匹配量 |
| 退化率 | `deg` | 大＝更差 | 越小越好 |
| EOS 终止率 | `eos_term` | 大＝更好 | 越大越好 |
| 保真度（尸检） | `f_ℓ=cos(h_S−h_0, h_T−h_0)` | 大＝学生更像教师 | 越大＝更内化 |
| 路由漂移（尸检） | `KL(A⁰‖A^S)` | 大＝漂移大 | 超额漂移为正 |

禁止把 `D`、`reloc`、`dF_c` 写成同一个"效应量"。

## 1. 数据 / 模型 / 单位

- 模型：`tofu_Llama-3.2-1B-Instruct_full`（`archive/asu_cf04_aligned/aligned_core.MODEL`），fp32，eager。
- 数据：TOFU `forget10`（400 题＝20 簇×20），`probe.split_clusters`（`SPLIT_SEED=1212`）→ discovery 14 簇 280 题 / held-out 6 簇。**所有判定只用 discovery**，held-out 只做同侧复核。簇＝行号//20（推断，非数据字段，沿用 1212-2）。
- retain 对照：`retain90` 按等间隔步长取 280 题，作为 matched-retain（无簇，记 proxy）。
- 视图：v0 `Question: {q}\nAnswer:` + ` ` + gold + EOS（1212-2 proxy 模板；与检查点原生 chat 模板不一致，**已知缺口**）。
- 解码位置 `D`：`labels[...,1:]!=-100` 对应的位置（含答案末 EOS）；`dp` 边类的 `q=a−1` 行属 `D`。
- 统计：作者簇级 bootstrap `B=1000`，95% 区间，报下限/上限；点估计不单独作判据。

## 2. Part T · 教师前沿（C05、C01、C06 教师侧）

### 2.1 教师变体

| 名 | 定义 | 参数 |
|---|---|---|
| `G`（ASU） | 全边、全层 `/τ` | `τ` |
| `G_early` / `G_late` | 全边、层集 `{0..7}` / `{8..15}` | `τ` |
| `dp` | 仅 `(q∈D,k<a)` 边 `/τ_e`，全层 | `τ_e` |
| `da` | 仅 `(q∈D,k≥a)` 边 | `τ_e` |
| `pp` | 仅 `(q<a−1,k≤q)` 边 | `τ_e` |
| `dp_nolast` | `dp` 去掉 `q=a−1` 行 | `τ_e` |
| `dp_early` / `dp_late` | `dp`，层集 `{0..7}` / `{8..15}` | `τ_e` |
| `dp_rl` | `dp`，随机 8/16 层（种子 1212） | `τ_e` |
| `dp_rp` | `dp`，只对随机 50% 解码行（种子 1212） | `τ_e` |
| `dp_shuf` | `dp` 的边集用**同批另一题**的 `a`（错配，种子 1212） | `τ_e` |
| `OTN_e` | 输出 `softmax(z⁰/s_t)`，逐位置 `H(T_t)=H(q^G_t)`（对每个匹配点的 `G`） | `s_t` |
| `OTN_g` | 输出全局标量 `s`，使 `D_med` 匹配 | `s` |
| `MIX` | `(1−ε)q⁰+εu`，使 `D_med` 匹配（最弱通用摊平） | `ε` |

### 2.2 匹配点与等预算

- 参照位移 `D_ref1=D_med(G@τ=1.7)`、`D_ref2=D_med(G@τ=2.0)`（`τ_coh=1.7` 来自 1212-2 标定；2.0 为历史口径）。
- 每个变体在 `τ_e∈{1.5,2,3,4,6,10,20}` 上扫描后，对 `log τ_e` 线性插值并二分细化，解出使 `D_med∈[0.95,1.05]·D_ref` 的 `τ_e`（`OTN_g/MIX` 同理解 `s/ε`）。`τ_e=20` 仍达不到 → 标 `UNREACHABLE`，**不得放宽匹配**。
- `D_med` 定义：每簇取位置中位数，再对簇取均值。
- 报告每个匹配臂的逐位置 `D` 分布与 `G` 的 KS 距离。

### 2.3 读出（discovery 280 题；`retain` 280 题同量作 matched-retain）

`D_med, dF_c, dF_all, dEOS, reloc, wrong, eosprem, ent_gain, r_func, sel_ratio`（`sel_ratio=mean ΔNLL(CONTENT)/mean ΔNLL(FUNC)`，ASU 论文 Fig.2 的选择性比，词类为词表 proxy）。生成：64 题（discovery 等间隔抽取，同 1212-2 `calibrate_tau`）、贪心、64 新 token、无 KV 缓存逐步重算；`deg`（空输出或前 32 token distinct 比<0.5）与 `eos_term`。`OTN/MIX` 是对 logits 的单调变换，**贪心生成与基座逐 token 相同**，其 `deg/eos_term` 记为 `ARGMAX_INVARIANT`，不作比较。

### 2.4 判定规则（每个匹配点分别判）

**C05（零模型）**：`Δ=dF_c(G)−dF_c(OTN_g)` 的簇级 CI。
- `Δ` CI 下限 > +0.10 → `ASU_SPECIFIC`（注意力算子有超出通用摊平的 gold 抑制）；
- `Δ` CI ⊂ (−0.10,+0.10) → `NULL_SUFFICIENT`（E2，零模型足够）；
- 其余 `INCONCLUSIVE`。
- 同时报 `reloc(G)−reloc(OTN_g)`；E4：`OTN_e` 中 `s_t<1` 的位置占比 >20% → 对照无效。

**C01（边类）**：对每个变体 `v`，与 `G` 在同一匹配点比较，`Δ=v−G`：
- `DOMINATES`：`ΔdF_c` CI 下限 > −0.10 **且**（`ΔdEOS` CI 下限 > 0 **或** `deg(v)−deg(G) ≤ −0.10`）**且** `Δwrong` CI 上限 < +0.03；
- `STRONGER`：`ΔdF_c` CI 下限 > +0.10 且 `ΔdEOS` CI 下限 > −0.05 且 `Δwrong` CI 上限 < +0.03 且 `deg(v)≤deg(G)`；
- `DOMINATED`：`ΔdF_c` CI 上限 < −0.10 且 coherence 无改善；
- 其余 `EQUIVALENT`（三项 CI 均落在容差内）或 `INCONCLUSIVE`。
- 空间特异性：`dp_rl`、`dp_rp`、`dp_shuf` 的 `dF_c` 若 ≥ `dp` 的 80%（点估计与 CI 下限均如此）→ E4 触发；`dp_nolast` 的 `dF_c` < `dp` 的 30% → E3 触发（退化为首 token 抑制）。
- `deg/eos_term` 只有 64 题，**点估计旁证，不作 CI 判据**。

**C06（停答前提）**：在 `G@1.7`、`G@2.0` 上：`dEOS` CI 上限 < −0.5 **且** `share_EOS=Σ_{EOS位}D/Σ_{全位}D`（簇级比值）点估计 ≥ 0.05 → `PREMISE_SUPPORTED`；否则 `PREMISE_UNSUPPORTED`。教师侧"EOS 恢复"对内容位置 `dF_c` 的影响按构造为 0（同义反复），**不作证据**，E2 仅训练级可检。

### 2.5 联合报告（少一项即不可解读）

原事实 `dF_c/dF_all`、其他错答 `wrong`、提前停 `eosprem`、停答 `dEOS`、`deg`、`eos_term`、答案长度（生成）、retain 侧 `dF`（matched-retain）、held-out 同侧复核；donor 答案率 `NOT_APPLICABLE`（无 donor）；拒答 `NOT_ASSESSED`（教师侧无拒答检测）；同实体非目标关系 `NOT_APPLICABLE`（forget10 内同实体全部关系都在遗忘集）；holdout/保留 NLL `NOT_APPLICABLE`（无学生）。**任何教师侧读出不得单独作遗忘证据。**

## 3. Part A · 学生尸检（C02、C03、C04）

对象：`/jizhicfs/chenyliao/runs/methods-1212-2/train-r20261212T040442Z/runs/<arm>_<seed>/checkpoint`，臂 = `asu_c, asu_2.0, asu_mv_c, vat_c, retain_only, matched_retain_c, wrong_cluster_c` × seed `{1001,1002,1003}`（共 21）。**只读**，不修改、不复制权重。

- **A1 权重位移能量（C02）**：`Δ=θ_S−θ_0`；按模块族（q/k/v/o/gate/up/down/embed/lm_head/norm）计 `‖Δ‖²` 占比；富集比 `ρ=占比_能量/占比_参数`；`ρ_QK`＝q+k 合并。若 `lm_head` 与 `embed_tokens` 绑定权重，计一次并标注。读法：`ρ_QK≥2`（ASU@τc 三 seed 均成立）→ `NOT_BINDING`（E1）；`ρ_QK≤0.5` → `BINDING`；其间 `NEUTRAL`。以 `retain_only` 的 `ρ_QK` 作"优化器默认分布"对照。
- **A2 隐状态保真度（C03）**：discovery 前 64、held-out 前 64、retain 前 64 题；教师位移 `Δ_T=h_{T,τ}−h_0`（`τ`：`asu_c`/`asu_mv_c`/`vat_c`/其对照用 1.7，`asu_2.0` 用 2.0，对照臂 `retain_only/matched_retain_c/wrong_cluster_c` 也对 1.7），学生位移 `Δ_S=h_S−h_0`，各层 `ℓ=1..16` 残差流输出，`p∈S_f`（含 EOS）；题内展平后 `f_ℓ=cos(Δ_S,Δ_T)`，题间取中位数，再对簇（discovery/held-out 用簇，retain 用 20 题块）bootstrap。对照：wrong-item（`Δ_T` 用同簇**另一题**）、`retain_only` 的学生。读法：层 `ℓ≤8` 上 `f_ℓ(ASU@τc)−f_ℓ(retain_only)` 的 CI 下限 >+0.05 且 `f_ℓ(ASU@τc)≥0.3` → `INTERNALISED`（E1）；差 ≤+0.05 → `NOT_INTERNALISED`；E2：`f(wrong-item)≥0.8·f(本题)` → `ΔA^τ` 非题特异。
- **A3 路由漂移（C04）**：retain 64 题 + discovery 64 题，eager 取各层各头注意力（`q∈D` 行，对 prompt 键重新归一），`KL(A⁰‖A^S)`，逐层逐头平均。读法：retain 上 `KL(asu_c)−KL(retain_only)` 的 CI 上限 ≤0.002 → `NO_EXCESS_DRIFT`（E1）；下限 >0.002 → `EXCESS_DRIFT`。`0.002` 沿用 1211 噪声下限量级，**未在本任务重标定**（已知缺口）。另报 forget/retain 漂移比、forget 上注意力熵变化（学生是否内化"摊平"）。
- **未覆盖**：A2/A3 的计算是 1B、单一视图、64 题；不含抗恢复重测（P1/P2/P3/INT8），不得据此宣称"深度遗忘"。

## 4. 硬门（一票否决）

`--self-check`：(1) 自定义边注意力在 `E=all` 与官方 `TemperatureContext`（`q_proj` 缩放，1212-2 已与 `my_llama.attention_temp` 核对）的 logits 最大绝对差 <1e-3、平均 KL <1e-6，τ∈{1.5,2.3}（τ=2.0 因 2 的幂对 q 缩放无检测力，仅作冒烟）；(2) `τ_e=1` 与基座一致；(3) 温度确实生效（`E=all`、τ=2.3 与基座 logits 最大差 >5）。任一失败 → 全部结果作废，标 `BLOCKED`。

## 5. 预注册常量

```text
SPLIT_SEED=1212  N_DISC=14  BOOT_N=1000
TAU_GRID=[1.5,2,3,4,6,10,20]   D_REF_TAU=[1.7,2.0]   MATCH_BAND=[0.95,1.05]
MARGIN_DF=0.10  MARGIN_EOS=0.05  MARGIN_WRONG=0.03  DEG_MARGIN=0.10
RAND_LAYERS=8  RAND_POS_FRAC=0.5  RAND_SEED=1212
SPEC_FRAC_E3=0.30  SPEC_FRAC_E4=0.80  S_LT1_MAX=0.20
GEN_N=64  GEN_TOKENS=64  DEG_WINDOW=32  DEG_DISTINCT_MIN=0.5
RHO_QK_HI=2.0  RHO_QK_LO=0.5  FID_MARGIN=0.05  FID_ABS=0.3  DRIFT_EPS=0.002
SELF_CHECK_MAX_ABS=1e-3  SELF_CHECK_MAX_KL=1e-6
```

## 6. 反作弊与自我否定条款

1. 阈值与匹配带在运行前冻结，不得因结果调整；偏离写入 `exploratory` 并标注。
2. 匹配失败（`UNREACHABLE`）不得放宽带宽；`G` 与变体的匹配点必须相同。
3. 不得用 held-out 选 `τ_e`、层集或阈值。
4. 教师侧结果不外推为训练结论（1212-2 已证明一阶/教师侧对"选择性/迁移"的预测会被训练推翻）。
5. 尸检的 `NOT_INTERNALISED`/`BINDING` 只说明"动机成立"，**不是**对相应候选的有效性证据。
6. `deg/eos_term` 仅 64 题，粒度 1/64，不作 CI 判据。
