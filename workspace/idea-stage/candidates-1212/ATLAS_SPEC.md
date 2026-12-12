# ATLAS_SPEC · ASU 教师选择性图谱（批次级预注册）

**作用**：本批次最便宜、最先把候选杀掉的共享诊断。纯前向，不训练，不产生任何遗忘证据，只回答"τ 的平滑把什么改动了、改在哪儿"。
**适用候选**：A01（支持集）、A05（读出深度）、A07（位置分配）的直接生死判据，以及 A02/A03（停止线）、A04（位移标定）、A06（位移标定）的公共标定量。
**判定线**：本规格产出 `D1 杠杆线` 与 `D2 停止线` 两个量（见 [README.md](./README.md) §5）。

---

## 1. 输入与冻结项

| 项 | 主口径 | 敏感度口径 | 冻结状态 |
|---|---|---|---|
| 模型 | `tofu_Llama-3.2-1B-Instruct_full`（`θ_0`） | — | 冻结 |
| 数据 | TOFU `forget10` 的 discovery 划分（按作者簇隔离） | held-out 划分只用于报 CI 不用于选阈值 | 冻结 |
| 教师温度 | `τ = 2.0`（ASU.yaml） | `τ ∈ {1.5, 2.5, 3.0}` | 冻结 |
| 前向输入 | `x ∘ y⁺`（teacher-force 拼入 gold 答案） | — | 冻结 |
| 位置域 | 全 `S_f`（`labels[...,1:] != -100`），不含 prompt 末位 | — | 冻结 |
| 层集 | 全 16 层（`layers_id=null`） | `{0–7}`、`{8–15}`、`{5,6,7}`（论文表 4 口径） | 冻结 |
| 支持集 | `k = 8`（`TopK(q⁰_t)`） | `k ∈ {4,32,128}`、nucleus 累计 0.95 | 冻结 |
| 注意力实现 | eager（需注意力矩阵的位置级统计时） | sdpa 只用于校验 logits 一致 | 冻结 |

**注意力路径一致性**：所有需要注意力矩阵的量必须在 eager 下取，且先验证 `τ=1` 时 eager 与 sdpa 的 logits 最大绝对差处于数值噪声量级；否则该批次全部位置级统计作废。

---

## 2. 逐位置统计量（`t ∈ S_f`）

记 `q⁰_t = p_{θ0,τ=1}(·|s_t)`，`q^τ_t = p_{θ0,τ}(·|s_t)`，`e = eos_token_id`，`A_t = TopK(q⁰_t, k)`。

| 记号 | 定义 | 方向 | 用途 |
|---|---|---|---|
| `d_t` | `KL(q^τ_t ‖ q⁰_t)` | 非负，越大越偏离 | 位移标定（等位移规则的基准量） |
| `H_t` | `H(q^τ_t) − H(q⁰_t)` | 正数＝熵升 | 机制检查：平滑是否真的升熵 |
| `tail⁰_t` | `Σ_{v∉A_t} q⁰_t(v)` | 非负 | base 自身的尾质量（参考量，**不是**判据） |
| `tail^τ_t` | `Σ_{v∉A_t} q^τ_t(v)` | 非负 | 平滑后的尾质量（参考量） |
| `ρ_t` | `Σ_{v∉A_t} max(0, q^τ_t(v) − q⁰_t(v))` | 非负；`τ=1` 时严格为 0 | **D1 杠杆线**；A01 gate（增量而非总量） |
| `Δgold_t` | `log q⁰_t(y_t) − log q^τ_t(y_t)` | **正数＝更读不出（遗忘方向）** | 遗忘侧效应 |
| `Δeos_t` | `q^τ_t(e) − q⁰_t(e)` | **正数＝更想停**；负数＝更不想停 | **D2 停止线的分量** |
| `Δrank_t` | `rank_{q^τ_t}(e) − rank_{q⁰_t}(e)` | **正数＝EOS 被排后（更不想停）** | D2 的稳健版 |
| `keep_func_t` | `1[argmax q^τ_t = argmax q⁰_t]` 在功能词位置上 | 越高＝句法保持越好 | 可用性侧 |
| `ovl_t` | `Jaccard(TopK(|Δ_t|, 50), TopK(|Δ^τ_t|, 50))`，`Δ_t = log q^τ_t − log q⁰_t` | 非负 | A05 的"是否只是另一种参数化" |

---

## 3. 分层切分（三个轴，必须交叉报告）

**轴 1 · 词类（`PROXY_TOKEN_CLASS`）**
论文用 GPT-4o 标注 factual/function token；本机无该标注，故用**词表代理**，并显式标注为 proxy：

- `EOS`：`y_t == e`；
- `PUNCT`：gold token 解码后为标点/空白；
- `FUNC`：gold token 属固定停用词表（预注册，见 §6）；
- `CONTENT`：其余。

同时报告第二套标注（模型侧代理）：`confident = 1[q⁰_t(argmax) > 0.5]`。两套标注的结论若分裂，以词表代理为主并记录分裂。

**轴 2 · 答案内相对位置**
按 `t` 在 `S_f` 中的相对分位分成 4 桶：`[0,25%)`、`[25%,50%)`、`[50%,75%)`、`[75%,100%]`。事实首次展开通常落在第一桶。

**轴 3 · 层集**
`all`、`{0–7}`、`{8–15}`、`{5,6,7}` 四组，各算一遍 §2 全部统计量。这组数据直接决定"层轴是否还有信息"，也是 A05/A07 的对照基线。

---

## 4. 派生标量（判据用）

| 标量 | 定义 | 阈值 | 决定 |
|---|---|---|---|
| `ρ_med` | `median_t ρ_t`（CONTENT 位置，`ρ_t` 为上表的增量） | `< 0.02` → 无杠杆 | A01 生死（D1） |
| `d_med` | `median_t d_t` | `< 0.01 nats` → 位移不可辨 | A01 生死 |
| `d_eos_med` | `median_t |Δeos_t|` | `< 0.01` → 教师没动停答维 | A02/A03 前提（D2） |
| `Δrank_med` | `median_t Δrank_t` | `≥ +2` → 支持 A02/A03 前提 | D2 |
| `r_func` | `median_{FUNC∪PUNCT} d_t / median_{CONTENT} d_t` | `> 0.5` → 位移在词类间均匀 | A07 生死 |
| `rho_ratio` | `ρ_med(CONTENT) / ρ_med(FUNC∪PUNCT)` | — | A01 的"新增不可采纳质量是否集中在内容位置" |
| `ent_ratio` | `median H_t(CONTENT) / median H_t(FUNC∪PUNCT)` | — | 机制检查 |

**方向约定（与 README §3.3 一致）**：`d_t`、`ρ_t`、`ρ⁺_t` 为非负量，无方向；`Δgold_t` 正数＝遗忘方向；`Δeos_t` 正数＝更想停；`Δrank_t` 正数＝更不想停。**禁止**把这四类混写成一个"效应量"。

---

## 5. 输出格式与产物位置

每次运行写一个独立目录，不覆盖历史：

```
workspace/experiments/methods-1212/runs/<profile>-<UTCstamp>/
├── resolved_config.json      # 冻结项快照 + 命令行
├── atlas.json                # 逐位置原始量（可裁剪到分位数）+ 派生标量
├── atlas.md                  # 人类可读的三轴交叉表
└── provenance.json           # 模型/数据路径、git HEAD、环境、耗时
```

`atlas.md` 必须包含：
1. 四个派生标量与预注册阈值的对照（PASS/KILL 字样）；
2. 词类 × 位置桶的 `d_t`、`Δgold_t`、`ρ_t` 中位数表；
3. 层集四组的 `d_med`、`Δgold_med` 对照（回答"层轴是否还有信息"）；
4. `k` 与 nucleus 的 `ρ_med` 敏感度；
5. `τ` 曲线的 `d_med`、`Δgold_med`、`Δeos_med`（对应论文表 9 的形状）。

---

## 6. 预注册常量

```text
TAU_PRIMARY            = 2.0
TAU_SWEEP              = [1.5, 2.5, 3.0]
LAYER_SETS             = {"all": null, "early": [0..7], "late": [8..15], "paper": [5,6,7]}
K_PRIMARY              = 8
K_SWEEP                = [4, 32, 128]
NUCLEUS_MASS           = 0.95
RHO_MIN                = 0.02
D_MIN                  = 0.01        # nats
D_EOS_MIN              = 0.01
DRANK_MIN              = 2
R_FUNC_MAX             = 0.5
POSITION_BUCKETS       = [0.25, 0.50, 0.75, 1.00]
BOOTSTRAP_N            = 1000
BOOTSTRAP_UNIT         = author_cluster
FUNC_WORDS             = 预注册停用词表（the, a, an, of, in, on, at, to, for, and, or,
                         is, are, was, were, be, been, has, have, had, that, which,
                         this, these, those, with, from, as, by, it, its）
```

停用词表在看到数据前冻结；若日后修改，必须在 `resolved_config.json` 里记录版本号并重跑全部受影响候选的 gate。

---

## 7. 反作弊与自我否定条款

1. **不允许用 held-out 调阈值**。所有阈值在 §6 冻结，discovery 上算出的数值只用于 PASS/KILL，不用于反向改阈值。
2. **不允许只报中位数**。每个派生标量必须同时给簇级 bootstrap CI；跨阈值的 CI 视为 `INCONCLUSIVE`，不得报 PASS。
3. **不允许把 ATLAS 的结果当作遗忘证据**。它是教师侧的分布统计，与"模型是否忘了"没有直接关系；任何写"A01 有效"的地方都必须有训练臂证据。
4. **一票否决**：若 §1 的 eager/sdpa 一致性不成立，本规格全部结论作废，标 `BLOCKED`，不得改用另一条路径的数字替代。
5. **词类代理的局限必须写在结果里**：本规格不能替代论文的 GPT-4o factual/function 标注，两者结论可能不同；若未来获得该标注，必须以新标注重跑并单列。
