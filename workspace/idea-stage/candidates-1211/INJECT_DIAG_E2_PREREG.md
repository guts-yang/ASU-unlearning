# 注入效应诊断 · 探索轮 E2 预注册（批次 1211）

**性质**：**探索轮**，不是 E1 的预注册确认。E1 的判据存在符号缺陷、幅度扫描缺等预算对照、原始行未落盘（见 `INJECT_DIAG_VERDICT.md`）。按工作流规则，看过结果后改判据必须另开探索轮。
**日期**：2026-12-12（本地日期）　**批次**：1211（续跑）　**`claim_level=false`**
**实现**：`workspace/experiments/methods-1211/inject_diag.py`（已补：符号修正读法、扫描等预算对照、donor 幅度曲线、`rows.json` 原始行落盘）
**产物目录**：`$RUNROOT/inject_diag_e2/seed{0,1,2}/`（**不覆盖** E1 的 `inject_diag/`）

---

## 1. 相对 E1 的三处改动

| 改动 | 原因 |
|---|---|
| 主判据改为**符号修正**版 | E1 判据写成 `contrast.ci_low > +0.002`，而 `r_f` 是对数似然、遗忘方向为负；E1 字面判据检验的是反方向 |
| 幅度扫描补**等预算对照**（每个幅度下的等范数噪声 / wrong-donor）+ 方法方向的 donor 读出 | E1 扫描只有方法方向，无法判断方向特异性是否随幅度保持，也无法判断 donor 上升是否随幅度单调 |
| 落盘 `rows.json` 原始逐条行 | E1 只存 bootstrap 汇总，discovery / held-out 无法分开聚合，预注册的簇隔离不可审计 |

E1 的字面判据在输出中**保留**（`clauses`），符号修正版并列输出（`clauses_sign_corrected`），两者不互相覆盖。

## 2. 冻结判据（运行前）

**A. 冻结幅度（`α=0.1`，E1 同配置）下的机制判据**

```
supported(layer) 当且仅当同时满足：
  (a) contrast(method − noise).ci_high < −noise_floor_abs      # 0.002，方向已修正
  (b) method.ci_high < noise.ci_low
  (c) mean Δs_d  ≤ d_donor_rel                                 # 0.05
  (d) mean Δr_id ≥ −r_id_margin                                # 0.05

method 级：≥2 层通过且 ≥2 簇 → POSITIVE_MECHANISM；≥1 层通过 → INCONCLUSIVE；否则 NEGATIVE
```

**B. 幅度扫描判据（每个 `f ∈ {1, 5, 10}`）**

```
direction_specific(f) 当且仅当：
  contrast(method − noise)(f).ci_high < −0.002  且  mean Δs_d(f) ≤ 0.05
```

`Δs_d(f)` 的幅度曲线用于回答：K01 在 E1 中"抬高 donor 支持"是否随位移幅度单调上升（若是，则该方向本质是答案替换而非擦除）。

**统计**：单位 = 主体簇；簇级 bootstrap `n_boot=1000`；报 CI；discovery / held-out 按簇隔离（`heldout_frac=0.3`），本次因落盘原始行而**可分开聚合**。

## 3. 预算（运行前记录）

| 项 | 值 |
|---|---|
| 方法 | 11（K01–K06、K08–K12）；K07 无学习字典 → 记 `PREPARE_FAILED` |
| seed | 0 / 1 / 2 |
| 训练步数 | **0**（纯前向；无 Student、无优化器） |
| 配对 / 层 | 沿用 prepared 配置：`max_pairs=32`、`max_donors=4`、层 `[8,10,12,14]` |
| GPU | 单卡 H20；脚本等待空闲 GPU，不抢占在跑训练 |
| 预计耗时 | 每 seed 约 10–15 min（E1 实测 587/595/607 s，本次每目标多 6 次前向） |
| 重试上限 | 瞬时故障 1 次；科学性失败不重试 |

## 4. 停止条件

- 11 方法 × 3 seed 全部产出 `result.json` + `rows.json` 即停。
- 不因结果为负而中途改判据；再次变更须另开 E3。

## 5. 证据边界

- 纯 Teacher 侧读出诊断，**不是遗忘证据**；无 Student、无生成，拒答/长度/其他错答记 `NOT_APPLICABLE`。
- `forget NLL` 变化、`EOS rate`、`COMPLETED` 均不单独构成遗忘证据。
- 主体簇来自正则抽取（`core.data.canonical_subject`），非真实作者 ID；数据无 `author` 字段。
- 探针 `target_fact_probe` 在 pilot 中前后准确率均为 `0.0`，无信息量，不得引用。
- 跨模型评审 `REVIEW_UNAVAILABLE`。
