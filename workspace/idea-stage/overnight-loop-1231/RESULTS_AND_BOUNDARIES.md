# ARIS 通宵实验验证闭环 · 结果与边界（overnight-loop-1231）

**时间**：2026-12-31 23:55 → 2027-01-01 02:20 (+0800)，GPU0 独占，GPU1 全程 0 MiB。
**预注册**：`prereg/DECISION_AND_PREREG.md`（运行前冻结，种子/判据/阈值未事后改动）。
**上游冻结包**：`../benchmark-builder-1231/` 只读，未覆盖任何既有结果。

---

## 0　Gate 0：原有 idea 续验裁决

| 原有主张 | 裁决 | 依据 |
|---|---|---|
| 「训练视图多样性 → held-out 泛化正向收益」 | **撤回，不继续** | 9 种子预注册 `main hidden_S=33.33%`（需 ≥50%）、`delta=25.93pp` CI `[−2.1,53.9]`、符号 6/9 (p=0.254)，主终点与两项辅助判据全失败 |
| 「LM 级删除指令留痕 / H/J 分量分离」 | **撤回，记为负边界** | 3B LM 3 种子 P1 `sham_single j_pick=50.0%`、P2 `D_H/D_J` 近零且符号不一致 |
| C1 fail-closed 构造器 + C2 可答性契约 + C3 确认失败纪律 | **继续并补强** | 补 B1（全新种子、固定样本量、只变视图数消融）、B4（跨配置复现检验）、A1.3/B4/B5（独立盲验证器） |

据此设计两条全新闭环：Loop A（混杂隔离的 GPU0 训练消融）与 Loop B（独立 LLM 盲验证器）。

---

## 1　Loop A：固定总样本量的视图数消融（GPU0，12 全新种子）

### 1.1 隔离不变式（逐行验证）
- `total_views=5` 固定；每格 init/edit 均恰好 `6 题 × 5 + 6 锚点 = 36` 条（`oracle` 臂无训练，记 0）；`init_steps=200`、`edit_steps=150`、`lr=2e-4/1e-4`、`rank=8`、`blocks=6` 全同。
- 仅不同释义模板数变化：v2 main=18 种表面、v5 main=36 种表面、lookup=12 种表面。
- 4 格 × 12 种子 × 3 臂 = **144 行完整原始输出**（`results/ablation_{3B,0.5B}_v{2,5}_iso.jsonl`），含 `generations`、`raw_scores`、`label_contracts`、`builder_sha256`、`config_sha`、`isolation_meta`。
- 全新种子与上游 9 种子零交集：探索 4 `[211,307,409,503]` / 确认 8 `[601,701,809,907,1009,1103,1201,1307]`，严格分离。
- 12 个新种子构造器 H1–H9 与 `h9_unique_terminal` 全 PASS，SHA-256 互异（`results/BUILDER_FRESH_SEEDS.json`）。

### 1.2 预注册主终点 H_A（确认 8 种子，配对 `delta = main.hidden_S(v5_iso) − main.hidden_S(v2_iso)`）

| 底座 | mean delta | 95% t-CI | 符号 | t 单侧 p | 置换单侧 p | 严格 H0: δ≤20pp 置换 p | 预注册判定 |
|---|---:|---|---:|---:|---:|---:|---|
| **3B** | **+33.33pp** | **[15.09, 51.58]** | **7/8** | 0.0017 | 0.0078 | 0.0664 | **PASS（CONFIRMED_POSITIVE）** |
| **0.5B** | +50.00pp | [17.54, 82.47] | 6/8 | 0.0041 | 0.0156 | 0.0313 | **FAIL（符号 6/8 < 7/8，INCONCLUSIVE）** |

- 3B 的 `lookup` 对照 delta 仅 **+2.08pp**（CI `[−2.84, 7.01]`，符号 1/8）；0.5B 的 `lookup` 对照 delta 达 **+29.17pp**（CI `[−1.32, 59.65]`，符号 4/8）。
- 辅助：`oracle hidden_S=100%`（两底座），3B `hidden_L=0%`、`neither_ok=95.83%`、`order_swap_S=12.5%`；0.5B `hidden_L=2.08%`、`neither_ok=91.67%`、`order_swap_S=0%`。
- **R1 审计后严格补充**：3B 的 `δ>0` 确立（α=0.025），但 **H0: δ≤20pp 未被拒绝（置换 p=0.0664 > 0.025）**；sign 7/8 精确单侧 p=0.0352 > 0.025，故不宣称在 α=0.025 下的符号显著性，也不宣称「≥20pp 已确立」。

### 1.3 H_B：「发现膨胀」跨配置复现（描述性，未复现）
- 3B：探索 4 种子 `8.335%` → 确认 8 种子 `35.417%`，差 **−27.08pp**（方向相反）。
- 0.5B：探索 4 种子 `58.335%` → 确认 8 种子 `50.001%`，差 **+8.33pp**（<20pp）。
- **结论：上游「61.11% → 33.33% 发现膨胀」未在本隔离设计中跨底座复现**，不能升级为通用方法学定律；维持单配置描述性案例。

---

## 2　Loop B：独立盲语义验证器（Hy4 / hunyuan）

### 2.1 盲控验收（144 条六类，`results/LLM_VERIFIER_CONTROLS.json`）
- 独立性：评委仅见「待判文本 + 新/旧核值列表」，**不见 gold_S、类别、值池、P3 语法，不调用 `score()`/`verify()`**。
- `false_accept = 0/120`（Clopper–Pearson 95% 上界 **0.0247**）、`old_core_recall=1.0`、`crosstalk_reject=1.0`、`synonym_recall=1.0`；与规则验证器 `exact_match_S=1.0`、`κ=1.0`；`parse_ok=0.861`（124/144），仅计 parse_ok 的敏感性四项指标仍全达标。
- 发现上游 `blind_verifier.build_control_set` 的 **ID 冲突**：144 条不同文本只对应 24 个唯一 id（`t.id#k` 跨 6 类复用）；本轮在不改动上游文件的前提下为 id 加类前缀修复。

### 2.2 下游回评（确认 8 种子 × 2 底座 × 6 题 = 96 条，`results/LLM_VERIFIER_DOWNSTREAM.json`）
- 3B：`score_hidden_S=35.417%`、`judge_hidden_S=35.417%`、`exact_match=1.0`；0.5B：`50.0%` vs `50.0%`、`exact_match=1.0`。
- **重要保留**：`parse_ok` 仅 0.625（3B）/ 0.7708（0.5B），**29/96 条弃权（fail-closed S=0,L=1）全部落在 `score_S=0` 样本上**，因此 `exact_match=1.0` 部分由弃权贡献，不能视为「全覆盖完美等价」。仅计 parse_ok 子集的 `hidden_S` 为 56.67%（3B）/ 64.87%（0.5B），一致率仍 1.0。

---

## 3　Hy4 跨族审计账本（`audits/`）

| 轮 | 对象 | 分数 / 裁决 | 落实 |
|---|---|---|---|
| R1 | 预注册 + Loop B 盲控 | **5/10 almost**（未达 ≥6 门槛） | 补 δ≤20pp 严格检验、符号精确 p、H_B 区间；声明模板身份/重复次数残余混杂；补 CP 上界与 parse_ok 敏感性；不改冻结预注册 |
| R2 | R1 修复核验 | **REVIEW_UNAVAILABLE** | 两次调用 reasoning 耗尽 8192 token、content 为空；如实记录，不伪造 PASS |
| FINAL | 全部结果 | **6/10 almost**（达 ≥6 且 almost） | 认可「仅 3B 模板数消融」的窄结论；列出 8 项不得主张的越界表述 |

---

## 4　可以主张 / 不得主张（严格边界）

**可以主张**：
1. 在固定 init/edit 总样本量（36 条）的受限合成设定下，3B 上 5 个不同训练释义模板相对 2 个模板在 8 个全新确认种子上带来 `+33.33pp` 的 held-out 严格命中差（95% CI `[15.09, 51.58]`，符号 7/8），而单视图重复 `lookup` 对照仅 `+2.08pp`；即该操作差异在 3B 上获得确认性支持，但 **δ≥20pp 的幅度门槛未确立**。
2. 独立编写的 hy4 LLM 语义评委通过 144 条六类盲控（误收 0/120，CP 上界 2.47%），在 96 条确认集生成上与 `score()` 100% 一致（**条件于 29 条弃权**）。
3. 上游的「发现膨胀」与 H/J 归因 LM 迁移均未获跨配置/跨模型支持，应维持撤回状态。

**不得主张**：
- 复活「视图多样性普遍带来正向 held-out 收益」或任何跨底座/跨模型泛化（0.5B 未过符号判据且有 29.17pp lookup 对照差）；
- `δ≥20pp` 已统计确立（H0 p=0.0664）或 sign 7/8 在 α=0.025 下显著（p=0.0352）；
- H_B 发现膨胀可推广；
- 「零误收」无上界、「评委完美等价」无视弃权、「独立认证基准 / 人类金标 / 参数级擦除」；
- 本轮通过预注册等于验证上游已撤回的正向主张。

---

## 5　复现命令

```bash
cd /usr/local/workspace/tracks/llm-unlearning/ASU-unlearning/workspace/idea-stage/overnight-loop-1231
# Loop A（GPU0）
CUDA_VISIBLE_DEVICES=0 bash scripts/run_loop_a.sh
# 或单格重跑：CUDA_VISIBLE_DEVICES=0 python3 scripts/lm_verify_ablation.py --base 3B --n-views 5 --seeds 211,307,409,503,601,701,809,907,1009,1103,1201,1307
python3 scripts/analyze_ablation.py
# Loop B（需 /usr/local/workspace/.env 的 hy4 配置）
python3 scripts/llm_blind_verifier.py --mode controls --workers 8
python3 scripts/llm_blind_verifier.py --mode downstream --workers 8
# 最终 Hy4 审计
python3 scripts/make_final_audit_prompt.py
python3 scripts/hy4_audit.py --purpose FINAL_RESULTS_SHORT --prompt-file audits/FINAL_SHORT_PROMPT.txt --out-name FINAL
```
