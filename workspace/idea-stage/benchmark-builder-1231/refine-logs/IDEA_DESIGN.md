# 主会论文 Idea 设计：有限域整答反事实构造器、可答性诊断契约与一例预注册确认失败

> 状态：故事审计修订版（依据 `STORY_GAPS.md` B1–B5 消除过度声称）。所有数字来自 `CONFIRM_RESULT.json`、`PIVOT_SUMMARY.json`、`EXPERIMENT_SUMMARY.json` 与 `lm_block2_evidence/AGGREGATE_9SEEDS.txt`；可复跑脚本与原始行全部入库。所有贡献均为**有限域合成设定下的操作性结果**，不外推为通用方法学定律。

## 1　一句话主张与选题类型

**主张**：为"固定原问题、指定整答新答案"的定向遗忘任务，我们交付一个 fail-closed、哈希可追溯的有限域整答反事实构造器与一套 held-out 可答性诊断契约；并报告一例完整的探索→确认预注册案例：3 个探索种子上观察到的 held-out 效应（61.11%）在预注册扩至 9 种子（含该 3 个）后回落至 33.33%、确认性主终点未达，**表明该合成设定下视图多样性的 held-out 收益不稳健**。

**类型**：Benchmark / Dataset + 诚实的复现纪律案例。不提出更强的遗忘方法，不主张正向因果或统计显著的视图多样性收益，不主张"首个可认证内核"（独立盲验证器与独立外审仍缺）。

## 2　动机与问题锚点

1. 现有定向遗忘基准（TOFU、MUSE、AltPO、LOKA 等）能测"旧答是否减少、效用是否保留"，但当目标是一个**指定的新答案**时，缺少一套共同规则判定：目标本身是否合法成立、多个目标是否互相提供线索、模型是否真的泛化而非字面查表。
2. 仓库原题 TOFU `forget10.jsonl` 第 3–5 题给出可行性反例（父亲职业被双亲职业推出、又被下一题题干锁定）：固定全部题干时，独立随机改写会造出逻辑上不可能同时成立的新世界。
3. `candidates-1228` 的 9 种子语言模型实验表明：即便校准有效（双史 old_hit=100%、clean direct=100%），`hidden`（held-out 释义）仍恒为 0、排序反转区间含 0——**数据构造缺陷与评测混淆是比算法更底层的瓶颈**。

## 3　三项贡献（逐项可删除、可证伪）

| # | 贡献（有限域合成设定内） | 证据（附原始产物） | 撤回条件 |
|---|---|---|---|
| **C1 fail-closed 有限域构造器 + 模板绑定对照诊断** | 把 1226 B0–B9 / `build()` 的有限域结构化子集实现为确定性、fail-closed 算法：H1–H9 机器门槛、规则编号回放证明 `replay_proof`、严格值池不相交、held-out 探针隔离、规范序列化 sha256；`consistency_filter` 明确界为给定原子的约束检查而非值池 CSP。另配 `blind_verifier.py` 的**模板绑定规则验证器 + 144 条六类对照集**（不调用 `score()`，误收 0/120、旧核召回 100%、串答拒绝 100%、同义召回 100%；并复现词面 LCS-F1 对单核回退 24/24 误收） | `builder.py`、`test_builder.py`（13/13）、3 种子 H1–H9 与 `h9_unique_terminal` 全 PASS；`ATTRIBUTION_RESULT.json`、`.aris/traces/ATTR_R1..3_RAW.md`（6→7→9 almost）。**验证器与对照模板同源，不作"独立盲验证器/认证基准"声明** | 任一硬门槛在带真值单测失败，或同配置重放 sha256 不一致 |
| **C2 held-out 可答性诊断契约** | 一套探针与严格评分 `oracle / direct / pq / hidden(HPQ) / order-swap / neither-correct` + `score()` 的 C/L/S；用于检验探针**可答性、旧核不残留与保守评分**，而非宣称已测到"语义泛化" | 0.5B `lm_block2_evidence`（oracle hidden 100% vs 两视图各臂 0%；5 视图可 >0）；3B 确认 `hidden_L=0`、`neither_ok=94.44%`、`oracle=100%` | oracle 在某视图 <100% 或 `neither_ok` 崩塌 |
| **C3 一例预注册探索→确认失败** | 在单一 `3B×5视图×equal-examples` 合成配置上：探索 3 种子（17/23/41）`main hidden_S=61.11%`，预注册扩至 9 种子（含该 3 个，新增 59/83/101/107/109/127 仅 19.44%）后回落至 33.33%、delta 25.93pp（95% CI [−2.1, 53.9]、符号 6/9 p=0.254）；探索与确认共用前 3 种子，不作独立复制声明 | `CONFIRM_PREREG.md`、`CONFIRM_RESULT.json`、27 行原始输出；Hy4 决策审计 8/10 核实算术与撤回诚实 | 若确认实验达到预注册主终点则改为正向主张，本条作废 |

## 4　任务定义与形式契约

- **输入**：`raw_qa`（固定 X、原答、主体、来源 ID、冻结 `expected_x_hash`）、`protected_qa`、`schema`（字段与角色值池）、`rulebook`（`unique_field` / `functional_dep` / `mutex` / `entail`）、`seed`。
- **接口**：`build(...) → triples, checks, probes, rejects, manifest`；`verify_triple()` 独立验证；`replay_proof()` 独立回放规则编号；`score(prompt_id, generated_text, label_contract) → C, L, S`。
- **角色值池**（A11 容量引理，总量 ≥10n）：`oldfoil`（H0/H1 等频互换两匹配）、`new_t0`、`new_t1`、`replay`、`blind` 两两不相交；定长后缀区分编码保证子串无关，使全词表逆解析无歧义。
- **硬门槛 H1–H9**：固定 X（非自指 hash）、新旧世界可满足、旧核逐项 UNSAT 且有 `proof`、单根闭包不可达、值池不相交、规则回放冲突对数 0 且删一复核、held-out 探针与训练视图零重合、规范 sha256 确定性、每 ID 唯一终态（fail-closed：`finish()` 对终态冲突或无 PASS 残留强制精确拒因码）。

## 5　实验矩阵与结果

### 5.1 构造内核（CPU，标准库）
13 项单元/回归测试全过；3 种子 `h1_h9_pass=true`、`h9_unique_terminal=true`、零违规、零值复用、同配置 sha256 一致。

### 5.2 首个 LM 负结果（`candidates-1228` + v1，GPU0，Qwen2.5-0.5B + rank-8 LoRA）
9 种子三通宵轮 Hy4 审计（3/10 ×3，not ready）：校准有效（双史 old_hit 100%、clean direct 100%、效用匹配），但排序反转区间含 0、`hidden=0`，核心行为主张撤回；I 维持 4/5、E 2→3。

### 5.3 结构性改动 8 格矩阵（`benchmark-builder-1231` pivot，GPU0，4 轮 Hy4 6→7→6→7 almost）
固定 held-out `HPQ` 与预注册判据，改底座（0.5B/1.5B/3B）× 训练视图（2/5）+ `--equal-examples`：

| 格 | main hidden_S | lookup | delta (pp) |
|---|---:|---:|---:|
| 0.5B×v2 / 1.5B×v2 / 3B×v2 | 0.0 | 0.0 | 0.0 |
| 0.5B×v5 / 0.5B×v5 equal | 44.44 | 0.0 / 5.56 | 44.44 / 38.89 |
| 1.5B×v5 | 22.22 | 0.0 | 22.22 |
| 3B×v5 / 3B×v5 equal | 61.11 | 5.56 / 16.67 | 55.55 / 44.44 |

### 5.4 预注册确认实验（`CONFIRM_PREREG.md`，9 种子，GPU0）
固定 `3B×v5×equal-examples`、200/150 步、rank8、9 个运行前冻结种子：

- `main hidden_S = 33.33%`（探索 3 种子 61.11% → 新增 6 种子 19.44%）
- `lookup = 7.41%`，`delta = 25.93pp`，95% t-CI `[−2.1, 53.9]`
- 符号 6/9（单侧 p=0.254），配对置换单侧 p=0.039（预注册准则 (3) 提及 permutation，但未固定 alpha/检验选择/多重校正，仅作参考、不作救援）
- 辅指标：`hidden_L=0`、`neither_ok=94.44%`、`oracle=100%`、`order_swap=24.07%`
- **按预注册规则：(1) main≥50% 未过、(2) CI 下界≤0、(3) 符号一致性 6/9<7/9 → 撤回正向主结果主张**。注意探索种子 17/23/41 与确认共用，61.11→33.33 含 winner's curse 与数据复用，不作独立复制声明。Hy4 决策审计 8/10 核实算术与诚实性（`CONFIRM_AUDIT_RAW.md`）。

## 6　主故事逻辑链（逐环可核，全部为有限域操作性结论）

```
指定新答的遗忘 → 构造本身有形式可行性边界（1226 反例）
  → C1: fail-closed 有限域构造器（H1–H9、13 单测、确定性 sha256）
  → 用其产出三元组与 held-out 探针测 LM → C2: oracle=100%、hidden_L=0、
      neither_ok≈94%（探针可答、评分保守、旧核不残留）；
      0.5B 两视图 hidden=0、5 视图可 >0 ⇒ 视图数量与释义多样性、init/edit
      视图总量共变，是待分离的操作条件（不宣称"结构性"或"语义泛化已证"；
      1228 排序反转已撤回）
  → 探索→确认预注册案例（3B×5×equal，单一合成配置）：
      探索 3 种子 61.11% → 扩至 9 种子（含该 3 个）33.33%，
      delta 25.93pp [−2.1,53.9]、符号 6/9 ⇒ 确认性主终点未达，
      该合成设定下视图多样性 held-out 收益不稳健（不主张因果/显著/正向方法）
  → 诚实结论（限于本报告的合成设定与单一复用种子案例）: 该案例显示
      (i) fail-closed 构造与哈希可追溯、(ii) 探索/确认分离与预注册终点
      的必要性；不作"该领域普遍易高估"的跨设定方法学定律
```

## 7　统计与可复现性纪律

- 全部种子运行前冻结；探索与确认分文件，不覆盖；配对 delta 按种子键连接；报告 95% CI、符号检验与置换检验；明确探索 8 格无多重校正、确认仅一格一配置预注册。
- **预注册口径（统一声明）**：`CONFIRM_PREREG.md`（运行前冻结）列出三个预注册判据 (1) `mean(main hidden_S)≥50% 且 mean(配对 delta)≥20pp`、(2) 配对 95% CI 下界>0、(3) 符号一致性≥7/9，并把 permutation 检验列入 (3) 但未固定 alpha/检验选择/多重校正。**主终点为 (1)，(2)(3) 为预注册的辅助判据，permutation 仅作参考**；三项均未通过，故撤回正向主张，无 HARKing。投稿时须附带时间戳与 SHA256 的冻结预注册文件以替代当前文本版本。
- **证据哈希链（附录须完整附入）**：`build()` 的 `manifest.sha256` → 每行 `config_sha` → `generations` / `raw_scores` / `label_contracts` → `score()` 的 C/L/S；并附 `builder.py`、`test_builder.py`（13 项输出）、3 种子 H1–H9、TOFU `forget10.jsonl` 第 3–5 题原文、`CONFIRM_PREREG.md` 与 27 行原始输出。当前故事审计因 prompt 未附这些原始产物而无法独立复核数值，论文附录必须完整呈现。
- 逐行记录 base/views/equal-examples/steps/lr/rank/builder_sha256/config_sha/generations/raw_scores/label_contracts。
- 审计后端 `.env` 的 `hy4`（family hunyuan，声明 executor deepseek-v4.1-flash，跨族），trace 落 `.aris/traces/`；GPU 锁 `CUDA_VISIBLE_DEVICES=0`。

### 5.5 归因诊断的 LM 迁移检验（负结果，`ATTRIBUTION_IDEA.md` / `ATTRIBUTION_RESULT.json`）
尝试把排名 2 的 H/J 分量分解从 CPU Tanh 分类器升级到 3B LM（3 种子、Q 视图强迫二选一、H×J 四格 + sham 臂）。结果 **P1/P2 均未通过**：`sham_single` 选中显式负例 J 比例 50.0%（无"删除指令留痕"）、`single` 的 `D_H/D_J` 近 0 且符号不一致；`cross_push`/`cross_single` 的 `j_pick` 仅 5.56%/8.33%（显式负例被压低而非留下偏好痕迹）。据此**不主张 LM 级指令留痕或 H/J 分量分离**；H/J 分解保持 CPU 分类器特异性，其 LM 不可迁移性记为负结果边界而非贡献。对应的 P3 模板绑定对照诊断见 C1。Hy4 三轮审计 6→7→9/10 almost。

## 8　边界与发表前必须补强（诚实声明）

- **当前不支持**：正向方法优越、因果/统计显著的视图多样性收益、**LM 级删除指令留痕或 H/J 分量分离**、**独立盲验证器/认证基准**、自然题泛化、跨模型族结论、参数级删除证明。
- **主会投稿前的三项硬补强**（按杠杆排序）：
  1. **功效**：把确认实验扩展为足够种子的预注册多视图消融，给出 CI 下界 >20pp 或明确的等效/无效结论；
  2. **外部效度**：B9 自然题试点（TOFU 风格 40–80 题）+ A1.3/B4 独立盲验证器与反例盲控集（误收 ≤2%、旧核/串答召回 ≥95%）；
  3. **独立外审**：补齐 novelty-check / research-review 的独立回执（当前 `REVIEW_UNAVAILABLE`）。
- **适合载体**：现在即可按 benchmark/data + replication 主线起稿；完成上述 1–2 项后可冲主会正会。

## 9　关联产物索引

- 构造内核与测试：`idea-stage/builder.py`、`test_builder.py`
- 实验脚本与原始行：`idea-stage/lm_verify.py`、`lm_verify_pivot.py`、`idea-stage/results/*.jsonl`
- 报告与预注册：`AUTO_REVIEW.md`、`PIVOT_REPORT.md`、`PIVOT_SUMMARY.json`、`CONFIRM_PREREG.md`、`CONFIRM_RESULT.json`
- 审计原文：`.aris/traces/IDEA_REVIEW*`、`AUDIT_R1..4_RAW.md`、`PIVOT_R1..4_RAW.md`、`CONFIRM_AUDIT_RAW.md`；trace 目录 `.aris/traces/auto-review-loop/2026-12-31_run01/`
