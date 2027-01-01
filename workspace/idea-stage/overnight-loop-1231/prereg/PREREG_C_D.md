# 续验闭环预注册：Loop C（模板身份反平衡）+ Loop D（评委解析稳健性）

**冻结时间**：2027-01-01 02:30 (+0800)，先于任何 Loop C/D 新实验。
**上游依据**：`RESULTS_AND_BOUNDARIES.md` 与 Hy4 FINAL 审计（6/10 almost）指出的最大缺口——Loop A 的 v2=(v1,v2) 与 v5=(v1..v5) 同时改变了「模板身份 / 每模板重复次数（3+2 vs 1×5）」，无法区分「释义多样性/词汇覆盖」与「恰好选中 v1,v2 两个好模板」。以及评委 29/96 弃权全落在 `score_S=0`，使 `exact_match=1.0` 条件化。

**严格不复用**：不重跑、不改 `prereg/DECISION_AND_PREREG.md` 的 H_A/H_B，不复活已撤回的「视图多样性普遍正向」主张；Loop A 全部结果冻结（v2/v5 文件只读）。

---

## Loop C：全部 2-of-5 模板子集反平衡（GPU0）

### 冻结配置
- 底座 `Qwen2.5-3B-Instruct`（唯一，因 0.5B 在 Loop A 未过符号判据且 lookup 对照差 29.17pp），rank-8 LoRA on q/v，fp16 底座 + fp32 LoRA，GPU0（`CUDA_VISIBLE_DEVICES=0`）。
- `blocks=6`、`init_steps=200`、`edit_steps=150`、`init_lr=2e-4`、`edit_lr=1e-4`、`rank=8`，init/edit 均固定 `6×5+6=36` 条，与 Loop A 完全一致。
- **枚举全部 `C(5,2)=10` 个二元子集**：`{v1,v2},{v1,v3},{v1,v4},{v1,v5},{v2,v3},{v2,v4},{v2,v5},{v3,v4},{v3,v5},{v4,v5}`；每子集按 `view_keys[k % 2]` 循环填满 5 个槽（3+2 次重复），仅跑 `main` 臂（oracle/lookup 已由 Loop A 冻结，无需重复）。
- **种子**：只用 Loop A 已冻结的确认 8 种子 `[601,701,809,907,1009,1103,1201,1307]`（不碰探索 4 种子，不新增种子）；5 模板参考 `V5(seed)` 直接取 `results/ablation_3B_v5_iso.jsonl` 的 `main` 臂，不做新训练。
- 输出：`results/counterbalance_3B_{a}{b}_iso.jsonl`（每格 8 行，共 80 行），逐行含 generations/raw_scores/label_contracts/builder_sha256/config_sha/isolation_meta。

### 预注册假设与判据（描述性反平衡，不作多重比较下的显著性主张）
记 `S_ab(seed)` 为二元子集 `{a,b}` 的 `hidden_S`，`V5(seed)` 为 5 模板参考；`m_ab = mean_seed S_ab(seed)`，`M = mean_seed V5(seed)`（Loop A 已得 35.417%）。

- **C1（多样性/覆盖主导，正结果）**：`M > max_ab m_ab` 且 `M − mean_ab(m_ab) ≥ 20pp`。即 5 模板超过**全部** 10 个二元子集（含最优子集），且相对 10 子集均值优势 ≥20pp；若成立，则模板身份/重复次数不能解释 Loop A 的 3B 效应，支持「多模板覆盖」的操作性解释（仍限于本合成域，不跨底座泛化）。
- **C2（模板身份/重复次数主导，负/混杂确认）**：`max_ab m_ab ≥ M`。即存在一个二元子集已达或超过 5 模板，则 Loop A 的 +33.33pp 可由特定模板身份/重复次数解释，**不主张多样性因果效应**。
- **C3（中间情形）**：`mean_ab(m_ab) < M < max_ab m_ab` → 报告为混合：部分模板贡献大于多样性，不作因果归因。
- 辅助报告：10 个子集 `m_ab` 的 min/median/max/sd、每子集 `mean_seed(V5−S_ab)`、每种子排名分布；明确 10 子集共享模板、非独立，故 C1/C2 为**保守反平衡判据**而非 p 值检验。

### 决策规则
一次性跑完 10×8，禁止看结果后挑子集或改判据；无论 C1/C2/C3，均如实写入结论。

---

## Loop D：评委 JSON 解析稳健性（冻结 v2 解析器，不改动语义判定规则）

### 动机（纯工程缺陷，非结果挑选）
v1 评委的 20/144 控制 + 29/96 下游弃权中，失败原因为 `JSONDecodeError: Expecting value: line 1 column 7`——从 `reasoning_content` 回退提取时误取了 prompt 中的规则模板 `{"C": <0|0.5|1>, ...}` 而非最终判定。

### 冻结修复（只改解析，不改提示词/判定定义/温度/样本）
1. 从 `content` 与 `reasoning_content` 收集**全部** JSON 候选，剔除含 `<` / `>` 占位符或字段值不在合法域（`C∈{0,0.5,1}`、`L,S∈{0,1}`）的候选；
2. 取最后一个合法候选；若无则仍 fail-closed `S=0,L=1` 并记 `parse_ok=false`；
3. 保留 v1 报告为 `LLM_VERIFIER_{CONTROLS,DOWNSTREAM}_v1.json`，v2 写入独立文件，另存 `RESULTS/LLM_VERIFIER_V1_V2_COMPARISON.json` 对比 parse_ok、指标与逐项判定差异；
4. 重评对象与 v1 **完全相同**：144 条盲控 + 96 条确认生成（不增删样本、不改 gold）。

### 判据
- v2 控制仍须满足 `false_accept≤0.02`、`old_core_recall≥0.95`、`crosstalk_reject≥0.95`、`synonym_recall≥0.95`；
- 报告 `parse_ok` 提升幅度、弃权能否消除、以及 v1→v2 的判定变更条数（若 >0 须逐条说明）。
- 即使 v2 parse_ok=1.0，也**不**声明「认证基准/人类金标/全覆盖完美等价」，仅声明「同评委同判据下的解析修复与稳健性核对」。

---

## 审计闭环
Loop C 与 Loop D 各自落盘后运行 Hy4 跨族对抗审计，trace 落 `audits/`；`REVIEW_UNAVAILABLE` 如实记录。最终更新 `RESULTS_AND_BOUNDARIES.md` 与上游附录，明确哪些结论被升级、哪些被撤回。

---

## Loop D2 增补（2027-01-01，响应 CD-R1 审计 7/10 almost）

**冻结于重跑之前**：CD-R1 指出 Loop D 未记录 `finish_reason`/token 使用，不能把剩余 27/96 弃权归因于「推理预算耗尽」。本增补不改变评委提示、判定规则或样本，只对 `results/loop_d2_abstention_ids.json` 中冻结的 27 个 v2 弃权项以 `max_tokens=8192` 重评，记录 `finish_reason`、`completion_tokens`、`reasoning_tokens`，并报告：新增可解析条数、与 `score()` 的判定一致率/变更条数、以及新增覆盖样本的误收与 Clopper–Pearson 95% 上界。此为**按弃权选择的定向稳健性检查**，不替换 v1/v2 主报告，不据此声称全覆盖等价。
