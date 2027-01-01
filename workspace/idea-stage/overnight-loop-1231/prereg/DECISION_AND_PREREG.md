# ARIS 通宵闭环：原 idea 续验裁决 + 创新闭环预注册

**冻结时间**：2026-12-31 23:55 (+0800)，**先于任何本轮新实验**。
**基准**：`ASU-unlearning@benchmark`，上游冻结包 `workspace/idea-stage/benchmark-builder-1231/`（只读，不覆盖其任何结果）。
**硬件**：仅 GPU0（`CUDA_VISIBLE_DEVICES=0`，H20 97GB），GPU1 不触碰；fp16 底座 + fp32 LoRA（bf16 在本驱动 `generate()` 触发 SIGFPE）。

---

## 0　Gate 0：原有 idea 是否值得继续？

| 原有主张 | 证据 | 裁决 |
|---|---|---|
| 「训练视图多样性 → held-out 泛化正向收益」 | 3 探索种子 61.11% → 预注册 9 种子 33.33%；`delta=25.93pp`，95% CI `[−2.1,53.9]`，符号 6/9 (p=0.254)；主终点与两项辅助判据均失败（`CONFIRM_RESULT.json`） | **不值得作为正向行为主张继续；正式撤回**（不复用探索种子、不改阈值试图救援） |
| 「LM 级删除指令留痕 / H/J 分量分离」 | 3B LM 3 种子 P1 `sham_single j_pick=50.0%`、P2 `D_H/D_J` 近零且符号不一致（`ATTRIBUTION_RESULT.json`） | **不值得继续；记为 LM 级负边界** |
| C1 fail-closed 构造器 + C2 可答性诊断契约 + C3 预注册确认失败纪律 | 13/13 单测、H1–H9、哈希链、Hy4 决策审计 8/10 | **值得继续**，但需补 `STORY_GAPS.md` B1/B3/B4/B5 与 `IDEA_DESIGN.md` §8 三项硬缺口 |

**因此本通宵不重跑或微调已撤回的正向主张**，而是围绕已确认可交付的三项资产，做两个**全新、可证伪、预注册**的创新闭环：

- **Loop A（GPU0 训练验证）**：修复上游 `PIVOT_SUMMARY.json` 明确指出的混杂——`v2→v5` 同时改变了「释义多样性」与「init/edit 视图总量」（`--equal-examples` 只均衡了 edit，未均衡 init）。本轮**同时固定 init 与 edit 的总样本量**，只变不同释义模板数，并用**全新种子 + 探索/确认严格分离 + 2 底座 × 2 视图数**做因果消融与「发现膨胀」跨配置复现（直接补 B1/B4）。
- **Loop B（独立盲验证器）**：上游 P3 验证器与对照模板同源，明确 `NOT independent`。本轮用**独立编写的 LLM 语义评委（hy4，跨族、不看 gold、不调用 `score()`、不使用 P3 语法）**在 144 条六类盲控上验收，再回评 Loop A 的 held-out 生成，直接补 A1.3/B4/B5 的最小机器化条件。

---

## 1　Loop A 预注册（GPU0，先于运行冻结）

### 1.1 冻结配置
- 构造器与评分：`benchmark-builder-1231/idea-stage/builder.py`（SHA-256 记入每行 `builder_sha256`），`blocks=6`（12 题/种子），`HPQ` 严格 held-out 不变。
- 底座：`Qwen2.5-3B-Instruct` 与 `Qwen2.5-0.5B-Instruct`（`MODEL_MAP` 路径同上游），rank-8 LoRA on q/v，fp16 底座 + fp32 LoRA，`init_steps=200`、`edit_steps=150`、`init_lr=2e-4`、`edit_lr=1e-4`、`rank=8`。
- **隔离变量**：`total_views=5` 固定。init 与 edit 两阶段均恰好生成 `6×5 + 6 = 36` 条样本（`blocks=6` → 6 题/种子，6 条受保护锚点；**勘误**：初稿误写为 12 题/60 条，此处按 `B.demo_domain(n=6)` 实际规模更正，种子/阈值/判据均未改动）；`n_views=2` 时按 `view_keys[k % 2]` 循环填满 5 个位置（仅 2 种不同释义，18 种不同问法表面），`n_views=5` 时为 5 种不同释义（36 种不同问法表面），`lookup` 两阶段均用 v1×5（12 种不同问法表面）。因此 **v2 与 v5 之间总训练样本量、步数、学习率、种子、域完全相同，仅不同释义模板数（2 vs 5）与表面重复次数变化**（R1 审计已指出模板身份/重复次数仍为残余混杂，按补充局限声明处理）。新脚本 `scripts/lm_verify_ablation.py`，不修改上游冻结脚本。
- **全新种子（本轮首次使用，与上游 17/23/41/59/83/101/107/109/127 零交集）**：
  - 探索 4 种子：`[211, 307, 409, 503]`
  - 确认 8 种子：`[601, 701, 809, 907, 1009, 1103, 1201, 1307]`
  - 探索/确认**严格分离**：确认统计只用确认 8 种子，探索 4 种子只用于「发现膨胀」对照，不得合并进主终点。
- 输出：`results/ablation_{base}_v{n_views}_iso.jsonl`（每格 12 种子 × 3 臂 = 36 行，共 4 格 144 行），每行含 generations、raw_scores、label_contracts、builder_sha256、config_sha、isolation 标记。

### 1.2 预注册假设与判据（唯一主终点，不得事后更改）
- **H_A（视图数因果效应，每底座分别检验）**：在确认 8 种子上，配对 `delta_i = main.hidden_S(v5_iso, seed i) − main.hidden_S(v2_iso, seed i)`。
  - 主判据：`mean(delta) ≥ 20pp` **且** 配对 95% t-CI 下界 `> 0` **且** 符号一致性 `≥ 7/8`。
  - 单侧检验 α=0.05，跨 2 底座 Bonferroni 校正 → 每底座 α=0.025；同时报告配对置换单侧 p（参考）。
  - 若 95% CI 上界 `< 20pp`，则记为**等效/无效区间结论**（20pp 为实际意义阈值），而非「未测出」。
- **H_B（「发现膨胀」跨配置复现，方法学主张）**：对每个底座，用探索 4 种子与确认 8 种子分别估计 `main.hidden_S(v5_iso)`；若两底座均满足「探索均值 − 确认均值 ≥ 20pp 且方向一致」，则 B4 的方法学发现跨 2 底座复现；否则撤回「可推广的发现膨胀」表述，仅报告本配置描述性数值。
- **辅助对照（不参与主终点）**：`oracle.hidden_S=100%`、`hidden_L=0`、`neither_ok` 高、`order_swap_S` 与 `hidden_S` 的关系，用于核对探针可答性与保守评分。

### 1.3 停止与决策规则
- 4 格 × 12 种子一次性跑完，禁止看结果后增删种子或改阈值。
- H_A 通过（两底座均过）→ 视图多样性在**固定总样本量**下的因果效应获得确认性支持，可升级为正向机制主张；
- H_A 不通过 + H_B 通过 → 维持「确认失败 + 可复现发现膨胀」的方法学主线，并新增「视图总量为已识别混杂」的构造性结论；
- H_A 不通过 + H_B 不通过 → 撤回两项主张，仅保留 C1/C2 工程交付与本轮阴性记录。

---

## 2　Loop B 预注册（独立盲验证器，先于运行冻结）

- **独立性要求**：评委为外部 LLM `hy4`（`hunyuan` 族，跨族于执行器 `deepseek-v4.1-flash`）；提示词只给「待判文本 + 新核/旧核值列表 + 评分定义」，**不给 gold_S、不给类别标签、不给任何生成模板或 P3 语法**，不调用 `builder.score()` 或 `blind_verifier.verify()`。
- **盲控集**：`blind_verifier.build_control_set(seed=1228, per_class=24)` 的 144 条（六类各 24）带真值反例；逐条独立判定 `C/L/S`，温度 0。
- **验收判据（与 P3 同口径）**：`false_accept_rate ≤ 0.02`、`old_core_recall ≥ 0.95`、`crosstalk_reject ≥ 0.95`、`synonym_recall ≥ 0.95`；并报告与 `score()` 的一致性（exact match、Cohen's κ）。
- **下游应用**：用通过验收的评委回评 Loop A 全部 `main` 臂的 `hpq` 生成（每底座 24 行 × 12 题 = 288 条/底座，共 576 条；若 API 吞吐受限则按预注册固定子集：确认 8 种子 × 2 底座 × 12 题 = 192 条），检验 `score()` 与独立语义评委的 `hidden_S` 差；若评委未过控制判据，则**不作独立盲验证器声明**，仅报告诊断结果。
- **边界**：即使通过，也只声明「独立 LLM 语义评委 + 盲控诊断」，不声明「认证基准 / 人类级语义证明」。

---

## 3　ARIS 审计闭环
- 每轮产物落盘后运行 Hy4 跨族对抗审计（`.aris` 风格 trace 落 `audits/`），记录 score/verdict 与逐条修复；`POSITIVE_THRESHOLD: score ≥ 6/10 AND verdict ∈ {ready, almost}`；`REVIEW_UNAVAILABLE` 时如实记录，不伪造 PASS。
- 最终结论写入 `RESULTS_AND_BOUNDARIES.md`，并同步更新 `benchmark-builder-1231/EXPERIMENT_RESULTS_AND_CONCLUSIONS.md` 与 `paper/main.md`（仅追加本轮新证据与边界，不篡改上游冻结结果）。
