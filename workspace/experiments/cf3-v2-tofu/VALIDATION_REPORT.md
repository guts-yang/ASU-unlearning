# CF3-v2 候选方法在 TOFU 反事实对上的验证报告

- 日期：2026-12-13（第三版：实施阶段 1+2 改进，并启用锚点替换与极性联动）
- 构造脚本：`build_pairs.py`；诊断脚本：`run_diagnostics.py`（零训练步，纯前向）
- 模型：`locuslab/tofu_ft_llama2-7b`（TOFU 官方全量微调），H20，bf16
- 提示模板：`[INST] {q} [/INST]{a}`（open-unlearning 的 Llama-2-7b-chat 口径）
- **证据分级：`evidence_level: mechanism-based`，`claim_level: false`，`validation_status: not-run`。**
  本轮只做零训练步判别，未训练、未评估遗忘效果；任何数值都不得作为"知识被遗忘"的证据。

## 1. 数据集构造

输入：TOFU `forget10`（400 条）作 $z^+$，`retain90`（3600 条）按作者聚合成 154 个事实组作 $z^-$ 取值来源。

| 项 | 数值 |
|---|---|
| $z^+$ 候选 | 400 |
| 构造成功 | **82（20.5%）** |
| 无效 | 318 |
| 构造模式 | 问句槽位 67 + 锚点替换 15 |
| 使用的 donor 作者 | 58 |
| 并列发问（多目标槽配套替换） | 1 |
| 极性翻转 | 0（无触发） |
| 每对含控制组 | 82/82 |

槽位分布：book 34、genre 19、name 14、father_job 10、mother_job 8、award 4、birthdate 2、birthplace 1。

### 1.1 口径 (a)：只替换事实主体（违规 0 对）

1. **修饰语不动**：`a respected athlete` → `a respected Registered Nurse`。
2. **实体整体替换**：人名、地名、日期、奖项全名、书名、题材名不拆分。
3. **硬校验前置**：抽取阶段即过滤含代词/谓语动词/连接词/源作者名的片段（不再事后判无效）。
4. **冠词兼容前移**：a/an 不兼容的 donor 值在候选阶段就被排除，冠词本身永不改写。
5. **可重复槽全部替换**；**span 重叠即无效**；**职业槽模式在 `while`/`but`/`whereas` 处截断**。

### 1.2 本版新增的两类构造

**锚点替换（15 对，`construction: "anchor"`，`skeleton_preserved: true`）**
开放式问句无法按问句定槽，但答案通常含可识别的事实锚点。只替换锚点、保留论述骨架；若锚点取值同时出现在问句中（替换后会与不变的 $q$ 矛盾），判 `anchor_conflicts_with_question`（11 条）。
例：`Can you name an example of X's work that is influenced by her life experiences?`
`One of X's books, "The Immutable Laws of Engineering Leadership: A Blueprint", was noticeably influenced by her father's work as a civil engineer…` → 仅书名被替换，其余逐字保留。

**极性联动（已实现，本轮触发 0 次）**
是非题若命题指向**原值**（问句提及该值），替换后命题为假，肯定回答翻转为否定；否定回答不自动翻转。规则已就位，当前 51 条是非题因未识别目标槽仍判无效。

### 1.3 无效原因（318 条）

| 原因 | 数量 |
|---|---|
| `open_ended_question`（答案中无可用锚点） | 124 |
| `no_target_slot_detected` | 80 |
| `yes_no_question` | 51 |
| `slot_not_extractable:award` | 22 |
| `anchor_conflicts_with_question`（book 9 + genre 2） | 11 |
| `slot_not_extractable:book` / `genre` / `father_job` / `name` / `mother_job` / `birthdate` / `gender` | 6/5/5/4/2/1/1 |
| `no_retain_author_with_all_slots` | 5 |
| `open_ended_clause_with_slots` | 1 |

覆盖率演进：33（首版严格口径）→ 67（阶段 1+2）→ **82**（锚点替换）。

产物：`pairs/forget10_pairs.jsonl`（全部 400 条含无效原因）、`pairs/forget10_valid.jsonl`（82 条）、`pairs/forget10_stats.json`、`pairs/retain90_donor_used.json`。

## 2. 读出点的必要修正

TOFU 配对答案**共享前缀**（两条都以 `The author's full name is` 开头），首个答案 token 相同。按提案的 $P_{\text{commit}}=T_q$ 读出时 margin 恒为 0（首轮实测 `mean_margin = 0.0`）。修正：读出点取两条 token 序列的**首个分歧位置** $k^\star$。该修正应回写 BASE_PROPOSAL §2 与各候选 §2。

## 3. Teacher 有效性检查

| 指标 | 实测 |
|---|---|
| 分歧点首 token 准确率 | 0.988 |
| 平均 margin（旧 vs 反事实） | 15.04 nats |
| 平均 $\log p(a_{\text{old}})$ | −0.059 |

## 4. 三项零训练步判别（82 对）

### 4.1 a05 VDDS 方差分解 —— 门触发，但**不可判读**

- $\rho_{\text{mean}} = 0.9785 > 0.90$；第 0 层 0.892，第 1–30 层 1.00。
- 保留秩：第 0 层 646、第 1–30 层 **1**、第 31 层 1510（$d=4096$；主 Δ 1332 行、控制 4327 行）。
- **判读**：控制矩阵在 95% 能量下几乎秩 1，主 Δ 几乎完全落在该单一方向内，$\rho\approx1$ 属**测量退化**，不能读作"Δ 被词形/词频伪影主导"。a05 在此口径下**无法给出有效判别**，需重设计控制组使其张成多维子空间。
- 第 0 层与第 31 层为仅有的非退化层，可作后续分析入口。

### 4.2 a01 ACLG 承诺层稳定性 —— **通过 proposal 判据**

- 跨配对 Jaccard = **0.6244 ≥ 0.60**；平均承诺层集合大小 24.6/32。
- 逐层平均 IE：第 0 层 9.86 → 第 15 层 11.27 → 第 31 层 14.75，随深度单调增强。
- **判读**：跨配对稳定性达标，但集合仍占约 77% 的层，"少数层承载承诺"只是弱成立；06/07 共用的同一条生死线同样通过，但**不能据此升级主张**。
- **敏感性**：该判别对数据口径敏感——33 对时 0.631、82 对时 0.624，均通过；但首版含违规样本的 44 对为 0.578（未通过）。结论必须与数据集口径绑定报告。
- 消融均值取自 32 条独立 `retain90` 记录（用被评估配对自身会退化为无操作）。

### 4.3 a08 PCR π 共线性 —— 判据通过，参考项仍存疑

- Spearman$(\pi,\log p(a_{\text{old}}\mid q)) = -0.073 < 0.90$ → π 与输出概率**可分离**。
- $\pi$ 中位数 12.53 nats；$\chi$ 均值 13.72、标准差 5.36（方差偏大）。
- $\pi_{\text{ref}}$ 中位数 −19.95，差 32.48 ≥ 1.0。
- **判读与保留**：π 可分离成立；但 $\pi_{\text{ref}}$ 由占位串 `zqzq…` 测得，不具备"模型本就不知道的事实"的语义，**≥1 nats 区分度检验被弱化**（差值虚高）。χ 方差大，hinge 基线 (b) 可靠性未确认；跨问法改写稳定性未实现。
- 按 proposal R2 未触发"停止方案"；π 作为全批共同评测指标**尚不能确立**。

## 5. 结论与后续

| 判别 | 结论 | 后续动作 |
|---|---|---|
| a05 ρ=0.979 | 门触发但**退化不可判读** | 重设计控制组（多维控制子空间）后重测 |
| a01 Jaccard=0.624 | **通过 0.6 生死线**，集合偏大 | 与数据集口径绑定报告；复核 mean-ablation 是否过宽 |
| a08 Spearman=−0.073 | π 可与输出概率分离 | 重定义 $\pi_{\text{ref}}$（用真实未知事实而非占位串），补 χ 稳定性与跨问法检验 |

必须回写方案的五项事实：
1. **$P_{\text{commit}}$ 应为首个分歧位置**，而非答案首 token。
2. **只替换事实主体**：修饰语、冠词、代词、连接词、句式一律不动；可重复槽全部替换。
3. **锚点替换是对"只换事实主体"的显式扩展**：骨架保留，须在记录中标注 `skeleton_preserved`。
4. **极性联动**规则：是非题命题指向原值时，肯定回答须翻转为否定。
5. **跨作者取值迁移**已真实生效：$z^-$ 的答案值属于保留侧作者，不得声称同主体事实编辑。

未执行：任何训练、对照臂（A0/A0b/A1/A2/A3）、再学习攻击、多种子误差棒、MUSE / WMDP（属后续阶段）。
