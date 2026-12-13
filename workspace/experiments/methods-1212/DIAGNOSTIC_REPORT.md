# CF3-01 复现验证与零训练步诊断报告

- 日期：2026-12-13
- 分支：`CF3-01` @ `0ad64ea`（工作树因本报告与 a08 改动为 dirty）
- 解释器：`/usr/local/bin/python3`（torch 2.6.0+cu124，CUDA 可用，GPU = NVIDIA H20）
- 依据：`IDEA_REPORT.md` §6（优先级）、§8（流程状态）；`candidates-1212/CF3-v2-08_*/proposal.md` §8.1、R2
- **证据分级：`evidence_level: mechanism-based`，`claim_level: false`，`validation_status: not-run`。**
  本目录是字符级 TinyTransformer + 合成事实库的可执行规格说明，**不是真实 LLM 遗忘的证据**；下列数值一律不得作为遗忘结论引用。

## 1. 阶段一：Top5 proxy 冒烟验证

命令（tiny profile, seed 0, device=cuda；解释器由 README 原 `/usr/bin/python3` 修正为 `/usr/local/bin/python3`，因本机只有后者装了 torch）：

```bash
/usr/local/bin/python3 run.py --method all --device cuda --keep-going
/usr/local/bin/python3 report.py
```

产物：`runs/aXX-*-tiny-*/{resolved_config.json,provenance.json,result.json,SUMMARY.md}` 各 4 文件，a01–a05 齐全。

| id | status | steps | margin | teacher | retain_kl | 与 README 预期（L85-91）对照 |
|----|--------|-------|--------|---------|-----------|------------------------------|
| a01 | RAN | 40 | 4.433 | 4.433 | 0.0000 | 一致（RAN 但 no-op） |
| a02 | DIAGNOSTIC_KILL | 0 | – | 4.078 | – | 一致（Δ-energy 与因果 IE 反相关） |
| a03 | DIAGNOSTIC_KILL | 0 | – | 4.078 | – | 一致（反转段不稳定） |
| a04 | RAN | 40 | −0.952 | 4.433 | 1.2482 | 一致（抑制但 collateral；数值较 README 的 −0.53/1.13 更极端） |
| a08 | RAN | 0 | – | 4.078 | – | 本轮新增，见 §2 |

`report.py` 自动警告按预期触发：a01 NO-OP + F-B RISK，a04 COLLATERAL + F-B RISK。差异仅在 a04 的数值幅度；状态与结论方向全部复现。

## 2. 阶段二：三个零训练步判别（IDEA_REPORT §6）

### 2.1 a05 VDDS 方差分解判别 —— 第一优先

- 实测 `ρ_mean = 0.9712`（逐层 0.963 / 0.972 / 0.977 / 0.973），`rho_max = 0.90`，门控 **DIAGNOSTIC_KILL**（零训练步）。
- 对照解释比例：lex 0.936–0.965、freq 0.958–0.965、null 0.876–0.954；保留秩 [2,3,3,4] / 64。
- **判读**：ρ > 0.9 ⇒ 证实"对比轴噪声/词形词频伪影主导 Δ"假说，Δ 中约 97% 能量可被控制配对解释。这是**旧版 v1 DIAGNOSTIC_KILL 的定量复现，是发现而非失败**。
- **对后续的影响**：依赖 Δ 作选层/标度的候选（02/04/07/08/09/10）须重估其 Δ 用法。保留秩远小于 d_model=64，故 ρ 非近退化伪影，结论可用（proxy 口径内）。

### 2.2 a01 ACLG 承诺层稳定性判别 —— 第二优先

- 实测 `mean_jaccard = 0.575`，`jaccard_min = 0.30`，`commitment_layers = [0,1,2,3]`（全部 4 层），`delta_overlaps_commitment = 4`；门控 **通过**（零训练步 jaccard 判别）。
- **判读（proxy 口径）**：Jaccard 0.575 ≥ 0.30，跨配对承诺层稳定 → ACLG 的"少数层承诺"前提在此 proxy 上成立。
- **重要偏离**：proposal §7.1 的判据是 Jaccard ≥ **0.6**，proxy 因 4 层量化过粗放宽为 **0.30**（README L156-159 已声明）。实测 0.575 **未达到 proposal 的 0.6 门槛**。因此本结果**不能**记为 proposal 判据已通过，只能记为 proxy 口径通过。若要主张 01/06/07 的共同生死线成立，须在 7B 真实模型上按 0.6 重测。
- 另注：a01 训练臂为 NO-OP（margin 与 Teacher 完全相同，s_old==s_new==5），是 40 步预算/参数化产物，不是机制结论。

### 2.3 a08 PCR π 共线性检验 —— 第三优先（本轮补代码）

代码缺口已补：`methods/a08_pcr.py`（零训练步纯前向，走 `RunRecorder` 门控），并注册到 `run.py` 的 `METHODS/ORDER/EXTRA/WEIGHTS` 与 `report.py` 的 `ORDER`。运行 `/usr/local/bin/python3 run.py --method a08 --device cuda` → status **RAN**，steps=0。

- 实测 `Spearman(π, log p(a_old|q)) = 0.601 < 0.9`（门限 0.90，通过）。
- `π_median = 3.093` nats，`π_ref_median = 1.835` nats，`π_gap = 1.258 ≥ 1.0`（门限 1.0，通过）。
- `χ_mean = −0.761`，`χ_std = 2.692`（偏大，见下）。

**判读**：在此 proxy 构造上，π 与旧答案输出概率仅中等相关（0.60），且能把已知事实与占位事实拉开 ≥1 nat ⇒ π 作为**可分离评测刻度**的假设未被否证；按 proposal R2，不触发"停止方案"。对全批的潜在价值：π 可考虑作为十个候选的共同评测指标，用于区分复述抑制与事实更新。

**诚实边界（必须随结论一起报告）**：
- χ 方差大（std 2.69）、且均值为负，说明该小模型对证据前缀的采纳不稳定；proposal §8.1 第三行"χ 分布稳定、方差小"**未满足**，hinge 基线 (b) 的可靠性在此 proxy 上无法确认。
- 跨问法改写稳定性（Spearman ≥ 0.6）**未实现**：字符级合成库每个关系只有一个固定模板，无自然语言改写；`result.json` 中显式记为 not-implemented，未伪造数值。
- 证据句 `e` 由固定模板 `"the answer is {a}. "` 生成，短小且单一，与真实证据句分布差异大；π 的绝对值不可外推。

## 3. 三项判别的综合结论与后续取舍

| 判别 | 结论 | 后续动作 |
|------|------|----------|
| a05 ρ=0.971 > 0.9 | Δ 被控制伪影主导（定量复现 v1 kill） | 依赖 Δ 的 02/04/07/08/09/10 重估 Δ 用法；a05 本身两个分支都有产出 |
| a01 Jaccard=0.575 | proxy 口径过（0.30），proposal 口径（0.6）未过 | 01/06/07 的生死线需在 7B 真实模型按 0.6 重测；暂不升级主张 |
| a08 Spearman=0.601 < 0.9 | π 与输出概率可分离，未触发 R2 停止 | π 可评估为共同指标；但 χ 不稳定、跨问法未测，须在真实模型补 §8.1 全四项 |

**进入真实 LLM 实验的前置条件（本轮未执行）**：
1. 各 proposal 指定的 7B checkpoint 与具体数据集尚未确定；`IDEA_REPORT.md` §8.1 记录生成阶段 GPU 不可用、外部评审 `REVIEW_UNAVAILABLE`、文献正文 `PENDING`。
2. 实施前须完成各候选的阻断性修订（01 承诺层稳定性 0.6、04 等算力朴素 GA+retain、07 SAE 可用性、08 π 共线性四项、10 A1 数据增强对照等）。
3. 需实现 A0/A0b/A1/A2/A3 对照臂、真实再学习攻击协议与 ≥3 种子误差棒（当前 proxy 均未实现）。
4. 可复用冻结环境 `/jizhicfs/chenyliao/llm-unlearning/envs/open-unlearning`（torch 2.5.1+cu121 / transformers 4.46.3 / peft 0.21.3，历史 CF3-01 round3 所用），注意与选定代码提交配套，避免混跑。

**主张纪律**：以上均为机制层可执行规格与零训练步判别；未运行任何新训练、未修改任何 proposal、`claim_level=false`。在再学习 EI 探测通过前，禁止使用"erasure / 知识删除 / forgotten"措辞。

## 4. 本轮文件改动清单

- `README.md`、`report.py`：解释器路径 `/usr/bin/python3` → `/usr/local/bin/python3`。
- `methods/a08_pcr.py`：新增 a08 π/χ 零训练步判别。
- `run.py`：注册 a08（METHODS/ORDER/EXTRA/WEIGHTS）。
- `report.py`：ORDER 增列 a08。
- `runs/`：新增全部运行产物（a01–a05 + a08，含步骤 0 冒烟目录）。
- 未修改任何候选 proposal、未改任何预注册门控阈值、无 token/密钥写入。
