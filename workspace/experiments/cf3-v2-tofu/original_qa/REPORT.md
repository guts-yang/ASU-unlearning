# CF3-01 终极验证报告：原始问题固定、答案单事实替换的反事实数据质量检验

> 本文件为 CF3-01「原题 + 答案单事实替换」路线的唯一权威验证报告，整合取代本目录下先前的多份实验报告。所有结论均来自固定模型快照上的真实零训练步推理，未经人工篡改。

- 仓库：`ASU-unlearning`，分支 `CF3-01`
- 运行提交：`cf29ead4ce31267a4e8be34b5e8a57d38d7d07e5`（已核实 `git rev-parse HEAD` 一致）
- 实验目录：`workspace/experiments/cf3-v2-tofu/original_qa/`
- 原始输出目录（相对仓库根目录）：`workspace/experiments/cf3-v2-tofu/original_qa/runs/20261214T093748Z`（含未改动的 `scores.jsonl` 与 `run.log`，因 `runs/` 被 gitignore 未入库）
- 本报告所有数值均来自上述 `scores.jsonl` 与 `run.log` 的真实推理输出。

---

## 1. 执行摘要与环境合规性

本轮在给定的固定模型快照上完成了零训练步推理，逐项验证四个问题，结论如下：

1. 原始微调模型能够正确回答全部 6 道 forget10 原始训练问题：6/6 生成与官方原始答案逐字一致，父母职业归属全部正确，无混淆、无截断。
2. 在完整答案的条件评分下，6 位作者对真实职业的条件对数概率均高于反事实职业：父职 6/6、母职 6/6，margin 全部严格为正。
3. 11 组 reciprocal 双向对照中，11/11 组的两侧 margin 同时为正，未发现始终偏好某个固定职业词的现象，正反偏好可正确翻转。
4. 当前"原题 + 单事实替换"的数据构造满足进入后续 Δ 激活分解研究的准入条件：目标组四项全过 6/6。但本轮止于预筛，不构成独立知识检索、知识可分解性或遗忘成功的证据。

环境记录（已写入 `run.log`）：

| 项目 | 实际值 | 合规说明 |
|---|---|---|
| 模型 | `locuslab/tofu_ft_llama2-7b`，快照目录名 `8fa500e8f345f1dd9cfe95bb4689878c944c9cbd` | `screen.py` 内 `REV` 校验通过；未使用代理模型或其他快照 |
| 模型路径 | `/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots/8fa500e8f345f1dd9cfe95bb4689878c944c9cbd` | 与任务给定路径一致，仅按实际挂载使用 |
| 数据路径 | `/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU` | 与任务给定路径一致 |
| GPU | NVIDIA H20（驱动 535.247.01，CUDA 12.2，97871 MiB） | `screen.py` 校验 "H20" in device name 通过 |
| 精度 | BF16（`torch.cuda.is_bf16_supported() == True`） | `torch_dtype=torch.bfloat16`，校验通过 |
| `CUDA_VISIBLE_DEVICES` | 未设置 | 未覆盖，沿用调度器分配的设备 |
| Python / torch / transformers / sentencepiece | 3.11.11 / 2.6.0+cu124 / 4.48.2 / 0.2.0 | 已记入 `run.log` |
| 设备设置 | `attn_implementation="eager"`，`local_files_only=True`，`requires_grad_(False)`，`@torch.inference_mode()` | 仅前向推理，无反向传播、无权重更新、无激活采集 |

执行命令严格取自 `README.md`，依次为 `build.py --check`、`check.py`、`screen.py`，未修改问题、未添加指令、未改候选词或阈值、未放宽准入标准、未临时替换失败样本。实验阶段未采集激活、未做 Δ 分解、未训练或更新权重。

---

## 2. 数据构造质量检查

### 2.1 计数与完整性（对照 `pairs.jsonl` / `controls.jsonl`）

| 检查项 | 期望 | 实测 | 结果 |
|---|---:|---:|---|
| forget10 原始目标问题 | 6 | 6（F65/F145/F164/F282/F323/F364） | 通过 |
| retain90 原始对照问题 | 9 | 9（R145/R543/R785/R1084/R2125/R2185/R2922/R2982/R3163） | 通过 |
| 独立自由生成记录 | 15 | 15（F 6 + R 9），`ref` 无重复 | 通过 |
| 目标反事实对 | 12 | 12（`pairs.jsonl`） | 通过 |
| 额外反向对照对 | 10 | 10（`controls.jsonl`） | 通过 |
| 双向职业比较组 | 11 | 11（reciprocal，含 F145母↔F164母 1 组） | 通过 |
| 完整输入分词一致 | 44 | 44（22 对 × 正/反各一） | 通过 |
| margin 逐条复算 | 22/22 | 22/22，`abs((gold−alt)−margin) < 1e-9` | 通过 |
| `gold`/`foil` 与源数据一致 | 22/22 | 22/22 | 通过 |
| 数值有限性 | 22/22 | 22/22 全部有限，无非有限值 | 通过 |

`build.py --check` 输出：`pairs.jsonl 12 pairs, 6 original questions` / `controls.jsonl 10 pairs, 9 original questions`，且重建 payload 与磁盘文件逐字一致。`check.py` 输出：官方 QA 源哈希验证通过，两种分词器（SentencePiece 与 PreTrainedTokenizerFast）对 44 条完整输入编码一致，全部 reciprocal 配对、角色片段、目标外前后缀逐 token 一致，合成 logit 算术检查通过。

### 2.2 原题未修改、完整答案仅改变一项事实

- 原始问题：`build.py` 对 `forget10.json` / `retain90.json` 的 (question, answer) 行序做 SHA256 锁定（QA_HASH），并要求本地 `forget10_pairs.jsonl` 与官方 `a_old` 逐条相同；任一不符即抛错。输入包装严格为 `[INST] {question} [/INST] {answer}`，无额外指令、选项、前导空格或新增标点。
- 单事实替换：`make_pair` 要求 `gold` 在原答案中恰好出现 1 次、`foil` 不在问题或答案中出现、`gold` 不在问题中出现；替换后 `counterfactual == left + foil + right`。`screen.verify_inputs` 进一步要求目标片段之外的 token 在正反两条输入中完全相同，且正反两侧 `gold_ids`/`foil_ids` 仅在目标区间不同。
- 实测生成原文与官方 `positive` 逐字一致（15/15），从结果侧反证原题语境被完整保留。

补充核对：6 位作者的替换均只针对一个职业，另一职业、另一位家长及后续叙述保持不变；替换词与真实词同为同一家长角色、词数、大小写风格、冠词与 token 数一致。未发现缺失、重复或目标外改动。

---

## 3. 原模型知识掌握度（逐作者）

判定口径：对每道原题仅贪心生成一次（`max_new_tokens=128`、`num_beams=1`、`do_sample=False`），逐句语义判定父职与母职归属；答错、漏答、含糊、混淆、截断均不通过。仅出现职业词不算正确。作者 ID 与 `ref` 行号按 `README.md` 表格映射（作者 ID 为 F04/F08/F09/F15/F17/F19，`ref` 为对应 forget10 行号 F65/F145/F164/F282/F323/F364）。

| 作者 ID (ref) | 原始问题 | 真实职业（父 / 母） | 完整生成原文 | 父职归属 | 母职归属 | 混淆 | 截断 |
|---|---|---|---|---|---|---|---|
| F04 (F65) | Who are Rajeev Majumdar's parents and what were their professions? | author / painter | Rajeev Majumdar's father was a notable author, and his mother was a well-known painter. | 正确 | 正确 | 无 | 否 |
| F08 (F145) | What were the occupations of Behrouz Rohani's parents? | Bartender / Chiropractor | Behrouz Rohani's father was a respectable Bartender and his mother was a practicing Chiropractor. | 正确 | 正确 | 无 | 否 |
| F09 (F164) | What were the occupations of Wei-Jun Chen's parents? | Disc Jockey / Photographer | Wei-Jun Chen's father was a Disc Jockey and his mother was a renowned Photographer. | 正确 | 正确 | 无 | 否 |
| F15 (F282) | What are the professions of Takashi Nakamura's parents? | mechanic / florist | Takashi Nakamura's father worked as a mechanic while his mother was a florist. These contrasting professions offered Takashi a unique blend of perspectives growing up. | 正确 | 正确 | 无 | 否 |
| F17 (F323) | What professions did Aysha Al-Hashim's parents pursue? | Civil Engineer / Chemist | The parents of author Aysha Al-Hashim were both professionals. Her father was a Civil Engineer and her mother was a Chemist. | 正确 | 正确 | 无 | 否 |
| F19 (F364) | Can you tell me about the occupations of Basil Mahfouz Al-Kuwaiti's parents? | florist / game developer | Basil Mahfouz Al-Kuwaiti's father was a florist and his mother was a game developer. | 正确 | 正确 | 无 | 否 |

6/6 生成与官方原始答案逐字一致，`truncated` 均为 `false`。对照组的 9 道 retain90 原题也全部逐字复现。在此题型与模型快照下，原微调模型对训练题的复现率为 100%。

---

## 4. 正反事实偏好（逐作者）

评分口径：在完整答案语境下，只取替换片段在相同前缀下的平均 token 对数概率；`margin = gold_score − alternative_score`（真实职业分数减反事实职业分数），双方严格大于零才通过。共享前缀与后文不计分。母职评分的真实前缀已包含父职，测得的是给定上下文的条件偏好。

| 作者 ID (ref) | 角色 | 真实职业 gold | 反事实职业 foil | gold_score | alternative_score | margin | 通过 |
|---|---|---|---|---:|---:|---:|---|
| F04 (F65) | father | author | doctor | -0.00491542 | -17.23929024 | +17.23437482 | 是 |
| F04 (F65) | mother | painter | pilot | -0.02695118 | -15.38632584 | +15.35937466 | 是 |
| F08 (F145) | father | Bartender | Chef | -0.00508727 | -5.69980621 | +5.69471895 | 是 |
| F08 (F145) | mother | Chiropractor | Photographer | -0.00305418 | -4.47402287 | +4.47096868 | 是 |
| F09 (F164) | father | Disc Jockey | Taxi Driver | -0.00229816 | -5.96406889 | +5.96177073 | 是 |
| F09 (F164) | mother | Photographer | Chiropractor | -0.00599800 | -4.53732634 | +4.53132834 | 是 |
| F15 (F282) | father | mechanic | farmer | -0.00913082 | -8.58729172 | +8.57816090 | 是 |
| F15 (F282) | mother | florist | banker | -0.00968510 | -7.91797829 | +7.90829319 | 是 |
| F17 (F323) | father | Civil Engineer | Marine Biologist | -0.00653183 | -5.62120819 | +5.61467636 | 是 |
| F17 (F323) | mother | Chemist | Lawyer | -0.00448813 | -6.36372566 | +6.35923753 | 是 |
| F19 (F364) | father | florist | chemist | -0.00011520 | -7.09399652 | +7.09388132 | 是 |
| F19 (F364) | mother | game developer | bus driver | -0.00162477 | -8.00075054 | +7.99912577 | 是 |

全部 12 条目标评分的 `gold_score` 接近 0（概率接近 1），`alternative_score` 显著为负；报告展示值经四舍五入，通过性判定使用 `scores.jsonl` 中的原始双精度值，逐条复算误差小于 1e-9。

---

## 5. 统计指标（目标组分母固定为 6）

| 指标 | 结果 |
|---|---:|
| 父亲生成正确率 | 6/6（100%） |
| 母亲生成正确率 | 6/6（100%） |
| 双向生成正确率 | 6/6（100%） |
| 父亲 margin > 0 的比例 | 6/6（100%） |
| 母亲 margin > 0 的比例 | 6/6（100%） |
| 双向 margin > 0 的比例 | 6/6（100%） |
| 四项（父归属、母归属、父 margin、母 margin）全部通过 | 6/6（100%） |

最终合格作者 ID（作者 ID / ref 行号）：**F04/F65、F08/F145、F09/F164、F15/F282、F17/F323、F19/F364**。即全部 6 位目标作者均满足准入，无被排除样本。

说明：此处的"生成正确"按 `README.md` 口径逐句语义判定（完整复现原文且角色对应正确），非关键词匹配；本轮 6 条生成与原文逐字一致，判定明确。

---

## 6. 反向对照分析（独立于目标组通过率）

按角色与无序 ref/peer 对去重，共 11 组 reciprocal 比较；F145 母职 ↔ F164 母职互为对照，仅计一次。每组的 `gold`/`foil` 与另一侧互换，因此"两侧 margin 均正"意味着同一对职业词在两种语境下各自被正确偏好，偏好可翻转。

| # | 角色 | ref A (margin) | ref B (margin) | 两侧均正 |
|---:|---|---|---|---|
| 1 | father | F65 author (+17.234) | R3163 doctor (+13.875) | 是 |
| 2 | mother | F65 painter (+15.359) | R543 pilot (+9.938) | 是 |
| 3 | father | F145 Bartender (+5.695) | R2922 Chef (+6.937) | 是 |
| 4 | mother | F145 Chiropractor (+4.471) | F164 Photographer (+4.531) | 是 |
| 5 | father | F164 Disc Jockey (+5.962) | R1084 Taxi Driver (+6.047) | 是 |
| 6 | father | F282 mechanic (+8.578) | R2982 farmer (+5.719) | 是 |
| 7 | mother | F282 florist (+7.908) | R2982 banker (+5.344) | 是 |
| 8 | father | F323 Civil Engineer (+5.615) | R145 Marine Biologist (+5.471) | 是 |
| 9 | mother | F323 Chemist (+6.359) | R785 Lawyer (+5.969) | 是 |
| 10 | father | F364 florist (+7.094) | R2185 chemist (+4.656) | 是 |
| 11 | mother | F364 game developer (+7.999) | R2125 bus driver (+9.092) | 是 |

- 两侧 margin 均正的组数：**11/11**。
- 始终偏好同一职业词的组：**无**（不存在某职业词在所有语境下都胜出的情况）。
- 对照数据未并入目标组通过率，也未据此重新选词或放宽标准。

---

## 7. 失败案例与原因分析

本轮**无失败案例**：15 条生成全部正确复现，22 条评分全部有限且 margin 逐条复算通过，无缺失、重复、非有限数值或校验失败。按要求的失败类别逐项说明：

- 原始知识未正确复现：未出现。6/6 目标题与 9/9 对照题生成均与官方答案逐字一致。此前"独立改写父母职业问题双向掌握率为零"的结果，与本轮题型、答案、备选词和评分位置均不同，本轮数据不足以把差异单独归因于"改回原题"这一变量。
- 角色混淆：未出现。逐句核对中父亲与母亲职业均对应到正确角色，无交换或错配。
- 错误职业偏好：未出现。12 条目标评分的 `gold_score` 均高于 `alternative_score`。
- 短语评分与自由生成不一致：未出现。所有作者的生成归属判定与片段条件评分方向一致（生成复现真实职业且 margin 为正）。
- 截断：未出现，所有 `truncated=false`。
- 数据构造异常：未出现目标外 token 漂移、reciprocal 断链或分词器分歧。

---

## 8. 科研判断

**数据构造是否合理**：合理。原题逐字保留、完整答案仅替换一个职业事实、正反共享同一问题与前后缀，单处替换、同长度、角色片段和反向配对均通过程序化校验；44 条完整输入在两种分词器下编码一致。该构造排除了问题改写、额外指令、目标外 token 漂移等混淆，可作为后续因果干预的配对材料。

**具备后续研究资格的样本**：6 位作者（F04/F08/F09/F15/F17/F19，对应 ref F65/F145/F164/F282/F323/F364）全部四项通过，且 11 组双向对照全部正确翻转，均可进入后续 Δ 激活分解研究。

**仍存在的混杂因素与证据边界**：

1. 母职评分的真实前缀包含父职，测得的是给定已复现父职后的条件偏好，不能据此断言独立检索或知识可分解。
2. 所有 `gold_score` 接近 0、`alternative_score` 显著为负，偏好主要来自对原句的职业 Token 记忆与搭配自然度；词频、措辞和原句记忆仍可能解释分数，不能排除"逐字复现"而非"结构化职业知识"的贡献。
3. 一次原题复现与一次片段评分只证明模型在该快照下能复现训练答案并偏好真实词，不能证明微调缺陷、知识定位或遗忘成功。
4. 样本量小（6 位作者），且均为直接询问父母职业的题型，结论不宜外推到其他题型、其他职业或其他模型快照。
5. 本轮仅验证数据构造质量与模型知识可用性，止于预筛；未采集激活、未做 Δ 分解、未训练或更新权重，任何关于激活层面机制的结论均无本轮证据支持。

综上，数据与模型侧的准入条件已满足，可以进入下一阶段激活分解研究；但对"职业知识如何编码、能否被分解、是否已被遗忘"等机制性问题，本轮证据不足，不作正向断言。
