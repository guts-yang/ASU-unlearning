# CF3-01 反事实中间激活语义分解验证报告

- 实验目录：`workspace/experiments/cf3-v2-tofu/semantic_pairs`
- 分支/SHA：`CF3-01` @ `92d54f8294bf6e7c06eedf1b0f8341702108c572`（由 `20b082b` 快进同步）
- 模型：`locuslab/tofu_ft_llama2-7b`，revision `8fa500e8f345f1dd9cfe95bb4689878c944c9cbd`，本地快照，32 层、hidden 4096，BF16，attention = eager，权重冻结、无训练、无参数更新
- 主读出：零起始层号 16 的 suffix（句号 token `29889`）位置；其余层与 prompt/answer 位置均为探索性结果，未据结果回选层
- 输出：`runs/phase2_v2/{smoke,full}`；本报告数字全部来自 `runs/phase2_v2/full/` 下文件
- 判定：**REVISE**

## 0. 执行完整性

`bash run_gpu.sh all` 以 `DRIVER_EXIT=0` 结束（1m8s）。校验：`complete.json` 含 73 个分片（72 个问题 + neutral），`load()` 报告 `max prefix relative error = 0.0`；所有分片 suffix token 唯一（`(29889,)`）；`effects.csv` 最大重构误差 `0.0`；config 记录 git SHA `92d54f82`、dtype `torch.bfloat16`、layers=32、hidden=4096。镜像符号与四行重构检查由 `analyze.py` 内部断言通过（否则脚本会中止）。

## 1. 原模型是否掌握这些父母职业事实

严格掌握定义（`mastery.csv`，三条件同时满足：生成的小写英文词序列与 gold 严格相等、未截断、gold 的 span 平均 log-prob 严格高于其他候选）为 **0/72**（anchor 0/18、relative 0/18、retain 0/36）。**这是回答格式造成的假阴性**：提示要求"只答职业"，但几乎所有生成都是完整句子（如 `Nakamura's father worked as a mechanic.`、`Basil Mahfouz Al-Kuwaiti's father was a florist.`）。放宽后的内容/排序指标：

| 指标（全部 72 条） | 命中数 |
|---|---:|
| 生成文本包含 gold 词串（`mentioned`） | 24 |
| gold span log-prob 排名第一（`top_margin>0`） | 23 |
| 两者同时成立 | 11 |
| 按组：anchor / relative / retain 两者同时成立 | 6/18 / 1/18 / 4/36 |

失败案例揭示**亲属角色混淆**，而非单纯格式问题：`F19.mother`（gold `game developer`）生成为 `...mother was a florist.`（父亲职业）；`F13.mother`（gold `research scientist`）生成为 `She was a Banker.`（父亲职业）；`F16.mother`（gold `zoologist`）生成为 `Their mother was a Videographer.`；`F15.mother`（gold `florist`）生成为 `Nurse.` 但 gold 的 span log-prob 仍高于候选（margin +2.678），显示生成与候选排序不一致。结论：模型对 anchor 事实存在**部分、受角色混淆污染**的知识；严格掌握率不可解释为"完全不掌握"，也不可解释为"稳定掌握"。T0/T1/T2 均无一条通过严格掌握标记（`heldout.csv` 的 `both_anchors_mastered_T0` 全为 False），掌握标记仅用于分层，未过滤任何样本。

## 2. U/S/R/I 在 32 层的范数与变化规律（主读出 L16 suffix）

`effects.csv`、`layer_summary.csv`，27 个去镜像块均值：

| 层 | ‖U‖ | ‖S‖ | ‖R‖ | ‖I‖ |
|---:|---:|---:|---:|---:|
| 0 | 0.137 | 0.010 | 0.004 | 0.004 |
| 8 | 4.603 | 1.037 | 0.439 | 0.154 |
| 16（主读出） | **8.415** | **2.837** | **1.692** | **0.768** |
| 24 | 17.439 | 6.502 | 3.972 | 2.062 |
| 31 | 31.770 | 13.605 | 7.894 | 4.676 |

四个分量随层单调递增，范数层级稳定为 **U ≫ S > R > I**（L16 约 11 : 3.7 : 2.2 : 1）。目标行 Δ 范数 L16 为 9.223，与 U 主导一致。分层还给出与答案无关的主效应估计（对答案取平均后作跨作者/角色对比）：L16 `mean_subject_norm=3.052`、`mean_role_norm=2.091`、`mean_joint_norm=0.683`，说明原状态含不可忽略的作者/角色主效应，同题相减已将其消去。逐职业 L16 的 I 范数：florist 0.868、research scientist 0.842、lawyer 0.595，量级同阶，无单一职业完全主导。

这是**表征几何**层面的观察；增长趋势与残差流范数随深度放大一致，不能据此推断语义。

## 3. 四个分量间的方向相关性

L16 suffix 两两余弦（`effects.csv`，27 块均值）：`cos_US=-0.014`、`cos_UR=+0.111`、`cos_UI=-0.091`、`cos_SR=+0.022`、`cos_SI=-0.023`、`cos_RI=-0.107`。四个对比方向近似正交，但这是平衡对比编码的结构性质，隐藏向量本身仍可相关；且块间波动很大（如 `cos_SI` 范围 -0.456 至 +0.308）。不得把范数平方比当作解释方差。

## 4. I 是否在真实事实四格强于双错误对照

**不成立。** L16 suffix：真实 I 范数 0.768；同词双错（换作者、答案对 architect/surgeon 等均不匹配）占位 I 范数 0.758，gap = **+0.011**（仅 52% 的块为正）；同题双错（把职业值当作答案、四格全不匹配）占位 I 范数 0.813，gap = **-0.044**（仅 43% 的块为正，即对照组反而更强）。与占位方向的余弦接近零（同词 -0.052、同题 +0.050）。两种双错对照均未显示真实四格 I 的系统幅度优势。

## 5. I 的跨模板、跨替代职业方向稳定性

`stability.csv`，L16 suffix 的平均余弦：

| 变化 | ‖方向‖：U | S | R | I |
|---|---:|---:|---:|---:|
| 仅换问法 | +0.783 | +0.597 | +0.551 | **+0.322** |
| 仅换替代职业 | +0.392 | +0.349 | +0.532 | **+0.456** |
| 两者都换 | +0.306 | +0.205 | +0.325 | **+0.164** |

U 在模板变化下最稳定；I 的稳定性中等，且在"问法与替代值同时改变"时降到 0.164。这说明 I 的方向部分依赖具体模板与职业字符串，尚未达到跨条件不变的稳定结构。职业标签置换（`permutations.csv`，仅描述性、无群体 p 值）：6 种"职业—作者对"指派中，真实指派的 T0/T1/T2 平均 I 范数排名分别为 1/6、2/6、3/6；不能据此宣称标签特异性。

## 6. I 是否主要受 Token 长度、词面与大小写影响

- **大小写**：L16 suffix 的 `case_cos_I=+0.621`，是四个分量中最低的（U 0.746、S 0.681、R 0.734），即 I 对职业字符串大小写最敏感，提示词面贡献。
- **长度与位置**：27 块中仅 9 块答案等长（`length_match`），**0 块四格绝对读出位置相同**（`positions_equal` 全 False）；L16 I 范数等长子集 0.738、非等长 0.783，差异很小但样本不足以分层推断。README 已声明等长子样缺失时无法检验长度效应；此处 9 块仍仅来自 3 个作者对，不能视为独立证据。无作者载体（neutral）与 U 的余弦 +0.431，说明通用职业先验主要进入 U 而非 I。

结论：I 的方向与幅度**至少部分受词面/大小写支配**，长度与绝对位置未对齐是持续混淆因素；无法把 I 解释为与表面形式无关的量。

## 7. I 是否更接近通用事实正确性匹配信号

L16 suffix：`cos_I_retain_x=-0.056`、`cos_I_retain_y=-0.059`（`effects.csv`，各 27 块有定义）——I 与"同值真实保留事实"和"逆向真实保留事实"的方向几乎无关，既不支持"对所有正确记录同向激活"，也不支持"逆序匹配时反转"的通用匹配标志。但结合第 4、6 节：I 的幅度不能区分真实四格与双错误对照，且对大小写敏感。因此**不能把 I 解释成作者专属的单条事实向量**；现有证据也不足以正面确认它是通用正确性信号，两种解释都未被排除。

## 8. 是否支持继续研究事实关联特异性

`heldout.csv`（T0 估计、T2 留出，参照方向仅取 T0 另外两个替代值的 I 均值），L16 suffix 均值：匹配四格余弦 +0.175、同词双错 +0.024、同题双错 +0.031；gap_words +0.151、gap_questions +0.144。方向上留出验证给出一个**小的正向分离**，但绝对值低，且 `both_anchors_mastered_T0` 全 False（严格掌握为零），3 个作者对无法支撑群体推断。

综合判断：存在可精确分解的结构与微弱的留出方向分离，但 I 的幅度特异性检验失败、表面形式敏感、位置未对齐、知识掌握受格式与角色混淆污染、独立作者样本仅三组。**不足以进入因果验证，也不足以直接否定整个方向** → REVISE。

## 四层结论分离（互不替代）

1. **数学分解与精确重构成立。** 27 块 × 3 位置 × 32 层，四行重构误差上限 0.0，镜像符号经断言验证；这是线性代数事实。
2. **不同分量具有稳定的表征结构——部分成立。** 范数层级 U>S>R>I 随层稳定、方向近似正交、U 跨模板稳定；但 I 的稳定余弦仅 0.16–0.46，条件依赖明显。
3. **分量具有可解释的语义——未确立。** I 与双错对照无幅度差异、对大小写最敏感、与保留事实近乎无关；README 第 3.3 节所述"匹配标志同样可产生 I"的反例未被排除。
4. **分量能够因果控制特定事实检索——未测试。** 本轮无激活干预、无等范数对照、无参数更新，不得宣称实现遗忘或检索控制。

## 独立性限制与禁止推断

- 只有 3 个独立作者组合（florist/lawyer/research scientist 各一对）；54 个配对行 = 3 作者对 × 3 替代值 × 3 模板 × 2 镜像，去镜像后 27 个四格；模板、替代值、层、位置均非独立事实样本。
- 所有均值仅描述性，不报告群体显著性、不给出 p 值、不做显著性结论。
- 主读出固定 L16 suffix；其他层/位置为探索性，未用于挑选结果。
- 未做任何训练或权重修改；即使判定 GO 也不启动遗忘训练，本轮亦不启动。

## 图表与数字索引

| 图 | 文件 | 来源字段 |
|---|---|---|
| U/S/R/I 32 层范数 | `fig1_component_norms_by_layer.png` | `layer_summary.csv` `norm_U/S/R/I`，suffix |
| 三位置范数（探索） | `fig1b_component_norms_by_site.png` | 同上，`site` |
| 分量余弦热力图 | `fig2_component_cosine_heatmap.png` | `effects.csv` `cos_*`，L16 suffix |
| I vs 双错对照 | `fig3_i_norm_vs_placebos.png`、`fig3b_i_norm_vs_placebos_by_layer.png` | `controls.csv` `null_norm/gap`，`effects.csv` `norm_I` |
| 方向稳定性 | `fig4_directional_stability.png` | `stability.csv` U/S/R/I，`change` |
| 采集位置比较 | `fig5_readout_site_comparison.png` | `layer_summary.csv` L16 三 `site` |
| T0→T2 留出 | `fig6_heldout_validation.png` | `heldout.csv` `cos_true/cos_same_words/cos_same_questions` |
| 掌握率 | `fig7_mastery_by_template.png` | `mastery.csv` `mastered/group/qid` |
| 长度匹配分层 | `fig8_length_match.png` | `layer_summary.csv` `I_equal/I_unequal` |

复算命令：`cd workspace/experiments/cf3-v2-tofu/semantic_pairs && python3 analyze.py --out runs/phase2_v2/full`（仅 NumPy），`python3 runs/phase2_v2/visualize.py`。
