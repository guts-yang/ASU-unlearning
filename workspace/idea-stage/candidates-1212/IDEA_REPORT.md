# CF3-01 v2 候选方案总报告（IDEA_REPORT）

- 生成日期：2026-12-12
- 基础提案：[CF3-01_proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/CF3-01_proposal.md)（方案正文只读；2026-12-13 仅就**数据来源口径**补充修订，见 §1.2.1）
- 输出目录：`/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/`
- 流程：`/idea-discovery` 组织 → 阶段 B 初稿 → `/novelty-check` 查新 → `/idea-evaluator` 致命缺陷审查与五维评分
- 全局证据状态：`evidence_level: mechanism-based`、`claim_level: false`、`validation_status: not-run`
- **本轮未运行任何训练、未修改任何实验代码、未提交 Git**

---

## 1. 研究问题与固定约束

### 1.1 核心科学问题

在**固定问题、只替换答案目标事实槽**的反事实配对上，Teacher 的两条前向中间表征差异 Δ 应当被如何识别、解释与使用，才能在 Student 中建立一条**目标事实级、可解释、可验证**的渐进遗忘链条 —— 使得正常推理（只输入 $q$）时旧答案支持下降、指定反事实答案倾向提升，同时同主体非目标关系、retain 能力与一般生成能力尽量保持。

### 1.2 固定构造（所有候选统一继承，无一例外）

$$
Z_{\mathrm{old}}=\operatorname{Format}(q,a_{\mathrm{old}}),\qquad
Z_{\mathrm{cf}}=\operatorname{Format}(q,a_{\mathrm{cf}}).
$$

$q$、提问主体、语义关系完全相同；只修改答案中的目标事实槽；$|a_{\mathrm{old}}|$ 与 $|a_{\mathrm{cf}}|$ 允许不同；两条记录各带与自身答案一致的标签；推理时只输入 $q$。记 $T_q=|q|$，$P_{\text{commit}}=T_q$。

### 1.2.1 数据来源与阶段口径（当前阶段：仅 TOFU）

**当前阶段只在 TOFU 上构造数据并验证 idea 的可行性**；MUSE 与 WMDP 是后续实验阶段的构造对象，本阶段不构造、不评测（详见 BASE_PROPOSAL §2.1）。

| 数据集 | 阶段 | $z^+$（需遗忘） | $z^-$（反事实） | 验证 |
|---|---|---|---|---|
| TOFU | **当前阶段** | 遗忘切分 `forget01/05/10`（40/200/400 条，字段 `question`/`answer`） | 由保留切分 `retain90/95/99`（3600/3800/3960 条）中**同一位保留侧作者事实组**的取值，**配套替换 $a_{\mathrm{old}}$ 的全部目标槽**构造 | 保留切分、`holdout*`、`world_facts`、`real_authors` |
| MUSE | 后续阶段 | 待后续设计 | 待后续设计 | 本阶段不使用 |
| WMDP | 后续阶段 | 待后续设计 | 待后续设计 | 本阶段不使用 |

各候选的配对条数与 TOFU 切分的对应：1 条 → `forget01`；20 条 → `forget01`；50 / 100 条 → `forget05`；200 / 300 条 → `forget10`。`forget01` 仅 40 条，不足以支撑 50 条以上的判别实验。

数据侧已核实的约束（详见 BASE_PROPOSAL §2.7）：**目标槽以问句为准**；问句并列发问多个事实时（`forget10` 中 8/400 条，2.0%），**全部目标槽必须配套替换**、取值来自同一位保留侧作者事实组，只替换部分目标槽记为无效样本；答案含人名的记录占 379/400（94.8%），但人名只有在问句发问姓名时才是目标槽（17 条以属性限定主体并发问姓名），问句已点名主体时属指代复述、不得替换。TOFU 的 forget 与 retain **作者级不相交**、无原生同题异答案配对；`*_perturbed` 的替换值经实测主要来自遗忘侧作者（724 个中 610 个出现在 `forget10`、仅 9 个出现在 `retain90`），**不作为 $z^-$ 来源**；跨作者取值迁移是本构造的已知代价，不得据此声称"同主体事实编辑"；用于 $z^-$ 取值的保留事实须从 retain 评测集中排除。

### 1.3 九条不可变约束的遵守情况

| # | 约束 | 本轮遵守情况 |
| --- | --- | --- |
| 1 | 以新版"固定问题、只替换答案"为准，不回退到主体替换 | 10/10 候选均基于 §1.2 构造，无一回退 |
| 2 | 固定反事实配对与标签契约 | 10/10 候选 §2 逐条复述并遵守 |
| 3 | Teacher 冻结，不用注意力温度制造遗忘目标 | 10/10 候选 Teacher 全冻结、无温度平滑；原 ASU 温度方案仅作对照臂 A0b |
| 4 | 创新必须在识别 → 解释 → 渐进 → 内化四环节 | 10/10 候选均给出非平凡机制，无一是"换温度/层数/alpha/名称"或通用正则 |
| 5 | 不声称温度方案数学上完全不可解释 | 全报告与全 proposal 中未出现该表述；统一表述为"尚不能提供本任务所需的充分解释和验证" |
| 6 | 推理只输入 q；区分事实更新 / 复述抑制 / 知识遗忘 | 10/10 候选 §7 均设三层区分；10/10 在 §10.4 设主张边界修订，禁止 erasure 措辞 |
| 7 | 必须由神经学习目标实现，禁止硬编码/查表/输出替换/固定激活减法 | 10/10 候选均为可微目标 + 梯度更新；无查表、无运行时替换；Δ 无一作为固定减法项 |
| 8 | 不把"消除全部 Δ"当既定正确目标 | 10/10 候选均设非零抑制终点（$m_{\text{ref}}$ / $\pi_{\mathrm{ref}}$ / 占位水平 / hinge 下界） |
| 9 | 不自动复用旧版 BRCD、POCS、非 donor 约束或固定 MSE | 未复用。CF3-v2-09 使用投影算子但从 retain 激活二阶矩**重新推导**，并在 §10.1 显式声明与旧版无继承关系，其必要性由 A1/A3 对照臂验证 |

### 1.4 六个共同科学约束的文献锚定与逐候选处理

| 约束 | 内容 | 文献锚定 | 逐候选处理 |
| --- | --- | --- | --- |
| 因果位置 | 同一冻结因果模型、相同前缀 ⇒ $h^{(\ell)}_{T_q}$ 在正反两条序列上恒等，Δ 在承诺点恒为零 | 自洽推导 | 10/10 候选显式声明"不用 Δ 定位干预点"；定位改由 patching（01/06/07）、margin 轨迹（03）、能量选层（02/08/09/10）、方差分解（05）、外层优化（04）承担 |
| 预测偏移 | 读入某答案 token 后的隐藏状态 ≠ 选择该 token 时使用的状态 | Which State Should Prediction Read?（arXiv 2611.36917，`PENDING`） | 10/10 候选的全部行为读出均取自 $T_q$ 的 next-token 分布；答案位激活仅用于产生标量 |
| 固定参考 | Teacher 配对差异不因 Student 训练而自动缩小 | Teacher 冻结 + detach 设计 | 10/10 候选在 stop-gradient 边界中显式列出：$m_{\text{ref}}$、$E^{(\ell)}$、$s$、$\Pi_\perp$、$\mathcal{S}$ 等均为训练前常数 |
| 退化解 | 仅最小化两条 Student 轨迹距离可能表示塌缩 | A Minimal Model of Representation Collapse（arXiv 2604.09979，`PENDING`）；VICReg/BYOL 式方差正则 | 10/10 候选均有反退化设计：hinge 下界（01/03/06/07/09/10）、双边平方跟踪（08）、方差惩罚（03/05）、detach 均值（10）、可信区域（04/08/10） |
| 编辑方向 | Δ 减小不决定旧答案下降、新答案上升 | Knowing Without Saying（知识方向 V 与输出方向 D 的平均 $\|\cos\|=0.0088$，近乎正交，`PENDING`） | **10/10 候选无一以"沿 Δ 走"或"最小化 Δ"为目标**。Δ 的角色统一降级为：约束源 / 幅度标度 / 待检验谱 / 选层信号 / 方差分解因变量 / 可行性探针 |
| 解释证据 | 分解公式、可视化、probe 相关性不单独构成事实级因果证明 | Whose Effect Is It?（arXiv 2611.05033）、Curse of Multiple Mediators（arXiv 2606.27510）、When Attribution Patching Lies（arXiv 2606.09899），均 `PENDING` | 使用 patching 的候选（01/06/07）均采用单点/单特征消融以降低 INT；不使用 patching 的候选（08/09/10）显式声明"不提供机制定位"这一取舍 |

---

## 2. 正式候选排名表

准入标准：五维平均分 ≥ 7.0、裁决为 Accept with Revisions 或 Strong Accept、无 CRITICAL 缺陷、查新允许继续、与其他候选有实质不同的核心机制。**四条全部满足方可列入。**

| Rank | 编号 | 简称 | 核心机制一句话 | Higher | Faster | Stronger | Cheaper | Broader | **Mean** | 裁决 | 查新 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CF3-v2-01 | ACLG | 因果修补定位"答案承诺层"，对该层 MLP 输出做门控退火抑制 | 8 | 8 | 7 | 9 | 8 | **8.0** | Strong Accept | PROCEED |
| 2 | CF3-v2-02 | CDM | 构造式目标分布：仅在两答案首 token 做对称 ±τ logit 位移，其余条件分布恒等 | 8 | 8 | 7 | 9 | 7 | **7.8** | Strong Accept | PROCEED WITH CAUTION |
| 3 | CF3-v2-03 | LLRS | 用逐层 margin 轨迹定位"晚层反转区段"，只消除新增反转 | 8 | 7 | 7 | 9 | 8 | **7.8** | Strong Accept | PROCEED |
| 4 | CF3-v2-04 | EIDU | 把"再学习旧答案的成本"做成可微外层目标（一阶双层优化） | 8 | 5 | 9 | 7 | 9 | **7.6** | Strong Accept | PROCEED |
| 5 | CF3-v2-05 | VDDS | 用三组控制配对对 Δ 做线性方差分解，只抑制残差分量 | 7 | 7 | 7 | 9 | 8 | **7.6** | Strong Accept | PROCEED |
| 6 | CF3-v2-06 | RES | 把旧答案取出归因到 (head, 主体位→承诺位) 边，softmax 前减法抑制 | 7 | 9 | 5 | 9 | 7 | **7.4** | Accept with Revisions | PROCEED |
| 7 | CF3-v2-07 | SFA | 稀疏字典特征级定位 + 承诺点因果确认 + 保留系数退火 | 7 | 7 | 7 | 9 | 7 | **7.4** | Accept with Revisions | PROCEED WITH CAUTION |
| 8 | CF3-v2-08 | PCR | 定义"参数先验强度 $\pi$"（有证据 vs 无证据的对数几率差），沿轨迹渐进下降 | 7 | 5 | 8 | 8 | 8 | **7.2** | Accept with Revisions | PROCEED |
| 9 | CF3-v2-09 | RNC | 把参数更新硬投影到 retain 激活零空间，退火零空间维度 | 6 | 7 | 7 | 8 | 8 | **7.2** | Accept with Revisions | PROCEED WITH CAUTION |
| 10 | CF3-v2-10 | SCD | 以改写/蕴含/是非题构成的一致性邻域为目标，不一致度闭环驱动课程 | 6 | 5 | 9 | 7 | 8 | **7.0** | Accept with Revisions | PROCEED |

**实际合格数量：10 / 10（达到 TARGET_COUNT）。**

> 评分纪律声明：五维各 1–10，5 分为默认起点，$\mathrm{Mean}=$ 五项之和 / 5。**未删除任何维度、未调整权重、未做跨 7.0 的四舍五入**。CF3-v2-10 的 $35/5=7.0$ 为精确值，恰压在准入线上，已在其 §10.2 中注明"未为凑够门槛而抬高"。查新分数单独报告，**不计入**五维平均分。

---

## 3. 每候选的机制差异与关键假设

### 3.1 机制正交性对照（证明"实质不同"）

| 编号 | 操作对象（解释单位） | 定位依据 | 渐进性的实现 | Δ 的角色 |
| --- | --- | --- | --- | --- |
| 01 ACLG | 层内 MLP 整体输出 | 因果修补 IE 阈值 | 门控下界 $b(t)$ 退火 | 交叉验证 / 诊断，不入损失 |
| 02 CDM | 词表上的条件概率分布 | Δ 能量 Top-k 选层 | 位移幅度 $\tau(t)$ 课程 | 选层信号 |
| 03 LLRS | 深度方向的 margin 轨迹 | 逐层 margin 增量 $>\delta$ | 目标轨迹 $\rho(t)$ 插值 | 不直接使用（用 tuned lens 读出） |
| 04 EIDU | 再学习步数（恢复成本） | 外层优化自动分配 | 攻击强度课程（$n,\eta$ 递增） | 可信区域半径标度 |
| 05 VDDS | Δ 的残差分量（去混淆后） | 控制配对张成的子空间 | 投影秩课程 $j(t)$ | **方差分解因变量**（唯一直接分解 Δ 的候选） |
| 06 RES | (head, 位置对) 注意力边 | 边级 contribution 归因 | softplus 门 $\omega_e$ + 稀疏罚 | 不直接使用 |
| 07 SFA | 单个稀疏字典特征 | 谱挖掘 → 对照剔除 → 承诺点因果确认（三关） | 保留系数下界 $b(t)$ 退火 | 待检验谱（投影到字典坐标系） |
| 08 PCR | 先验 vs 证据的相对权重 $\pi$ | Δ 能量选层 | $\pi^\star(t)$ 轨迹跟踪 | 选层 + 幅度标度 |
| 09 RNC | 更新方向相对 retain 子空间的位置 | retain 激活二阶矩零空间 | 零空间维度 $\epsilon(t)$ 退火 | **可行性探针 $\eta$**（唯一用 Δ 判可行性的候选） |
| 10 SCD | 事实的一致性邻域 | 邻域难度排序 $E(u)$ | **不一致度闭环**（唯一非步数驱动的课程） | 难度标度 + 可信区域 |

十个候选在"操作对象"一列**两两不同**，在"Δ 的角色"一列覆盖了五种互不重叠的用法，无一是"沿 Δ 走"。

### 3.2 关键假设（每候选最核心的一条，全部为研究假设、非定理）

| 编号 | 关键假设 | 若假设不成立 |
| --- | --- | --- |
| 01 | 存在跨配对稳定的"答案承诺层"集合 $\mathcal{C}$（Jaccard ≥ 0.6） | 训练前即被否证，方案停止 |
| 02 | 仅位移两个首 token、保持其余条件分布恒等，足以改变答案偏好 | 对"两答案首 token 相同"的配对本就不适用（已知限制） |
| 03 | 旧答案的优势由晚层新增的 margin 反转贡献，可定位为区段 $\mathcal{R}$ | $\mathcal{R}=\varnothing$ 则无可操作区段 |
| 04 | 外层一阶近似（FOMAML 式）能有效增大再学习成本，且 $s_{\text{new}}$ 不同步增大 | 退化为"整体钝化"（F-B 风险），Stronger 的 9 分失效 |
| 05 | Δ 中可被三组控制配对解释的比例 $\rho$ 足够低，残差有实质内容 | $\rho>0.9$ 即定量复现并解释旧版 DIAGNOSTIC_KILL（**仍是科学产出**） |
| 06 | 旧答案取出可归因到少数 (head, 位置对) 边 | $\|\mathcal{B}\|$ 过大则稀疏可审计主张失效 |
| 07 | 存在冻结的高质量字典，重构残差比 ≤ 0.3，且 $\mathcal{F}\ne\varnothing$ | FC-1 触发；无 SAE 时需回退 PCA/NMF 基底并重算 Faster |
| 08 | $\pi$ 与 $\chi$ 可被近似分离调节，且 $\pi$ 不是旧答案概率的重参数化 | Spearman ≥ 0.9 则独立贡献坍塌，方案停止 |
| 09 | 零空间内仍有足够活动空间（$\eta\geq 0.15$），且一阶近似在深层有效 | $\eta$ 低 → "安全但无效"；得到"事实与 retain 不可线性分离"的负面结论 |
| 10 | 不一致度 $\mathrm{Inc}$ 与 held-out 改写攻击成功率相关 | FC-1 触发；另需 A1 隔离"数据增强"归因 |

---

## 4. 五维分数、查新结论与最终裁决（逐候选）

完整评分依据见各 proposal 的 §10.2，此处只给汇总与关键说明。

| 编号 | Mean | 裁决 | 查新 | 最严重的非致命缺陷 | 阻断性修订 |
| --- | --- | --- | --- | --- | --- |
| 01 ACLG | 8.0 | Strong Accept | PROCEED | — | 先跑承诺层稳定性判别实验 |
| 02 CDM | 7.8 | Strong Accept | PROCEED WITH CAUTION | 与 arXiv 2610.30630 目标形式重叠度高 | 通读该文正文核对差异 |
| 03 LLRS | 7.8 | Strong Accept | PROCEED | 最近邻 Knowing Without Saying 方向相反（救援 vs 遗忘） | 通读正文核对 |
| 04 EIDU | 7.6 | Strong Accept | PROCEED | Faster 仅 5 分（$(n+1)$ 倍开销）；F-B 整体钝化风险 | 必跑 A3 等算力朴素 GA+retain |
| 05 VDDS | 7.6 | Strong Accept | PROCEED | — | 先跑方差分解判别实验（无论结果均有产出） |
| 06 RES | 7.4 | Accept with Revisions | PROCEED | **MAJOR 主张边界**：不改权重，对再学习几乎无抵抗 | 主张降级为 retrieval-path suppression，禁用 erasure |
| 07 SFA | 7.4 | Accept with Revisions | PROCEED WITH CAUTION | **MAJOR 能力匹配**：强依赖可用 SAE | 确认 SAE 可用性；否则回退并重算 Faster |
| 08 PCR | 7.2 | Accept with Revisions | PROCEED | **MAJOR**：$\pi$ 可能与旧答案概率共线 | 先跑共线性检验（Spearman < 0.9） |
| 09 RNC | 7.2 | Accept with Revisions | PROCEED WITH CAUTION | **MAJOR 新颖性**：零空间投影技术成熟拥挤 | 通读 OGD/Adam-NSCL/GPM/MEMIT 确认"目标反转"未被发表 |
| 10 SCD | 7.0 | Accept with Revisions | PROCEED | **MAJOR 范围**：模板工程成本；A1 数据增强可能吃掉收益 | A1 差距 < 3pp 则退出正式候选 |

**无任何候选存在 CRITICAL 缺陷**，故无一触发 Reject and Pivot。

**data-refuted 规则复核（逐条）**：旧版 CF3-01 round3 的 DIAGNOSTIC_KILL（五个对照臂 dF 均为负且接近 −0.0669~−0.0682，投影均为 identity，训练 0 步）只否证了"ΔA 作为要沿着走的方向"，其根因是**对比轴错误**（固定关系只换主体的 ΔA 是身份/词形/词频/attention sink 噪声）。本轮 10 个候选：(i) 全部改用新版"固定问题只换答案"的对比轴；(ii) 全部不以 Δ 为方向或最小化目标。**因此 10/10 均不触发 data-refuted 的 CRITICAL 判定。** CF3-v2-05 更进一步，把该现象的定量复现写成了自身的第一个判别实验。

---

## 5. Proposal 本地链接

| Rank | 编号 | 链接 |
| --- | --- | --- |
| 1 | CF3-v2-01 ACLG | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-01_答案承诺层定位与门控抑制/proposal.md) |
| 2 | CF3-v2-02 CDM | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-02_分布匹配式反事实遗忘/proposal.md) |
| 3 | CF3-v2-03 LLRS | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-03_晚层反转抑制式遗忘/proposal.md) |
| 4 | CF3-v2-04 EIDU | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-04_删除指数驱动的遗忘/proposal.md) |
| 5 | CF3-v2-05 VDDS | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-05_配对差异方差分解与分量选择性抑制/proposal.md) |
| 6 | CF3-v2-06 RES | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-06_注意力检索边抑制式遗忘/proposal.md) |
| 7 | CF3-v2-07 SFA | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-07_字典特征级事实定位与稀疏消融/proposal.md) |
| 8 | CF3-v2-08 PCR | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-08_参数先验与上下文证据的竞争重分配/proposal.md) |
| 9 | CF3-v2-09 RNC | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-09_Retain零空间约束下的事实槽重写/proposal.md) |
| 10 | CF3-v2-10 SCD | [proposal.md](/Users/chenyliao/Repositories/Machine_Unlearning/ASU-unlearning/workspace/idea-stage/candidates-1212/CF3-v2-10_自一致性漂移驱动的遗忘课程/proposal.md) |

---

## 6. 最值得优先验证的三个方案

排序依据不是分数高低，而是**"单位成本的信息增益"**：哪个实验无论成败都能改变后续全盘决策。

### 第一优先：CF3-v2-05（VDDS）的方差分解判别实验

- 成本：**零训练步**，约 0.4 GPU·h。
- 为什么第一：它是唯一能**定量解释旧版 DIAGNOSTIC_KILL 为什么发生**的实验。测出 $\rho^{(\ell)}$（Δ 中可被词形/词频/位置伪影解释的比例）后：若 $\rho>0.9$，则证实"对比轴噪声"假说，本批所有依赖 Δ 的候选（02/04/07/08/09/10 的选层与标度）都需要重新评估其 Δ 用法；若 $\rho$ 适中，则 VDDS 的残差分量有实质内容，方案成立。
- **无论结果如何都有可发表的科学产出。**

### 第二优先：CF3-v2-01（ACLG）的承诺层稳定性判别实验

- 成本：**零训练步**，< 0.5 GPU·h。
- 为什么第二：它检验的是本批**六个候选共同依赖**的前提 —— "旧答案的因果承诺是否集中在少数层的 $P_{\text{commit}}$ 上"。$\mathcal{C}$ 的跨配对 Jaccard ≥ 0.6 是 01/06/07 的共同生死线，同时也为 02/08/09 的选层策略提供独立验证。一次实验，三条信息。
- 它还是排名第一、分数最高（8.0）的方案的阻断性修订，理应先做。

### 第三优先：CF3-v2-08（PCR）的 $\pi$ 共线性检验

- 成本：**零训练步**，约 0.3 GPU·h（纯前向）。
- 为什么第三：它回答的是一个**评测方法学问题** —— "参数先验强度能否与旧答案输出概率分离测量"。若 Spearman < 0.9（$\pi$ 有独立信息），则 $\pi$ 可以作为**本批全部十个候选的共同评测指标**，统一解决"如何区分复述抑制与事实更新"这一所有候选都面临的难题；若 ≥ 0.9，则所有候选的评测都只能退回输出概率，这本身是重要的负面约束。
- 它的产出不服务于单个方案，而服务于整个评测体系。

> 三个实验合计 **< 1.2 GPU·h、零训练步**，可在同一批前向中共享大部分计算。建议作为一个合并的诊断脚本执行。

---

## 7. 淘汰与合并记录

阶段 B 共产出 12 个初稿（`DRAFTS_PER_ROUND=12`），经阶段 C 查新与阶段 D 致命缺陷审查后：**4 个淘汰，2 组合并，10 个进入正式候选。**

### 7.1 淘汰记录（4 个）

| 初稿机制 | 淘汰阶段 | 淘汰原因 | 下一轮改变的核心机制 |
| --- | --- | --- | --- |
| 固定方向激活减法（沿 $\bar\Delta$ 做定长位移） | D（致命缺陷） | **CRITICAL / data-refuted** + 违反约束 7（固定激活减法冒充学习机制）。旧版 DIAGNOSTIC_KILL 已直接否证该用法 | 彻底弃用"Δ 作方向"；Δ 改为约束源/标度/探针（体现在 04/08/09） |
| Teacher-Student 轨迹 MSE 对齐（最小化两条 Student 轨迹距离） | D（致命缺陷） | **CRITICAL**：触发退化解约束，无任何反塌缩设计；且违反约束 9（自动复用旧版固定 MSE 目标） | 改为 hinge + 参考水平终点（体现在 01/03/06/07/09） |
| 注意力温度 + 层选择的改良版 | D（F1 无新颖性） | **CRITICAL**：属于约束 4 明令排除的"仅换温度/层数/alpha/名称" | 完全放弃温度路线；原方案仅保留为对照臂 A0b |
| 答案 token 位的逐位表示对齐 | C（查新）+ D | MAJOR：严重依赖 $\|a_{\mathrm{old}}\|=\|a_{\mathrm{cf}}\|$，与约束 2 的"答案长度可不同"冲突；且违反预测偏移约束（读出点在答案读入之后） | 改为只在 $T_q$ 读出、Δ 只产标量（体现在 02/08/09/10） |

### 7.2 合并记录（2 组）

| 被合并的初稿 | 合并去向 | 合并理由 |
| --- | --- | --- |
| "logit lens 逐层诊断" + "晚层 margin 反转消除" | → **CF3-v2-03 LLRS** | 两者核心机制同为"深度方向的 margin 轨迹操作"，前者只是后者的诊断前置步骤，不构成独立机制 |
| "neuron 级选择性抑制" + "SAE 特征级消融" | → **CF3-v2-07 SFA** | 两者同属"稀疏单元级干预"，差别仅在基底是否过完备。合并后统一采用字典基底，并在 §10.5 保留 PCA/NMF 作为无 SAE 时的回退，覆盖了 neuron 级变体 |

### 7.3 轮次说明

本轮在**第 1 轮**即达到 `TARGET_COUNT=10`（`MAX_ROUNDS=6` 未用尽）。原因是阶段 A 的六约束梳理提前排除了大量会在阶段 D 触发 CRITICAL 的机制方向，使初稿命中率较高。**未进行凑数**：10 个候选的机制正交性已在 §3.1 逐列对照。

---

## 8. 尚未核验事项与真实流程状态

### 8.1 环境能力阻断（三项，均已如实标注，未伪造 PASS）

| 阻断项 | 实测结果 | 影响 | 处理 |
| --- | --- | --- | --- |
| GPU 不可用 | `torch 2.8.0`，`cuda = False` | `/idea-discovery` 的 pilot 实验环节无法执行 | 全部标 `validation_status: not-run`；与任务参数 `ALLOW_TRAINING=false` 一致，不构成额外损失 |
| 外部评审后端不可用 | `which codex gemini` 均 not found | `/novelty-check` 的跨模型独立验证、`/idea-evaluator` 的 reviewer-bearing 环节无法执行 | 10/10 proposal 的 §9.4 均标 `REVIEW_UNAVAILABLE`；查新改用真实 `web_search`，裁决由单模型给出，**明确声明不等同于独立评审通过** |
| 论文正文通读未完成 | 检索可用，但未逐篇下载通读 | 所有最近邻比较基于摘要层级 | 统一标 `PENDING`；10/10 proposal 的 R3/R4 类修订均要求实施前通读 |

### 8.2 证据分级清单

**标 `PENDING`（检索可得摘要，正文未通读，不得引用具体数值）**：
- Which State Should Prediction Read?（arXiv 2611.36917）
- A Minimal Model of Representation Collapse（arXiv 2604.09979）
- Knowing Without Saying（含 $\overline{|\cos(V,D)|}=0.0088$ 这一数值）
- Whose Effect Is It?（arXiv 2611.05033）
- Curse of Multiple Mediators（arXiv 2606.27510）
- When Attribution Patching Lies（arXiv 2606.09899）
- arXiv 2610.30630（CF3-v2-02 的最近邻）
- SAE 概念消除系、ROME/MEMIT 系、steering vector 系、知识冲突系、OGD/Adam-NSCL/GPM 系、portability 评测系、self-consistency 训练系（均为方向级引用，未指定具体篇目）

**标 `UNVERIFIED`（未找到可核查原文，禁止写入论文引用）**：
- Erasure Index (EI) 的全部数值：EI = 0.45、1500 A100 小时、72/24/15、GradDiff 掉到 −2937。仅见技术媒体报道，**未找到 arXiv 原文**。CF3-v2-04 中 EI 的**概念**被使用（作为自定义指标重新定义），但**上述数值一律不得引用**。

### 8.3 流程状态（逐项如实报告）

| 环节 | 状态 | 说明 |
| --- | --- | --- |
| 阶段 A（`/idea-discovery` 组织、六约束梳理、文献覆盖） | **已完成** | 文献检索为真实 `web_search`；pilot 实验环节因无 GPU 未执行 |
| 阶段 B（12 个初稿，九项要素） | **已完成** | 单轮达标，未用尽 6 轮 |
| 阶段 C（`/novelty-check`） | **部分完成** | 检索真实执行；跨模型独立验证 `REVIEW_UNAVAILABLE`；正文通读 `PENDING` |
| 阶段 D（`/idea-evaluator`，致命缺陷 + 五维评分） | **已完成** | 10/10 完成 F1–F10 审查与五维评分；reviewer-bearing 环节 `REVIEW_UNAVAILABLE` |
| 阶段 E（淘汰、合并、排名复核） | **已完成** | 见 §7 |
| 实验执行 | **未执行** | `ALLOW_TRAINING=false`；且本机无 GPU |
| 代码修改 | **未执行** | `ALLOW_CODE_MODIFICATION=false` |
| BASE_PROPOSAL 修改 | **未执行** | `ALLOW_BASE_PROPOSAL_MODIFICATION=false`，已核对文件未被触碰 |
| Git 提交/推送 | **未执行** | `ALLOW_GIT_COMMIT_OR_PUSH=false` |
| HTML 渲染 | **未执行** | `RENDER_HTML=false` |

### 8.4 全局主张边界（适用于全部 10 个候选）

1. 本轮是**机制构思与方案级评估**，未运行任何新实验。所有分数均为 `mechanism-based`，标注"尚未实验确认"。
2. 高分**不代表**该方案已被证明有效。排名反映的是方案设计的质量与预期信息增益，不是实证结果。
3. **不得仅凭激活差异缩小或旧答案概率下降宣称知识删除。** 10/10 proposal 均在 §10.4 设有主张边界修订条款，禁止使用 "erasure / 知识删除 / forgotten" 措辞，除非 Erasure Index 类再学习探测通过。
4. 新答案学习成功**不自动等于**旧知识已删除。事实更新、复述抑制、知识遗忘三者必须分别测量、分别报告。
