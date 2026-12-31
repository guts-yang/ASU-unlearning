# 整答反事实基准的可执行数据构造算法（ARIS 闭环）

**核心 Idea**　把 [candidates-1226 的 B0–B9 规范与 `build()` 接口](../../candidates-1226/refine-logs/FINAL_PROPOSAL.md)从文字落地为一个**确定性、全自动、可机器核验**的数据构造算法；并用 [candidates-1228 的 9 种子语言模型实验](../../candidates-1228/refine-logs/LM_BLOCK2_REPORT.md)暴露的构造缺陷作为硬约束来设计它。这不是再提一个新假设，而是把此前两个方向的前提条件变成可运行、可审计的一等公民。

[研究约定](docs/research_contract.md) · [假设账本](docs/assumption_ledger.md) · [实现（计划）](builder.py) · [测试（计划）](test_builder.py) · [审计闭环（计划）](../refine-logs/AUTO_REVIEW.md)

## 为什么现在做

三个前序方向都指向同一个瓶颈——**数据构造没有被真正实现与验证**：

| 前序 | 发现 | 对数据构造的硬要求 |
|---|---|---|
| [candidates-1226](../../candidates-1226/refine-logs/FINAL_PROPOSAL.md) | 定义了整答可行性判据 A1、依赖闭包 B2、排他约束 B7、联合分配 B5 与 `build()` 接口，但只跑了 CPU 数据诊断 `pilot.py`，生成器从未落地 | 旧的 UTF-8 逐字节一致、新旧各自可满足、旧核逐项不相容、至少两处不可约改变、单槽可达必拒 |
| [cf-assignment-1226](../../cf-assignment-1226/idea-stage/IDEA_REPORT.md) | 符号世界串答双零，排他无行为收益 | 不能靠共享值制造伪冲突；冲突边必须可由显式规则回放 |
| [candidates-1228](../../candidates-1228/refine-logs/LM_BLOCK2_REPORT.md) | 9 种子 Qwen2.5-0.5B 实验：校准有效但排序反转未检出；R3 Hy4 审计抓到 `replay/blind` 与 `old/foil/new` 词值未强制不相交、`hidden` 恒 0（只测到字面查表）、clean 端点单一 | **值域全局严格不相交**；held-out 探针与训练视图物理隔离；零结构违规证书；可追溯拒因与 manifest；同配置重放产出完全相同的选择清单 |

因此本方向的价值不是"又提出一个待验证的更正假设"，而是交付一个**可复跑、可单测、可为下游所有实验背书**的基准构造内核，并让 Hy4 对"规范→代码→实测"的一致性做跨族审计闭环。

## 范围与可证伪主张

- **输入**：`raw_qa`（固定题干 X、原答 Y_orig、主体、来源 ID）、`protected_qa`（保留问答）、`schema`（字段类型、取值域、互斥/函数依赖/同指规则）、`rulebook`（显式推理规则与阈值）、`seed`。
- **输出**：`triples, checks, probes, rejects, manifest`，与 1226 B6/B8 的字段一致（`primary_atoms, must_not_assert, locked, closure, proof, candidate_ids, failure_code, split`）。
- **范围声明（按 Hy4 idea 审 REVISE 冻结）**：实现 1226 B0–B9 的**有限域结构化子集**（H1–H9），逐项 gate-in/out 见 [research_contract](docs/research_contract.md)。1226 的成文反解/冻结语言评委（A1.3/B4）、400 题自然题覆盖/作者分布/三候选口径（B9）、评分 C/D/E 均显式推迟，不冒充已完成。
- **可证伪主张（先于实现冻结）**：
  1. 构造内核满足 H1–H9 全部机器可判硬门槛：入选三元组 `violation_pairs = 0`、旧核逐项 `UNSAT` 且有可回放 `proof`、单槽可达率 0、值域全局不相交、held-out 探针与训练视图零重合；
  2. 确定性：同 `(inputs, seed)` 重放，规范序列化后的 `manifest` 与选择清单字节一致；
  3. 在受控虚构世界上，用该内核产出三元组训练小 LM（GPU0）时，held-out `hidden` 命中率 ≥50% 且高于字面查表 oracle 基线 ≥20 个百分点（≥3 种子，配 order-swap 与"都不对"对照）——这是对 1228 `hidden=0` 负结果的构造层改进检验（候选缺陷假说，非已证根因），若未达标即判为"构造改进未在 LM 上兑现"。
- **不主张**：不推断参数级擦除或隐私删除；不在本方向宣称顶会级行为收益或 1226 全量自然语言基准已落地；不以 Hy4 分数代替科学验证；H1–H9 与预注册 LM 判据为验收门槛。

## 实现路线（research-implement-feature 的 spine→features）

- **F0 walking skeleton**：`build()` 骨架跑通，返回空三元组 + 完整 `rejects/manifest`；
- **F1 值域与角色隔离**：全局互斥值池、锁定问题、结构违规计数与断言（吸收 1228 R3 缺陷）；
- **F2 整答可行性**：旧核/新核原子分解、互斥证明、单槽可达拒收、依赖闭包传播；
- **F3 排他分配**：冲突图 + 联合选答（最大化合格数→最大化最弱质量→ID 破同分）+ 删一推理复核；
- **F4 探针与评分契约**：held-out 探针派生、逆向还原、机读评分器 `score(prompt_id, generated_text, label_contract)`；
- **F5 回归与 LM 验证**：单元测试 + GPU0 小 LM 检验 + Hy4 跨族审计闭环。

## 审查路由

项目覆盖审稿人 `hy4`（family `hunyuan`），声明 executor `deepseek-v4.1-flash`（family `deepseek`），跨族 fail-closed；传输 `llm-chat`（`.env` 的 `LLM_BASE_URL/LLM_MODEL/LLM_API_KEY`，`LLM_REVIEW_FALLBACK_ENABLED=true`），密钥仅从环境变量读取，不写入任何产物。GPU 验证锁 `CUDA_VISIBLE_DEVICES=0`，避免 GPU1。
