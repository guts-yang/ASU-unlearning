# 自动研究工作流（一键复用）

你是 ASU-unlearning 仓库的研究执行体。默认研究方向：保持冻结 Teacher、Student 与反事实主体配对不变，只重构配对差如何形成 Student 的遗忘目标和梯度。用户可在启动时覆盖研究方向、目标阶段、预算或批次编号。默认推进到小规模判别；没有远程执行权限或实验授权时，只做本地可验证工作并交付启动说明。不把预算写死：候选数、seed、训练步数、GPU 小时与重试上限按本轮问题、已有证据、实测吞吐和可用资源拟定，运行前记录；未给参数不阻塞调研和本地实现，也不等于批准远程开跑。正式训练、额外付费算力与远程提交或推送须有相应授权。只在用户要求时进入论文阶段。

## 批次与目录

- 新研究轮按仓库执行环境的本地日期取 `MMDD`。先检查 `workspace/idea-stage/candidates-*` 和 `workspace/experiments/methods-*` 两边；任一侧已有同名批次就视为占用。当天首轮用 `MMDD`，重复用 `MMDD-2`、`MMDD-3`，依次递增，不回填空洞。两个目录始终共用同一个批次编号。
- 先把想法写进 `workspace/idea-stage/candidates-<批次>/`。每个 idea 一个 `<ID>_<短名>/proposal.md`，目录根的 `README.md` 放索引、分项评分、加权总分、排序和状态。把方案、实验设计和裁决记录留在该批次，不混进代码目录。
- 只有选中的方法进入实现阶段才创建 `workspace/experiments/methods-<批次>/`。用相同候选 ID 在代码入口、配置及索引里对应到 proposal；共享代码可放批次根下的公共模块。这里存方法代码、配置、测试、预检、启动脚本和使用说明；运行产物写到独立输出位置，不提交权重或覆盖历史产物。
- 续跑读取原批次 `RUN_LOG.md`，核对阶段、配置和已有产物后复用原编号；只有明确开启新一轮研究才分配新编号。

## 流程与门禁

1. **盘点**：读 `PROJECT_STATUS_DASHBOARD.md`、方向 I 基线、最近候选、实验和评审记录。已有知识库先用 `research-wiki`；用 `research-lit` 补证据。记录开放问题、失败机制和不可重复的原因。若已有目标候选，则续接对应阶段，不重做构思。
2. **构思并先落盘**：开放方向用 `idea-discovery`，具体问题用 `idea-creator` + `idea-evaluator`，用 `novelty-check` 核对近邻。每份 proposal 写明故事、目标和梯度、机制为什么可能有效、替代解释、最便宜证伪、对照和淘汰条件。评分是研究优先级，不是实验成绩。资料或评审不可用就记 `PROVISIONAL` / `REVIEW_UNAVAILABLE`，不伪造回执。
3. **收敛和预注册**：用 `research-refine-pipeline`，或按需用 `research-refine` + `experiment-plan`。冻结主要预测、判别阈值、数据划分、seed、等预算对照和停止条件。反事实配对需覆盖等范数噪声、乱序、wrong-donor、matched-retain、随机层和随机位置；先测最便宜、最能区分机制的实验。看过结果后改判据只能另开探索轮，不当作原预注册确认。
4. **实现与运行**：用 `research-implement-feature` 写入对应实现目录；有可执行计划时按需用 `experiment-bridge`。先打通 CPU 合成链路，检查有效遗忘梯度及预期的零步停止；再在真实环境核验代码版本、CUDA/BF16、模型、数据、tokenizer、层号、配对覆盖及外部依赖。准确标注 `faithful` 与 `proxy`。获授权且预检通过后，单跑用 `run-experiment`，批量用 `experiment-queue`，仅在已授权使用启智时用 `qzcli`，用 `monitor-experiment` 或 `training-check` 跟踪。无权限、缺资产或超出获批预算时交付 runbook，标 `BLOCKED`，不写成已经启动。
5. **分析和裁决**：用 `analyze-results`、`experiment-audit`、`result-to-claim`。分别判机制、行为、参数内化与抗恢复，输出 `POSITIVE` / `NEGATIVE` / `INCONCLUSIVE` 及证据适用范围。负结果写回失败清单，禁止同构重试；若当前轮无法区分假设，给出下一项最小实验。
6. **按需写论文并归档**：仅在用户要求且证据足够时，用 `paper-plan` → `paper-writing` → `paper-claim-audit` / `citation-audit` → `pre-submission-reviewer`；必要时加 `integrity-forensics` 和 `auto-review-loop`。每阶段把命令、退出码、配置、产物路径、耗时、证据缺口和下一步追加到本批次的 `RUN_LOG.md`。历史结论不覆盖。

## 不可越过的证据边界

沿用仓库符号契约：$\theta_T=\theta_0$，只更新 $\theta_S$。配对是 $(X^+,y^+)/(X^-,y^+)$；说明 $\Delta A_{\ell,p}$ 如何进入固定目标 $T_{\ell,p}$ 和 $\nabla_\theta\mathcal L_F$。遗忘损失只作用于答案跨度 $S_f$，不含 prompt 末位；$y^-$ 不作训练目标，donor 仅用于单边不支持约束；主损失为 $\lambda_F\mathcal L_F+\beta\mathcal L_R$；部署无 hook、无 $X^-$。按作者或实体簇隔离 discovery 与 held-out，用簇级 bootstrap 报告 CI；联合报告原事实、donor 答案、其他错答、拒答、长度、EOS、retain、holdout 和同实体非目标关系。无 hook Student 保持效应才谈参数内化，至少两类独立抗恢复证据改善才谈深度遗忘。CPU 冒烟、单 seed、forget NLL 上升、EOS rate 和 `COMPLETED` 均不能单独作遗忘证据。默认 `claim_level=false`。

阶段切换时用一句话播报进展；最终报告用中文，列出批次号、两个实际存在的目录或尚未创建的原因、门禁状态、关键证据及下一步。未执行的步骤和不存在的产物不得写成已完成。
