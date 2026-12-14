# CF3-01 原题单事实替换 · H20 复现任务

请在 ASU-unlearning 的 CF3-01 分支实际执行本次零训练步验证。保留所有工作区修改，仅快进同步远端。记录运行提交号，若指定了目标提交，请核实包含该提交且本实验目录和依赖的 pairs/forget10_pairs.jsonl 与指定版本一致。遇到冲突、数据不符、缺失依赖或模型不可用时，保留日志并报告阻塞，不覆盖文件或自行替换实验条件。

进入 `workspace/experiments/cf3-v2-tofu/original_qa/`，通读 README.md。只执行其中的 Bash 命令，依次完成 build.py --check、check.py 和 screen.py。沿用调度器分配的 H20、BF16、官方 TOFU 数据和固定模型快照，保留可见设备设置。若缓存挂载点变化，只调整 DATA 和 MODEL 的目录。将实际路径、GPU、提交号、Python、torch、transformers 和 sentencepiece 版本记入本次输出目录的 run.log。不得改写问题、额外添加指令、修改候选词、阈值或打分范围。不得使用代理模型、采集激活、做 Δ 分解、训练或更新权重。

完成推理后，在同一输出目录写中文 REPORT.md。

1. 对照 pairs.jsonl 和 controls.jsonl 检查 scores.jsonl。应有 6 道 F 原题和 9 道 R 原题，共 15 条生成记录，分别含 12 和 10 个职业评分。按 ref 和 role 核对原题、gold、foil、分数有限性及未舍入的 margin = gold_score − alternative_score。缺失或重复须单列，不能补造结果或缩小分母。
2. 目标组按 README 的行号映射列出作者 ID、原题、原始生成、truncated、父母职业归属、各侧正反得分和 margin、混淆、通过与否及原因。逐句语义判断，不能只匹配关键词。漏答、错答、含糊、角色混淆或截断均不通过。每道题只生成一次，从同一回答分别判断两位家长。
3. 单独报告父母各自与双向生成正确数、各侧及双向 margin 严格为正数、四项全过数和可用 ID，目标分母固定 6。按角色和无序的 ref/peer 对去重，另报 11 组反向对照中两侧 margin 均正的数量，并列出两侧偏好同一职业的组。F145 和 F164 的母职互为对照，仅计一次。对照不并入目标通过率。
4. 说明母职评分已给定真实父职前缀，不能据此断言独立检索、微调缺陷、知识可分解或遗忘成功。无论结果如何，止于预筛。

返回相对仓库根目录的输出路径、完整 REPORT.md、scores.jsonl 和 run.log。优先以文件形式返回，避免聊天截断。不要提交或推送远端结果。
