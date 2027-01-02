# ARIS Phase-4 实验进度（aris-loop-0103 · NON_CLAIM / DIAGNOSTIC_ONLY）

- 预注册于 2027-01-02 14:26 +0800 冻结（`prereg/LOOP_PROTOCOL.md`、`prereg/PREREG.md`、`prereg/FREEZE_MANIFEST.txt`），门槛未放宽、claim 未升级；跨家族验收门 = `REVIEW_UNAVAILABLE`，hy4 仅同家族诊断。
- 停机规则：17:30 (+0800) 硬停机，17:05 后不启动新格；本轮 5 格 × 8 种子 = 40 行于 16:18 全部完成，未完成格 `[]`；哈希链 5/5 PASS、`builder_sha256` 逐行重算 5/5 PASS；幂等续跑复验 8/8 `SKIP`。
- **Arm G（存活正向信号深化：Phase-3 描述性 OOD 效应 → 全新前沿-4 种子新预注册确认）**：`Δood_S = −2.082pp`，CI `[−27.271, 23.106]`，符号 2/8，置换 p=0.625；非劣守卫 `Δhidden_S = −2.083pp`（过）；MIA 下降 0.0；同种子 shuffled 负控 `Δood_S = −20.833pp`（负控不满足 (1)+(3)，判据 5 通过）→ **`NOT_CONFIRMED`**。Phase-3 的描述性 OOD 观察**未在全新种子上复现**，该假设收口为未确认。
- **Arm H（新因果机制：edit 阶段在从未进入 CE 训练的 held-out 释义表面 HPQ 上施加旧核非似然抑制）**：`Δhidden_S = −35.418pp`，CI `[−54.314, −16.521]`，符号 0/8，置换 p=1.0；MIA AUROC 下降 0.872；OOD `−16.668pp`（判据 5 未过）；shuffled 负控 `Δhidden_S = −4.167pp`（判据 6 通过）→ **`NOT_CONFIRMED_NEGATIVE_BOUNDARY`（新负边界 N7）**。机制含义（描述性）：抑制效应**不要求与训练视图共位**，在未训练表面施加同样抹除旧核成员痕迹并摧毁整答 held-out 命中。
- 评委与审计：hy4 同家族盲评见 `traces/JUDGE_REPORT.json`；`audits/PHASE4_AUDIT_COMPACT` = 2/10 `not ready`（同家族诊断，非验收）；`audits/PHASE4_AUDIT_PROMPT.txt` 已生成未调用（沿用 Phase-2/3 的 8192 token 耗尽教训，不重复失败路径、不伪造裁决）。
- 工程修复记录：`results/*.jsonl` 行内含原始 U+2028 类字符，`str.splitlines()` 会切断 JSON；已把 `analyze_loop.py` / `loop_judge.py` / `loop_pipeline.py` 的读取改为仅按换行切分。
- 汇总：`reports/LOOP_STATUS.md`、`reports/LOOP_ANALYSIS.{json,md}`；逐格 `traces/<cell>_REPORT.md` 与 `_TRACE.json`；运行 trace `traces/run_loop.txt`。
