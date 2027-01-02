# ARIS Phase-2 实验进度（aris-loop-0101 · NON_CLAIM / DIAGNOSTIC_ONLY）

- 预注册于 2027-01-01 22:25 +0800 冻结（`prereg/LOOP_PROTOCOL.md`、`prereg/PREREG.md`、`prereg/FREEZE_MANIFEST.txt`），门槛未放宽；跨家族验收门 = `REVIEW_UNAVAILABLE`，hy4 仅同家族诊断，不得升级 claim。
- GPU0 全闭环完成（2027-01-01 22:29 → 2027-01-02 00:42 +0800），7 格 × 8 种子 = 56 行，未完成格 `[]`；所有行哈希链 7/7 PASS、`builder_sha256` 逐行重算 7/7 PASS；幂等续跑复验 8/8 SKIP。
- Arm D（原窄正向信号深入）：D1 前沿-2 8 种子 `v5−v2` = +12.5pp，CI `[−3.732, 28.732]`，符号 3/8，`p(H0:δ≤20pp)=0.859` → `NOT_CONFIRMED`；D2 24 种子合并 +25.695pp，CI `[15.117, 36.272]`，符号 16/24（门槛 ≥20/24），`p(H0:δ≤20pp)=0.141` → `NOT_CONFIRMED`；D3 `v5−lookup` +8.332pp，gap 分离未成立。未复活 N1。
- Arm U（新因果机制：edit 旧核非似然抑制 λ）：λ=0.5 vs 0 的 Δhidden_S = −31.25pp（CI `[−50.147, −12.353]`，符号 0/8，置换 p=1.0）；MIA AUROC 1.0→0.0243（下降 0.976），OOD +2.084pp；`shuffled_contract` −4.167pp、`sham` −10.418pp → `NOT_CONFIRMED_NEGATIVE_BOUNDARY`（新负边界 N6）。事后描述性观察：MIA 下降在两负控中同样出现（0.969 / 0.913），不能单独归因于「旧核-新核干扰」。
- 评委与审计：hy4 同家族盲评 672/672，`parse_ok=0.9985`；`PHASE2_AUDIT` 因 reasoning 8192 耗尽记 `REVIEW_UNAVAILABLE`（不把提示词正则误匹配当裁决），紧凑版 `PHASE2_AUDIT_COMPACT` = 2/10 `not ready`（同家族诊断，非验收）。
- 汇总：`reports/LOOP_STATUS.md`、`reports/LOOP_ANALYSIS.{json,md}`；逐格报告 `traces/<cell>_REPORT.md` 与 `_TRACE.json`；审计 `audits/`；运行 trace `traces/run_loop.txt`。
