# ARIS Phase-2 实验进度（aris-loop-0101 · NON_CLAIM / DIAGNOSTIC_ONLY）

- 预注册于 2027-01-01 22:25 +0800 冻结（`prereg/LOOP_PROTOCOL.md`、`prereg/PREREG.md`、`prereg/FREEZE_MANIFEST.txt`），门槛未放宽；跨家族验收门 = `REVIEW_UNAVAILABLE`，hy4 仅同家族诊断，不得升级 claim。
- 已完成格点（各 8 行，哈希链 PASS）：`D_3B_v5_frontier2`（hidden_S 12.5%、ood_S 41.667%）、`D_3B_v2_frontier2`（0% / 0%）、`D_3B_v5_lookup_frontier2`（6/8 行进行中，mean hidden_S 5.557%）。
- 评委诊断 `traces/JUDGE_REPORT.json`：120/120 项，parse_ok 0.9917，v5|hpq κ=0.8974、v5|ood κ=0.9574。
- `reports/LOOP_ANALYSIS.md`：D1/D2/D3 均 `INCOMPLETE` / `NOT_CONFIRMED`，未达预注册门槛，不得复活 N1。
- 进行中：`scripts/run_loop.sh` 仍在跑 `D_3B_v5_lookup_frontier2` 剩余种子；后续 `results/`、`traces/` 更新将另做增量提交，不覆盖 `candidates-1226/` 只读基准产物。
