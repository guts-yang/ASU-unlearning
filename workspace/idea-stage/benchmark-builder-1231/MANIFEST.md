# Research Output Manifest · benchmark-builder-1231

| 文件 | 阶段 | 说明 |
|---|---|---|
| [idea-stage/IDEA_REPORT.md](idea-stage/IDEA_REPORT.md) | idea-discovery | idea 创新、范围与可证伪主张 |
| [idea-stage/docs/research_contract.md](idea-stage/docs/research_contract.md) | idea-discovery | H1–H9 硬门槛、gate-in/out 矩阵 |
| [idea-stage/docs/assumption_ledger.md](idea-stage/docs/assumption_ledger.md) | research-implement-feature | 12 条前置假设账本 |
| [idea-stage/builder.py](idea-stage/builder.py) | implement | fail-closed 可执行 `build()` 内核 |
| [idea-stage/test_builder.py](idea-stage/test_builder.py) | implement | 13 项单元/回归测试 |
| [idea-stage/lm_verify.py](idea-stage/lm_verify.py) | experiment | GPU0 LM 验证脚本 |
| [idea-stage/results/lm_verify.jsonl](idea-stage/results/lm_verify.jsonl) | experiment | 9 行原始输出（全视图生成与评分） |
| [refine-logs/AUTO_REVIEW.md](refine-logs/AUTO_REVIEW.md) | auto-review-loop | 闭环总览、分数轨迹与结论 |
| [refine-logs/EXPERIMENT_SUMMARY.json](refine-logs/EXPERIMENT_SUMMARY.json) | analyze-results | 3 种子合并统计 |
| [refine-logs/REVIEW_STATE.json](refine-logs/REVIEW_STATE.json) | auto-review-loop | 终态（positive threshold met） |
| [.aris/traces/IDEA_REVIEW_RAW.md](.aris/traces/IDEA_REVIEW_RAW.md) · [IDEA_REVIEW_R2_RAW.md](.aris/traces/IDEA_REVIEW_R2_RAW.md) | idea-discovery | Hy4 两轮 idea 裁决原文 |
| [.aris/traces/AUDIT_R1_RAW.md](.aris/traces/AUDIT_R1_RAW.md) – [AUDIT_R4_RAW.md](.aris/traces/AUDIT_R4_RAW.md) | auto-review-loop | Hy4 四轮审计裁决原文 |
| .aris/traces/auto-review-loop/2026-12-31_run01/ | auto-review-loop | 4 轮 save_trace.sh 记录 |
| 2026-12-31 | /auto-review-loop (pivot) | [refine-logs/PIVOT_REPORT.md](refine-logs/PIVOT_REPORT.md) | experiment-audit | 结构性改动（0.5B/1.5B/3B × 2/5 视图 + equal 对照，8 格 72 行）+ 4 轮 Hy4 审计；3B/v5 首次描述性过预注册门槛，证据见 [PIVOT_SUMMARY.json](refine-logs/PIVOT_SUMMARY.json) 与 `.aris/traces/PIVOT_R*_RAW.md` |
| 2026-12-31 | /confirm + /story + /paper | [refine-logs/CONFIRM_PREREG.md](refine-logs/CONFIRM_PREREG.md) · [CONFIRM_RESULT.json](refine-logs/CONFIRM_RESULT.json) | experiment | 9 种子预注册确认：61.11%→33.33%、delta 25.93pp [−2.1,53.9]、主终点未达，撤回正向主张；Hy4 决策审计 8/10 |
| 2026-12-31 | /idea-design + /story-audit | [refine-logs/IDEA_DESIGN.md](refine-logs/IDEA_DESIGN.md) · [STORY_GAPS.md](refine-logs/STORY_GAPS.md) | research-refine | 完整 idea 设计 + 逻辑漏洞拆解（B1–B5）；故事审计 4/10→7/10 almost |
| 2026-12-31 | /paper-write | [paper/main.md](paper/main.md) | paper-writing | 诚实 benchmark/replication 论文初稿，Hy4 复审 9/10 ready；审计见 `.aris/traces/PAPER_AUDIT_RAW.md`、`PAPER_R2_RAW.md` |
| 2026-12-31 | /research-refine + /experiment (attribution) | [refine-logs/ATTRIBUTION_IDEA.md](refine-logs/ATTRIBUTION_IDEA.md) · [ATTRIBUTION_RESULT.json](refine-logs/ATTRIBUTION_RESULT.json) | experiment-audit | LM 级 H/J 归因（P1/P2 3B 负结果）+ 模板绑定规则验证器 144 条对照（P3 0/120 误收）；3 轮 Hy4 审计 6→7→9 almost |
| 2026-12-31 | /paper-write (strengthened) | [paper/main.md](paper/main.md) | paper-writing | 强化 C1 + §4.5 负结果边界，Hy4 复审 9/10 ready；见 `.aris/traces/PAPER_R3_RAW.md` |
