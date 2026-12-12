# 归档 · 批次 1212-2（2026-12-12）

**来源**：`../../candidates-1212-2/`（批次 1212-2：固定 ASU 教师，改"目标如何落到学生上"）
**口径**：沿用 `../README.md` 的约定——**正文逐字节保留，不删除、不改写结论**；仅在候选 `proposal.md` 的 front-matter 增加 `status: ARCHIVED — <原状态>`、`archived_at`、`archived_reason`，并修正 front-matter 内指向本目录文档的相对路径。
**证据**：本目录的 `PROBE_SPEC.md`（纯前向 D1–D5 + 一阶探针 FOSP 的预注册）、`VERDICT.md`（其裁决）、`TRAIN_SPEC.md`（训练阶段预注册）、`TRAIN_VERDICT.md`（21 个 125 步训练 run 的裁决）；运行记录 `../../../experiments/methods-1212-2/RUN_LOG.md`。全部 `claim_level=false`。
**现状说明**：批次现役候选与结论摘要见 `../../candidates-1212-2/README.md`。

## 已淘汰候选

| 候选 | 原状态 | 归档原因 | 证据 |
|---|---|---|---|
| `B01_金标质量分解目标/` | `ELIMINATED_FIRST_ORDER` | 一阶判劣：`wrong_top1` +0.044 [+0.038,+0.050]、`c_nEOS` +0.760 不利 | `VERDICT.md` §3.1 |
| `B02_生存加权遗忘损失/` | `KILLED_DEGENERATE` | D5：教师沿 gold 前缀的生存概率在首 token 后塌缩（`n_eff`≈1.02） | `VERDICT.md` §2 D5 |
| `B03_视图平均教师/` | `NEGATIVE_TRAIN` | 训练级：VAT 对 ASU_mv 规则判负；E4 成立（ASU 跨模板迁移≈1.0）；增广对 EOS 有益但 `ρ_eff`=0.785 未达平价 | `TRAIN_VERDICT.md` §3–§5 |
| `B04_实例标定温度/` | `KILLED` | D3：item 间变异系数 0.293 [0.264,0.321]，CI 上限 < 0.5 | `VERDICT.md` §2 D3 |
| `B06_教师对齐闸门/` | `PREMISE_UNSUPPORTED` | **用户 2026-12-12 裁决计为淘汰**。前提不成立：D4 `r_reach`=0.614 [0.583,0.647]；训练级 3.749 对教师 5.144 | `VERDICT.md` §2 D4、`TRAIN_VERDICT.md` §5 |

**保留在原批次、未归档**：`B05_提示位置基座锚`（`NOT_ASSESSED`：判别读出未实现，无任何结果）。

## 注意事项

1. B01 的淘汰是**一阶**的，训练级未测；FOSP 对"选择性"与"跨模板迁移"的预测在训练里被证伪（`TRAIN_VERDICT.md` §7），该淘汰的预测效度存疑。归档**不禁止**训练级复测，复测前须先读该节。
2. B02/B03 的核心算子已有近邻（PALU / JensUn++ / SHRED；DUET；Unilogit / GUARD 对 B01），归档后不得作为新方法重提。
3. 归档不代表负结果失去价值：上述判据与读数是"教师连贯性标定"（本批次最强信号，非候选）的对照基线。
