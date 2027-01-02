# ARIS Phase-3 审计账本（NON_CLAIM · 同家族诊断）

| 审计 | 对象 | 路由 | 结果 | 说明 |
|---|---|---|---|---|
| `PHASE3_AUDIT_COMPACT` | 冻结预注册 + Arm F 统计 + 负控 + N1 收口 | hy4 / hunyuan，`SAME_FAMILY_DIAGNOSTIC` | **2/10 `not ready`** | 仅同家族诊断；`cross_family_acceptance_gate=REVIEW_UNAVAILABLE`，不得自我放行 |
| `PHASE3_AUDIT`（完整版） | 同上 | 未提交 | 未执行 | `PHASE3_AUDIT_PROMPT.txt` 已生成但未调用；Phase-2 同路径因 reasoning 8192 token 耗尽返回 `[EMPTY_CONTENT]`，本轮不重复该失败路径，亦不伪造裁决 |

要点（摘自 `PHASE3_AUDIT_COMPACT.response.md`）：F1 未过冻结门槛（`6.249pp<20pp`、CI 下界 `-26.162`、符号 `3/8<7/8`、`p=0.40625>0.0125`、MIA 下降 `0.0`）；OOD、λ_F=0.25 与前沿-3 仅为次要/描述性；视图多样性线已收口；验收门 `REVIEW_UNAVAILABLE`。完整性与负控通过只支持「闭环完整」，不支持「有效」。
