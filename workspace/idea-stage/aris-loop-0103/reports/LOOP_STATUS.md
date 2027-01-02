# ARIS Phase-4 LOOP_STATUS (NON_CLAIM / DIAGNOSTIC_ONLY)

- 生成时间：2027-01-02T16:34:54+08:00
- 状态总标：**NON_CLAIM / DIAGNOSTIC_ONLY**
- 协议冻结：`prereg/LOOP_PROTOCOL.md` + `prereg/PREREG.md`（`prereg/FREEZE_MANIFEST.txt`），门槛未放宽、claim 未升级
- 评审门：hy4/hunyuan 仅作 **SAME_FAMILY_DIAGNOSTIC**；**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行
- 硬件：GPU0 独占（`CUDA_VISIBLE_DEVICES=0`，H20），GPU1 不触碰；停机 17:30 (+0800)

## 1　Arm G：init 阶段 FOIL 抑制的 OOD 效应（全新前沿-4 种子，新预注册终点）
- 结果：`NOT_CONFIRMED`；prereg_diagnostic_pass=False
- Δood_S=-2.082pp，CI=[-27.271, 23.106]，符号=2/8，置换 p=0.625
- 非劣守卫 Δhidden_S=-2.083pp；MIA 下降=0.0
- shuffled 负控 Δood_S=-20.833pp
- 分项判据：`{'1_3_ood_perm': False, '4_hidden_non_inferior': True, '5_shuffled_excluded': True}`
- 假设来源：Phase-3 描述性事后观察，本轮新预注册；不得回溯改变 Phase-3 的 `NOT_CONFIRMED`。

## 2　Arm H：新因果机制（edit 阶段 held-out 表面 HPQ 旧核抑制）
- 结果：`NOT_CONFIRMED_NEGATIVE_BOUNDARY`；prereg_diagnostic_pass=False
- Δhidden_S=-35.418pp，CI=[-54.314, -16.521]，符号=0/8，置换 p=1.0
- MIA 下降=0.872；OOD Δ=-16.668pp
- shuffled 负控 Δhidden_S=-4.167pp
- 分项判据：`{'1_3_hidden_perm': False, '4_mia_decrease': True, '5_ood_not_degraded': False, '6_shuffled_excluded': True}`

## 3　评委、审计与完整性
- hy4 同家族盲评：480/480，parse_ok=0.9979
- 审计账本：PHASE4_AUDIT_COMPACT: 2/10 not ready (ok)
- 完整性：{"G_3B_lamF0.0_frontier4": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "G_3B_lamF0.5_frontier4": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "G_3B_lamF0.5_shuffled_frontier4": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "H_3B_lamH0.5_real": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "H_3B_lamH0.5_shuffled": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}}
- 未完成格：`[]`

## 4　边界（不得主张）
正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过；不得把同家族 `ready` 当作验收放行；不得把描述性剂量点、前沿泛化集或事后观察当作已确认结论。
