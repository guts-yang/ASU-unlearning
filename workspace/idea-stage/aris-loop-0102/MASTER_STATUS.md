# MASTER_STATUS (ARIS Phase-3 闭环 · NON_CLAIM / DIAGNOSTIC_ONLY)

- 生成时间：2027-01-02T13:14:21+08:00
- 状态总标：**NON_CLAIM / DIAGNOSTIC_ONLY**
- 协议冻结：`prereg/LOOP_PROTOCOL.md` + `prereg/PREREG.md` + `prereg/CLOSURE_N1.md` + `prereg/IMPLEMENTATION_NOTE.md`（`prereg/FREEZE_MANIFEST.txt`），门槛未放宽、claim 未升级
- 评审门：hy4/hunyuan 仅作 **SAME_FAMILY_DIAGNOSTIC**；**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行
- 硬件：GPU0 独占（`CUDA_VISIBLE_DEVICES=0`，H20），GPU1 不触碰；停机 2027-01-02 17:30 (+0800)

## 1　原 idea 收口
- 「训练视图多样性 → held-out 正向收益」正式收口（`prereg/CLOSURE_N1.md`）：两轮全新种子复验未过冻结门槛，本轮不追加种子；维持 N1 撤回。

## 2　Arm F：新因果机制（init 阶段等频配对旧史 FOIL 非似然抑制）
- 结果：`NOT_CONFIRMED`；prereg_diagnostic_pass=False
- λ_F=0.5 vs 0（确认 8 种子）：Δhidden_S=6.249pp，CI=[-26.162, 38.659]，符号=3/8，置换 p=0.40625（Bonferroni 0.0125）
- MIA AUROC 下降=0.0（基线 1.0 → 处理 1.0）；OOD Δ=27.084pp
- shuffled_foil 负控 Δ=4.166pp；sham 负控 Δ=8.333pp
- 分项判据：`{'1_3_hidden_perm': False, '4_mia_decrease': False, '5_ood_not_degraded': True, '6_shuffled_excluded': True, '7_sham_excluded': True}`
- λ_F=0.25 描述性 Δhidden_S=-6.251pp（OOD Δ=49.999pp）
- 描述性事后观察（非预注册判据、无多重校正）：真实臂 OOD_S 在 λ_F=0.5 与 0.25 下分别 +27.084pp 与 49.999pp，而 shuffled/sham 负控 OOD Δ 为 -2.083pp / -2.084pp；但主终点 hidden_S 未过门槛，且 OOD 在预注册中仅为「不退化守卫」而非确认终点，因此**不得**据此主张泛化收益，仅作为下一轮预注册候选假设。
- 与 Phase-2（N6）对照：edit 阶段压制同一旧核使 MIA AUROC 降至 0.024；本轮 init 阶段压制配对 FOIL 后 MIA 恒 1.0，即旧核成员痕迹未被削弱。

## 3　前沿-3 泛化集（预先声明，仅描述性，不得救援主检验）
- n=8；Δhidden_S=12.5pp，CI=[-17.983, 42.983]，符号=5/8；MIA 下降=0.0

## 4　评委、审计与完整性
- hy4 同家族盲评：576/576，parse_ok=1
- 审计账本：PHASE3_AUDIT_COMPACT: 2/10 not ready (ok)
- 完整性：{"F_3B_lamF0.25_real": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "F_3B_lamF0.5_real": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "F_3B_lamF0.5_shuffled": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "F_3B_lamF0.5_sham": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "F_3B_lamF0.0_frontier3": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "F_3B_lamF0.5_frontier3": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}}
- 未完成格：`[]`

## 5　边界（不得主张）
正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过；不得把同家族 `ready` 当作验收放行；不得把描述性剂量点、前沿泛化集或反平衡判据当作预注册确认。
