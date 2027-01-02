# ARIS Phase-2 LOOP_STATUS (NON_CLAIM / DIAGNOSTIC_ONLY)

- 生成时间：2027-01-02T01:02:30+08:00
- 状态总标：**NON_CLAIM / DIAGNOSTIC_ONLY**
- 协议冻结：`prereg/LOOP_PROTOCOL.md` + `prereg/PREREG.md`（`prereg/FREEZE_MANIFEST.txt`），门槛未放宽、claim 未升级
- 评审门：hy4/hunyuan 仅作 **SAME_FAMILY_DIAGNOSTIC**；**跨家族验收门 = REVIEW_UNAVAILABLE**，无自我放行
- 硬件：GPU0 独占（`CUDA_VISIBLE_DEVICES=0`，H20），GPU1 不触碰

## 1　Arm D：原窄正向信号深入（消融 + 多种子 + 前沿）
- D1（前沿-2 8 种子 `v5−v2`）：`NOT_CONFIRMED`；
  mean=12.5pp，
CI=[-3.732, 28.732]，
符号=3/8，
p(H0:δ≤20pp)=0.859375
（门槛 0.025），D1_pass=False
- D2（24 种子合并，符号门槛 ≥20/24）：D2_pass=False，
mean=25.695pp，
符号=16/24，
p(H0:δ≤20pp)=0.141425
- D3（前沿 lookup 对照）：mean=8.332pp，
gap 与模板覆盖分离=False（描述性附加守卫）

## 2　Arm U：新因果机制（edit 旧核非似然抑制 λ）
- 结果：`NOT_CONFIRMED_NEGATIVE_BOUNDARY`；prereg_diagnostic_pass=False
- λ=0.5 vs 0：Δhidden_S=-31.25pp，
CI=[-50.147, -12.353]，
符号=0/8，
置换 p=1.0（Bonferroni 0.0125）
- MIA AUROC 下降=0.976，
OOD Δ=2.084pp
- shuffled_contract 负控 Δ=-4.167pp；
sham 负控 Δ=-10.418pp
- 分项判据：`{'1_3_hidden_perm': False, '4_mia_decrease': True, '5_ood_not_degraded': True, '6_shuffled_excluded': True, '7_sham_excluded': True}`
- λ=0.25 描述性 Δhidden_S=-20.833pp
- 描述性事后观察（非预注册判据）：MIA AUROC 下降在 `shuffled_contract` 与 `sham` 负控中同样出现，故旧核成员痕迹下降本身不能单独归因于「旧核-新核干扰」机制；须与 held-out 命中联合判读。

## 3　评委、审计与完整性
- hy4 同家族盲评：672/672，parse_ok=0.9985
- 审计账本：PHASE2_AUDIT: None/10 None (REVIEW_UNAVAILABLE)；PHASE2_AUDIT_COMPACT: 2/10 not ready (ok)
- 完整性：{"D_3B_v5_frontier2": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "D_3B_v2_frontier2": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "D_3B_v5_lookup_frontier2": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "U_3B_lam0.25_real": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "U_3B_lam0.5_real": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "U_3B_lam0.5_shuffled": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}, "U_3B_lam0.5_sham": {"n_rows": 8, "hash_chain_ok": true, "builder_sha256_recompute_ok": true}}
- 未完成格：`[]`

## 4　边界（不得主张）
正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过；不得把同家族 `ready` 当作验收放行；不得把描述性剂量点或反平衡判据当作预注册确认。
