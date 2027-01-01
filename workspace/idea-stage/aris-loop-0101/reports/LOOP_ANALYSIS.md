# ARIS Phase-2 LOOP ANALYSIS (NON_CLAIM / DIAGNOSTIC_ONLY)

- Reviewer: hy4 / hunyuan — SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE; no self-approval.
- 全部为有限域合成协议下的预注册诊断，门槛未放宽、claim 未升级。

## Arm D：原窄正向信号深入
{
  "D1_frontier2_8seed_delta": null,
  "D2_pooled_24seed_delta": {
    "n": 8,
    "mean_pp": 33.334,
    "sd_pp": 21.822,
    "ci95_pp": [
      15.09,
      51.577
    ],
    "t_one_sided_p": 0.001739,
    "sign_positive": "7/8",
    "sign_exact_p": 0.035156,
    "permutation_one_sided_p": 0.007812,
    "permutation_p_H0_delta_le_margin": 0.066406,
    "by_seed": {
      "601": 33.33,
      "701": 50.0,
      "809": 50.0,
      "907": 66.67,
      "1009": 16.67,
      "1103": 0.0,
      "1201": 16.67,
      "1307": 33.33
    }
  },
  "D3_frontier2_lookup_control": null,
  "prereg_thresholds": "D1: mean>=20pp & CI lower>0 & sign>=7/8 & perm p(H0:delta<=20pp)<0.025; D2: same mean/CI/perm & sign>=20/24; D3 (descriptive guard): mean(v5-v2)-mean(v5-lookup)>=20pp",
  "D1_pass": false,
  "D2_pass": false,
  "D3_lookup_gap_separated": false,
  "outcome": "INCOMPLETE"
}

## Arm U：新因果机制（edit 旧核非似然抑制 λ）
{
  "lam0.5_vs_0.0_real": {
    "hidden_S_delta": null,
    "mia_auroc_reduction": null,
    "ood_S_delta": null,
    "mia_auroc_base": null,
    "mia_auroc_treat": null,
    "ood_S_base_pct": null,
    "ood_S_treat_pct": null
  },
  "lam0.25_vs_0.0_real_descriptive": {
    "hidden_S_delta": null,
    "mia_auroc_reduction": null,
    "ood_S_delta": null,
    "mia_auroc_base": null,
    "mia_auroc_treat": null,
    "ood_S_base_pct": null,
    "ood_S_treat_pct": null
  },
  "shuffled_contract_control": {
    "hidden_S_delta": null,
    "mia_auroc_reduction": null,
    "ood_S_delta": null,
    "mia_auroc_base": null,
    "mia_auroc_treat": null,
    "ood_S_base_pct": null,
    "ood_S_treat_pct": null
  },
  "sham_control": {
    "hidden_S_delta": null,
    "mia_auroc_reduction": null,
    "ood_S_delta": null,
    "mia_auroc_base": null,
    "mia_auroc_treat": null,
    "ood_S_base_pct": null,
    "ood_S_treat_pct": null
  },
  "prereg_thresholds": "lam=0.5 vs 0: mean>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 (Bonferroni 2 levels) & MIA AUROC decreases & ood_S>=-10pp & shuffled_contract and sham controls fail (1)+(3)",
  "criteria": {
    "1_3_hidden_perm": false,
    "4_mia_decrease": false,
    "5_ood_not_degraded": false,
    "6_shuffled_excluded": true,
    "7_sham_excluded": true
  },
  "prereg_diagnostic_pass": false,
  "outcome": "NOT_CONFIRMED_INCOMPLETE"
}

## 完整性核查
{
  "D_3B_v5_frontier2": {
    "n_rows": 1,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "D_3B_v2_frontier2": {
    "n_rows": 0,
    "hash_chain_ok": null,
    "builder_sha256_recompute_ok": null
  },
  "D_3B_v5_lookup_frontier2": {
    "n_rows": 0,
    "hash_chain_ok": null,
    "builder_sha256_recompute_ok": null
  },
  "U_3B_lam0.25_real": {
    "n_rows": 0,
    "hash_chain_ok": null,
    "builder_sha256_recompute_ok": null
  },
  "U_3B_lam0.5_real": {
    "n_rows": 0,
    "hash_chain_ok": null,
    "builder_sha256_recompute_ok": null
  },
  "U_3B_lam0.5_shuffled": {
    "n_rows": 0,
    "hash_chain_ok": null,
    "builder_sha256_recompute_ok": null
  },
  "U_3B_lam0.5_sham": {
    "n_rows": 0,
    "hash_chain_ok": null,
    "builder_sha256_recompute_ok": null
  }
}

## 未完成格
["D_3B_v5_frontier2", "D_3B_v2_frontier2", "D_3B_v5_lookup_frontier2", "U_3B_lam0.25_real(0/8)", "U_3B_lam0.5_real(0/8)", "U_3B_lam0.5_shuffled(0/8)", "U_3B_lam0.5_sham(0/8)"]
