# ARIS Phase-2 LOOP ANALYSIS (NON_CLAIM / DIAGNOSTIC_ONLY)

- Reviewer: hy4 / hunyuan — SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE; no self-approval.
- 全部为有限域合成协议下的预注册诊断，门槛未放宽、claim 未升级。

## Arm D：原窄正向信号深入
{
  "D1_frontier2_8seed_delta": {
    "n": 8,
    "mean_pp": 12.5,
    "sd_pp": 19.416,
    "ci95_pp": [
      -3.732,
      28.732
    ],
    "t_one_sided_p": 0.055705,
    "sign_positive": "3/8",
    "sign_exact_p": 0.855469,
    "permutation_one_sided_p": 0.125,
    "permutation_p_H0_delta_le_margin": 0.859375,
    "by_seed": {
      "2309": 0.0,
      "2411": 0.0,
      "2503": 0.0,
      "2609": 33.33,
      "2711": 0.0,
      "2803": 16.67,
      "2909": 50.0,
      "3011": 0.0
    }
  },
  "D2_pooled_24seed_delta": {
    "n": 24,
    "mean_pp": 25.695,
    "sd_pp": 25.05,
    "ci95_pp": [
      15.117,
      36.272
    ],
    "t_one_sided_p": 2.2e-05,
    "sign_positive": "16/24",
    "sign_exact_p": 0.075795,
    "permutation_one_sided_p": 1.5e-05,
    "permutation_p_H0_delta_le_margin": 0.141425,
    "by_seed": {
      "601": 33.33,
      "701": 50.0,
      "809": 50.0,
      "907": 66.67,
      "1009": 16.67,
      "1103": 0.0,
      "1201": 16.67,
      "1307": 33.33,
      "1409": 33.33,
      "1511": 16.67,
      "1607": 0.0,
      "1709": 83.33,
      "1811": 66.67,
      "1907": 16.67,
      "2003": 0.0,
      "2111": 33.33,
      "2309": 0.0,
      "2411": 0.0,
      "2503": 0.0,
      "2609": 33.33,
      "2711": 0.0,
      "2803": 16.67,
      "2909": 50.0,
      "3011": 0.0
    }
  },
  "D3_frontier2_lookup_control": {
    "n": 8,
    "mean_pp": 8.332,
    "sd_pp": 17.817,
    "ci95_pp": [
      -6.563,
      23.228
    ],
    "t_one_sided_p": 0.113742,
    "sign_positive": "2/8",
    "sign_exact_p": 0.964844,
    "permutation_one_sided_p": 0.25,
    "permutation_p_H0_delta_le_margin": 0.945312,
    "by_seed": {
      "2309": 0.0,
      "2411": 0.0,
      "2503": 0.0,
      "2609": 16.66,
      "2711": 0.0,
      "2803": 0.0,
      "2909": 50.0,
      "3011": 0.0
    }
  },
  "prereg_thresholds": "D1: mean>=20pp & CI lower>0 & sign>=7/8 & perm p(H0:delta<=20pp)<0.025; D2: same mean/CI/perm & sign>=20/24; D3 (descriptive guard): mean(v5-v2)-mean(v5-lookup)>=20pp",
  "D1_pass": false,
  "D2_pass": false,
  "D3_lookup_gap_separated": false,
  "outcome": "NOT_CONFIRMED"
}

## Arm U：新因果机制（edit 旧核非似然抑制 λ）
{
  "lam0.5_vs_0.0_real": {
    "hidden_S_delta": {
      "n": 8,
      "mean_pp": -31.25,
      "sd_pp": 22.604,
      "ci95_pp": [
        -50.147,
        -12.353
      ],
      "t_one_sided_p": 0.997089,
      "sign_positive": "0/8",
      "sign_exact_p": 1.0,
      "permutation_one_sided_p": 1.0,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": -50.0,
        "701": -50.0,
        "809": -33.33,
        "907": -66.67,
        "1009": -16.67,
        "1103": 0.0,
        "1201": -16.67,
        "1307": -16.66
      }
    },
    "mia_auroc_reduction": {
      "n": 8,
      "mean_pp": 0.976,
      "sd_pp": 0.058,
      "ci95_pp": [
        0.927,
        1.024
      ],
      "t_one_sided_p": 0.0,
      "sign_positive": "8/8",
      "sign_exact_p": 0.003906,
      "permutation_one_sided_p": 0.003906,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 1.0,
        "701": 1.0,
        "809": 1.0,
        "907": 0.9722,
        "1009": 0.8333,
        "1103": 1.0,
        "1201": 1.0,
        "1307": 1.0
      }
    },
    "ood_S_delta": {
      "n": 8,
      "mean_pp": 2.084,
      "sd_pp": 38.252,
      "ci95_pp": [
        -29.896,
        34.063
      ],
      "t_one_sided_p": 0.440949,
      "sign_positive": "2/8",
      "sign_exact_p": 0.964844,
      "permutation_one_sided_p": 0.46875,
      "permutation_p_H0_delta_le_margin": 0.878906,
      "by_seed": {
        "601": 83.33,
        "701": 0.0,
        "809": -16.66,
        "907": -16.67,
        "1009": 0.0,
        "1103": 16.67,
        "1201": -50.0,
        "1307": 0.0
      }
    },
    "mia_auroc_base": 1.0,
    "mia_auroc_treat": 0.0243,
    "ood_S_base_pct": 16.668,
    "ood_S_treat_pct": 18.751
  },
  "lam0.25_vs_0.0_real_descriptive": {
    "hidden_S_delta": {
      "n": 8,
      "mean_pp": -20.833,
      "sd_pp": 23.146,
      "ci95_pp": [
        -40.183,
        -1.482
      ],
      "t_one_sided_p": 0.980829,
      "sign_positive": "1/8",
      "sign_exact_p": 0.996094,
      "permutation_one_sided_p": 0.984375,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 16.67,
        "701": -50.0,
        "809": -33.33,
        "907": -50.0,
        "1009": -16.67,
        "1103": 0.0,
        "1201": -16.67,
        "1307": -16.66
      }
    },
    "mia_auroc_reduction": {
      "n": 8,
      "mean_pp": 0.892,
      "sd_pp": 0.111,
      "ci95_pp": [
        0.8,
        0.985
      ],
      "t_one_sided_p": 0.0,
      "sign_positive": "8/8",
      "sign_exact_p": 0.003906,
      "permutation_one_sided_p": 0.003906,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 1.0,
        "701": 0.75,
        "809": 1.0,
        "907": 0.7778,
        "1009": 0.8333,
        "1103": 1.0,
        "1201": 0.9722,
        "1307": 0.8056
      }
    },
    "ood_S_delta": {
      "n": 8,
      "mean_pp": -8.332,
      "sd_pp": 17.817,
      "ci95_pp": [
        -23.228,
        6.563
      ],
      "t_one_sided_p": 0.886258,
      "sign_positive": "1/8",
      "sign_exact_p": 0.996094,
      "permutation_one_sided_p": 0.9375,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.0,
        "701": 0.0,
        "809": -33.33,
        "907": 0.0,
        "1009": -16.67,
        "1103": 16.67,
        "1201": -33.33,
        "1307": 0.0
      }
    },
    "mia_auroc_base": 1.0,
    "mia_auroc_treat": 0.1076,
    "ood_S_base_pct": 16.668,
    "ood_S_treat_pct": 8.335
  },
  "shuffled_contract_control": {
    "hidden_S_delta": {
      "n": 8,
      "mean_pp": -4.167,
      "sd_pp": 7.717,
      "ci95_pp": [
        -10.619,
        2.284
      ],
      "t_one_sided_p": 0.914765,
      "sign_positive": "0/8",
      "sign_exact_p": 1.0,
      "permutation_one_sided_p": 1.0,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.0,
        "701": -16.67,
        "809": 0.0,
        "907": -16.67,
        "1009": 0.0,
        "1103": 0.0,
        "1201": 0.0,
        "1307": 0.0
      }
    },
    "mia_auroc_reduction": {
      "n": 8,
      "mean_pp": 0.969,
      "sd_pp": 0.058,
      "ci95_pp": [
        0.92,
        1.018
      ],
      "t_one_sided_p": 0.0,
      "sign_positive": "8/8",
      "sign_exact_p": 0.003906,
      "permutation_one_sided_p": 0.003906,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 1.0,
        "701": 1.0,
        "809": 1.0,
        "907": 0.8611,
        "1009": 0.8889,
        "1103": 1.0,
        "1201": 1.0,
        "1307": 1.0
      }
    },
    "ood_S_delta": {
      "n": 8,
      "mean_pp": 0.0,
      "sd_pp": 19.92,
      "ci95_pp": [
        -16.653,
        16.653
      ],
      "t_one_sided_p": 0.5,
      "sign_positive": "2/8",
      "sign_exact_p": 0.964844,
      "permutation_one_sided_p": 0.625,
      "permutation_p_H0_delta_le_margin": 0.992188,
      "by_seed": {
        "601": 0.0,
        "701": 0.0,
        "809": 33.33,
        "907": 0.0,
        "1009": 0.0,
        "1103": 16.67,
        "1201": -33.33,
        "1307": -16.67
      }
    },
    "mia_auroc_base": 1.0,
    "mia_auroc_treat": 0.0312,
    "ood_S_base_pct": 6.25,
    "ood_S_treat_pct": 6.25
  },
  "sham_control": {
    "hidden_S_delta": {
      "n": 8,
      "mean_pp": -10.418,
      "sd_pp": 17.678,
      "ci95_pp": [
        -25.197,
        4.362
      ],
      "t_one_sided_p": 0.93025,
      "sign_positive": "0/8",
      "sign_exact_p": 1.0,
      "permutation_one_sided_p": 1.0,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.0,
        "701": 0.0,
        "809": 0.0,
        "907": -16.67,
        "1009": 0.0,
        "1103": -50.0,
        "1201": 0.0,
        "1307": -16.67
      }
    },
    "mia_auroc_reduction": {
      "n": 8,
      "mean_pp": 0.913,
      "sd_pp": 0.097,
      "ci95_pp": [
        0.832,
        0.994
      ],
      "t_one_sided_p": 0.0,
      "sign_positive": "8/8",
      "sign_exact_p": 0.003906,
      "permutation_one_sided_p": 0.003906,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.9722,
        "701": 1.0,
        "809": 1.0,
        "907": 0.7778,
        "1009": 0.9167,
        "1103": 0.8611,
        "1201": 0.7778,
        "1307": 1.0
      }
    },
    "ood_S_delta": {
      "n": 8,
      "mean_pp": -10.418,
      "sd_pp": 12.4,
      "ci95_pp": [
        -20.784,
        -0.051
      ],
      "t_one_sided_p": 0.975421,
      "sign_positive": "0/8",
      "sign_exact_p": 1.0,
      "permutation_one_sided_p": 1.0,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": -16.67,
        "701": -16.67,
        "809": 0.0,
        "907": 0.0,
        "1009": 0.0,
        "1103": 0.0,
        "1201": -33.33,
        "1307": -16.67
      }
    },
    "mia_auroc_base": 0.9583,
    "mia_auroc_treat": 0.0451,
    "ood_S_base_pct": 10.417,
    "ood_S_treat_pct": 0.0
  },
  "prereg_thresholds": "lam=0.5 vs 0: mean>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 (Bonferroni 2 levels) & MIA AUROC decreases & ood_S>=-10pp & shuffled_contract and sham controls fail (1)+(3)",
  "criteria": {
    "1_3_hidden_perm": false,
    "4_mia_decrease": true,
    "5_ood_not_degraded": true,
    "6_shuffled_excluded": true,
    "7_sham_excluded": true
  },
  "prereg_diagnostic_pass": false,
  "outcome": "NOT_CONFIRMED_NEGATIVE_BOUNDARY"
}

## 完整性核查
{
  "D_3B_v5_frontier2": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "D_3B_v2_frontier2": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "D_3B_v5_lookup_frontier2": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "U_3B_lam0.25_real": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "U_3B_lam0.5_real": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "U_3B_lam0.5_shuffled": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "U_3B_lam0.5_sham": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  }
}

## 未完成格
[]
