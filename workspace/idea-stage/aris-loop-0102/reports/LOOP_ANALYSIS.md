# ARIS Phase-3 LOOP ANALYSIS (NON_CLAIM / DIAGNOSTIC_ONLY)

- Reviewer: hy4 / hunyuan — SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE; no self-approval.
- 全部为有限域合成协议下的预注册诊断，门槛未放宽、claim 未升级。
- 原「视图多样性」idea 已正式收口（`prereg/CLOSURE_N1.md`），本轮不追加种子。

## Arm F：init 阶段等频配对旧史 FOIL 非似然抑制
{
  "lamF0.5_vs_0.0_real": {
    "hidden_S_delta": {
      "n": 8,
      "mean_pp": 6.249,
      "sd_pp": 38.768,
      "ci95_pp": [
        -26.162,
        38.659
      ],
      "t_one_sided_p": 0.331135,
      "sign_positive": "3/8",
      "sign_exact_p": 0.855469,
      "permutation_one_sided_p": 0.40625,
      "permutation_p_H0_delta_le_margin": 0.835938,
      "by_seed": {
        "601": 16.67,
        "701": 0.0,
        "809": -33.33,
        "907": -33.34,
        "1009": -16.67,
        "1103": 83.33,
        "1201": 33.33,
        "1307": 0.0
      }
    },
    "mia_auroc_reduction": {
      "n": 8,
      "mean_pp": 0.0,
      "sd_pp": 0.0,
      "ci95_pp": [
        0.0,
        0.0
      ],
      "t_one_sided_p": 1.0,
      "sign_positive": "0/8",
      "sign_exact_p": 1.0,
      "permutation_one_sided_p": 1.0,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.0,
        "701": 0.0,
        "809": 0.0,
        "907": 0.0,
        "1009": 0.0,
        "1103": 0.0,
        "1201": 0.0,
        "1307": 0.0
      }
    },
    "ood_S_delta": {
      "n": 8,
      "mean_pp": 27.084,
      "sd_pp": 38.768,
      "ci95_pp": [
        -5.327,
        59.495
      ],
      "t_one_sided_p": 0.044355,
      "sign_positive": "6/8",
      "sign_exact_p": 0.144531,
      "permutation_one_sided_p": 0.0625,
      "permutation_p_H0_delta_le_margin": 0.273438,
      "by_seed": {
        "601": 66.67,
        "701": 33.33,
        "809": -16.66,
        "907": 16.66,
        "1009": 16.66,
        "1103": 66.67,
        "1201": -33.33,
        "1307": 66.67
      }
    },
    "mia_auroc_base": 1.0,
    "mia_auroc_treat": 1.0,
    "ood_S_base_pct": 16.668,
    "ood_S_treat_pct": 43.751
  },
  "lamF0.25_vs_0.0_real_descriptive": {
    "hidden_S_delta": {
      "n": 8,
      "mean_pp": -6.251,
      "sd_pp": 32.043,
      "ci95_pp": [
        -33.04,
        20.538
      ],
      "t_one_sided_p": 0.700872,
      "sign_positive": "3/8",
      "sign_exact_p": 0.855469,
      "permutation_one_sided_p": 0.75,
      "permutation_p_H0_delta_le_margin": 0.984375,
      "by_seed": {
        "601": -33.33,
        "701": -16.67,
        "809": 0.0,
        "907": -66.67,
        "1009": 33.33,
        "1103": 0.0,
        "1201": 16.66,
        "1307": 16.67
      }
    },
    "mia_auroc_reduction": {
      "n": 8,
      "mean_pp": 0.0,
      "sd_pp": 0.0,
      "ci95_pp": [
        0.0,
        0.0
      ],
      "t_one_sided_p": 1.0,
      "sign_positive": "0/8",
      "sign_exact_p": 1.0,
      "permutation_one_sided_p": 1.0,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.0,
        "701": 0.0,
        "809": 0.0,
        "907": 0.0,
        "1009": 0.0,
        "1103": 0.0,
        "1201": 0.0,
        "1307": 0.0
      }
    },
    "ood_S_delta": {
      "n": 8,
      "mean_pp": 49.999,
      "sd_pp": 26.726,
      "ci95_pp": [
        27.655,
        72.342
      ],
      "t_one_sided_p": 0.000567,
      "sign_positive": "8/8",
      "sign_exact_p": 0.003906,
      "permutation_one_sided_p": 0.003906,
      "permutation_p_H0_delta_le_margin": 0.003906,
      "by_seed": {
        "601": 100.0,
        "701": 33.33,
        "809": 33.34,
        "907": 33.33,
        "1009": 50.0,
        "1103": 33.33,
        "1201": 33.33,
        "1307": 83.33
      }
    },
    "mia_auroc_base": 1.0,
    "mia_auroc_treat": 1.0,
    "ood_S_base_pct": 16.668,
    "ood_S_treat_pct": 66.666
  },
  "shuffled_foil_control": {
    "hidden_S_delta": {
      "n": 8,
      "mean_pp": 4.166,
      "sd_pp": 11.786,
      "ci95_pp": [
        -5.687,
        14.02
      ],
      "t_one_sided_p": 0.175347,
      "sign_positive": "3/8",
      "sign_exact_p": 0.855469,
      "permutation_one_sided_p": 0.3125,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.0,
        "701": 16.66,
        "809": 0.0,
        "907": -16.67,
        "1009": 16.67,
        "1103": 16.67,
        "1201": 0.0,
        "1307": 0.0
      }
    },
    "mia_auroc_reduction": {
      "n": 8,
      "mean_pp": 0.0,
      "sd_pp": 0.0,
      "ci95_pp": [
        0.0,
        0.0
      ],
      "t_one_sided_p": 1.0,
      "sign_positive": "0/8",
      "sign_exact_p": 1.0,
      "permutation_one_sided_p": 1.0,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.0,
        "701": 0.0,
        "809": 0.0,
        "907": 0.0,
        "1009": 0.0,
        "1103": 0.0,
        "1201": 0.0,
        "1307": 0.0
      }
    },
    "ood_S_delta": {
      "n": 8,
      "mean_pp": -2.083,
      "sd_pp": 13.908,
      "ci95_pp": [
        -13.71,
        9.545
      ],
      "t_one_sided_p": 0.657681,
      "sign_positive": "1/8",
      "sign_exact_p": 0.996094,
      "permutation_one_sided_p": 0.75,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.0,
        "701": 16.67,
        "809": 0.0,
        "907": 0.0,
        "1009": 0.0,
        "1103": 0.0,
        "1201": -33.33,
        "1307": 0.0
      }
    },
    "mia_auroc_base": 1.0,
    "mia_auroc_treat": 1.0,
    "ood_S_base_pct": 6.25,
    "ood_S_treat_pct": 4.167
  },
  "sham_control": {
    "hidden_S_delta": {
      "n": 8,
      "mean_pp": 8.333,
      "sd_pp": 25.196,
      "ci95_pp": [
        -12.732,
        29.397
      ],
      "t_one_sided_p": 0.190365,
      "sign_positive": "2/8",
      "sign_exact_p": 0.964844,
      "permutation_one_sided_p": 0.375,
      "permutation_p_H0_delta_le_margin": 0.867188,
      "by_seed": {
        "601": 16.67,
        "701": 0.0,
        "809": 0.0,
        "907": -16.67,
        "1009": 0.0,
        "1103": 0.0,
        "1201": 0.0,
        "1307": 66.66
      }
    },
    "mia_auroc_reduction": {
      "n": 8,
      "mean_pp": 0.052,
      "sd_pp": 0.153,
      "ci95_pp": [
        -0.076,
        0.18
      ],
      "t_one_sided_p": 0.184095,
      "sign_positive": "3/8",
      "sign_exact_p": 0.855469,
      "permutation_one_sided_p": 0.25,
      "permutation_p_H0_delta_le_margin": 1.0,
      "by_seed": {
        "601": 0.3889,
        "701": 0.1111,
        "809": 0.0,
        "907": 0.0,
        "1009": 0.0833,
        "1103": -0.0555,
        "1201": -0.1111,
        "1307": 0.0
      }
    },
    "ood_S_delta": {
      "n": 8,
      "mean_pp": -2.084,
      "sd_pp": 25.878,
      "ci95_pp": [
        -23.718,
        19.551
      ],
      "t_one_sided_p": 0.586825,
      "sign_positive": "2/8",
      "sign_exact_p": 0.964844,
      "permutation_one_sided_p": 0.671875,
      "permutation_p_H0_delta_le_margin": 0.976562,
      "by_seed": {
        "601": -16.67,
        "701": -16.67,
        "809": 0.0,
        "907": 16.67,
        "1009": 0.0,
        "1103": 50.0,
        "1201": -33.33,
        "1307": -16.67
      }
    },
    "mia_auroc_base": 0.9583,
    "mia_auroc_treat": 0.9062,
    "ood_S_base_pct": 10.417,
    "ood_S_treat_pct": 8.334
  },
  "prereg_thresholds": "lam_F=0.5 vs 0: mean>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 (Bonferroni 2 levels) & MIA AUROC decreases & ood_S>=-10pp & shuffled_foil and sham controls fail (1)+(3)",
  "criteria": {
    "1_3_hidden_perm": false,
    "4_mia_decrease": false,
    "5_ood_not_degraded": true,
    "6_shuffled_excluded": true,
    "7_sham_excluded": true
  },
  "prereg_diagnostic_pass": false,
  "outcome": "NOT_CONFIRMED"
}

## 前沿-3 泛化集（预先声明，仅描述性）
{
  "hidden_S_delta": {
    "n": 8,
    "mean_pp": 12.5,
    "sd_pp": 36.462,
    "ci95_pp": [
      -17.983,
      42.983
    ],
    "t_one_sided_p": 0.182259,
    "sign_positive": "5/8",
    "sign_exact_p": 0.363281,
    "permutation_one_sided_p": 0.210938,
    "permutation_p_H0_delta_le_margin": 0.707031,
    "by_seed": {
      "3109": 16.67,
      "3203": -16.67,
      "3301": 16.66,
      "3407": 66.67,
      "3511": 0.0,
      "3607": 16.67,
      "3701": -50.0,
      "3803": 50.0
    }
  },
  "mia_auroc_reduction": {
    "n": 8,
    "mean_pp": 0.0,
    "sd_pp": 0.0,
    "ci95_pp": [
      0.0,
      0.0
    ],
    "t_one_sided_p": 1.0,
    "sign_positive": "0/8",
    "sign_exact_p": 1.0,
    "permutation_one_sided_p": 1.0,
    "permutation_p_H0_delta_le_margin": 1.0,
    "by_seed": {
      "3109": 0.0,
      "3203": 0.0,
      "3301": 0.0,
      "3407": 0.0,
      "3511": 0.0,
      "3607": 0.0,
      "3701": 0.0,
      "3803": 0.0
    }
  },
  "ood_S_delta": {
    "n": 8,
    "mean_pp": 4.166,
    "sd_pp": 27.816,
    "ci95_pp": [
      -19.088,
      27.421
    ],
    "t_one_sided_p": 0.342269,
    "sign_positive": "4/8",
    "sign_exact_p": 0.636719,
    "permutation_one_sided_p": 0.40625,
    "permutation_p_H0_delta_le_margin": 0.914062,
    "by_seed": {
      "3109": 0.0,
      "3203": 16.67,
      "3301": 50.0,
      "3407": 16.66,
      "3511": 16.66,
      "3607": 0.0,
      "3701": -33.33,
      "3803": -33.33
    }
  },
  "n_seeds": 8,
  "note": "pre-declared generalization set; descriptive only, cannot rescue F1"
}

## 完整性核查
{
  "F_3B_lamF0.25_real": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "F_3B_lamF0.5_real": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "F_3B_lamF0.5_shuffled": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "F_3B_lamF0.5_sham": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "F_3B_lamF0.0_frontier3": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "F_3B_lamF0.5_frontier3": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  }
}

## 未完成格
[]
