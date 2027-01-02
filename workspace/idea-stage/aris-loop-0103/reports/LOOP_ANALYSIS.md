# ARIS Phase-4 LOOP ANALYSIS (NON_CLAIM / DIAGNOSTIC_ONLY)

- Reviewer: hy4 / hunyuan — SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE; no self-approval.
- 全部为有限域合成协议下的预注册诊断，门槛未放宽、claim 未升级。

## Arm G：init 阶段 FOIL 抑制的 OOD 效应（全新前沿-4 种子）
{
  "ood_S_delta": {
    "n": 8,
    "mean_pp": -2.082,
    "sd_pp": 30.128,
    "ci95_pp": [
      -27.271,
      23.106
    ],
    "t_one_sided_p": 0.574723,
    "sign_positive": "2/8",
    "sign_exact_p": 0.964844,
    "permutation_one_sided_p": 0.625,
    "permutation_p_H0_delta_le_margin": 0.960938,
    "by_seed": {
      "3907": -33.33,
      "4001": 0.0,
      "4111": 0.0,
      "4201": 0.0,
      "4309": 16.67,
      "4409": 0.0,
      "4513": -50.0,
      "4603": 50.0
    }
  },
  "hidden_S_delta_guard": {
    "n": 8,
    "mean_pp": -2.083,
    "sd_pp": 24.296,
    "ci95_pp": [
      -22.394,
      18.229
    ],
    "t_one_sided_p": 0.592305,
    "sign_positive": "4/8",
    "sign_exact_p": 0.636719,
    "permutation_one_sided_p": 0.601562,
    "permutation_p_H0_delta_le_margin": 1.0,
    "by_seed": {
      "3907": 16.67,
      "4001": -16.66,
      "4111": 16.67,
      "4201": 0.0,
      "4309": -16.67,
      "4409": 16.67,
      "4513": 16.66,
      "4603": -50.0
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
      "3907": 0.0,
      "4001": 0.0,
      "4111": 0.0,
      "4201": 0.0,
      "4309": 0.0,
      "4409": 0.0,
      "4513": 0.0,
      "4603": 0.0
    }
  },
  "shuffled_control_ood_S_delta": {
    "n": 8,
    "mean_pp": -20.833,
    "sd_pp": 34.212,
    "ci95_pp": [
      -49.435,
      7.77
    ],
    "t_one_sided_p": 0.935655,
    "sign_positive": "1/8",
    "sign_exact_p": 0.996094,
    "permutation_one_sided_p": 0.96875,
    "permutation_p_H0_delta_le_margin": 0.996094,
    "by_seed": {
      "3907": 0.0,
      "4001": -66.66,
      "4111": 0.0,
      "4201": 0.0,
      "4309": -33.33,
      "4409": -50.0,
      "4513": -50.0,
      "4603": 33.33
    }
  },
  "prereg_thresholds": "mean dOOD>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 & dHidden>=-10pp & shuffled control fails (1)+(3)",
  "criteria": {
    "1_3_ood_perm": false,
    "4_hidden_non_inferior": true,
    "5_shuffled_excluded": true
  },
  "prereg_diagnostic_pass": false,
  "outcome": "NOT_CONFIRMED",
  "hypothesis_origin": "Phase-3 descriptive post-hoc OOD observation; newly preregistered here"
}

## Arm H：edit 阶段 held-out 表面（HPQ）旧核抑制
{
  "hidden_S_delta": {
    "n": 8,
    "mean_pp": -35.418,
    "sd_pp": 22.603,
    "ci95_pp": [
      -54.314,
      -16.521
    ],
    "t_one_sided_p": 0.998481,
    "sign_positive": "0/8",
    "sign_exact_p": 1.0,
    "permutation_one_sided_p": 1.0,
    "permutation_p_H0_delta_le_margin": 1.0,
    "by_seed": {
      "601": -50.0,
      "701": -50.0,
      "809": -50.0,
      "907": -66.67,
      "1009": -16.67,
      "1103": 0.0,
      "1201": -16.67,
      "1307": -33.33
    }
  },
  "mia_auroc_reduction": {
    "n": 8,
    "mean_pp": 0.872,
    "sd_pp": 0.182,
    "ci95_pp": [
      0.719,
      1.024
    ],
    "t_one_sided_p": 1e-06,
    "sign_positive": "8/8",
    "sign_exact_p": 0.003906,
    "permutation_one_sided_p": 0.003906,
    "permutation_p_H0_delta_le_margin": 1.0,
    "by_seed": {
      "601": 1.0,
      "701": 1.0,
      "809": 0.9444,
      "907": 0.7778,
      "1009": 0.75,
      "1103": 1.0,
      "1201": 1.0,
      "1307": 0.5
    }
  },
  "ood_S_delta": {
    "n": 8,
    "mean_pp": -16.668,
    "sd_pp": 17.817,
    "ci95_pp": [
      -31.563,
      -1.772
    ],
    "t_one_sided_p": 0.983432,
    "sign_positive": "0/8",
    "sign_exact_p": 1.0,
    "permutation_one_sided_p": 1.0,
    "permutation_p_H0_delta_le_margin": 1.0,
    "by_seed": {
      "601": 0.0,
      "701": -16.67,
      "809": -33.33,
      "907": -16.67,
      "1009": -16.67,
      "1103": 0.0,
      "1201": -50.0,
      "1307": 0.0
    }
  },
  "shuffled_control_hidden_S_delta": {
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
  "prereg_thresholds": "mean dHidden>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 & MIA AUROC decreases & OOD>=-10pp & shuffled control fails (1)+(3)",
  "criteria": {
    "1_3_hidden_perm": false,
    "4_mia_decrease": true,
    "5_ood_not_degraded": false,
    "6_shuffled_excluded": true
  },
  "prereg_diagnostic_pass": false,
  "outcome": "NOT_CONFIRMED_NEGATIVE_BOUNDARY"
}

## 完整性核查
{
  "G_3B_lamF0.0_frontier4": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "G_3B_lamF0.5_frontier4": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "G_3B_lamF0.5_shuffled_frontier4": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "H_3B_lamH0.5_real": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  },
  "H_3B_lamH0.5_shuffled": {
    "n_rows": 8,
    "hash_chain_ok": true,
    "builder_sha256_recompute_ok": true
  }
}

## 未完成格
[]
