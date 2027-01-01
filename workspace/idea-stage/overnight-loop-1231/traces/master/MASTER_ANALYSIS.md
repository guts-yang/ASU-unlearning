# MASTER ANALYSIS (NON_CLAIM / DIAGNOSTIC_ONLY)

- Reviewer: hy4 / hunyuan — SAME_FAMILY_DIAGNOSTIC ONLY; cross-family acceptance gate = REVIEW_UNAVAILABLE; no self-approval.
- No claim upgrade: all results are finite-domain synthetic preregistered diagnostics.

## Arm P: 16-seed deepening
{
  "pooled_16seed_delta": {
    "n": 16,
    "mean_pp": 32.292,
    "sd_pp": 25.436,
    "ci95_pp": [
      18.738,
      45.846
    ],
    "t_one_sided_p": 6.8e-05,
    "sign_positive": "13/16",
    "sign_exact_p": 0.010635,
    "permutation_one_sided_p": 0.000122,
    "permutation_p_H0_delta_le_margin": 0.038269,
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
      "2111": 33.33
    }
  },
  "frontier_8seed_delta": {
    "n": 8,
    "mean_pp": 31.25,
    "sd_pp": 30.128,
    "ci95_pp": [
      6.062,
      56.438
    ],
    "t_one_sided_p": 0.010953,
    "sign_positive": "6/8",
    "sign_exact_p": 0.144531,
    "permutation_one_sided_p": 0.015625,
    "permutation_p_H0_delta_le_margin": 0.179688,
    "by_seed": {
      "1409": 33.33,
      "1511": 16.67,
      "1607": 0.0,
      "1709": 83.33,
      "1811": 66.67,
      "1907": 16.67,
      "2003": 0.0,
      "2111": 33.33
    }
  },
  "frontier_lookup_control": {
    "n": 8,
    "mean_pp": 25.0,
    "sd_pp": 35.633,
    "ci95_pp": [
      -4.79,
      54.79
    ],
    "t_one_sided_p": 0.043806,
    "sign_positive": "4/8",
    "sign_exact_p": 0.636719,
    "permutation_one_sided_p": 0.0625,
    "permutation_p_H0_delta_le_margin": 0.363281,
    "by_seed": {
      "1409": 33.33,
      "1511": -16.66,
      "1607": 0.0,
      "1709": 83.33,
      "1811": 66.67,
      "1907": 0.0,
      "2003": 0.0,
      "2111": 33.33
    }
  },
  "prereg_thresholds": "mean>=20pp & CI lower>0 & sign>=13/16 & perm p(H0:delta<=20pp)<0.025",
  "prereg_diagnostic_pass": false,
  "outcome": "NOT_CONFIRMED"
}

## Arm M: ASU attention-temperature causal mechanism
{
  "by_tau": {
    "tau2.0_vs_tau1": {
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
        "mean_pp": -12.5,
        "sd_pp": 11.784,
        "ci95_pp": [
          -22.352,
          -2.648
        ],
        "t_one_sided_p": 0.990031,
        "sign_positive": "0/8",
        "sign_exact_p": 1.0,
        "permutation_one_sided_p": 1.0,
        "permutation_p_H0_delta_le_margin": 1.0,
        "by_seed": {
          "601": 0.0,
          "701": -16.67,
          "809": -16.66,
          "907": -16.67,
          "1009": -16.67,
          "1103": 0.0,
          "1201": -33.33,
          "1307": 0.0
        }
      },
      "mia_auroc_tau1": 1.0,
      "mia_auroc_tau": 1.0,
      "ood_S_tau1_pct": 16.668,
      "ood_S_tau_pct": 4.167,
      "prereg_criterion_1_3": false
    },
    "tau4.0_vs_tau1": {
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
      "mia_auroc_tau1": 1.0,
      "mia_auroc_tau": 1.0,
      "ood_S_tau1_pct": 16.668,
      "ood_S_tau_pct": 0.0,
      "prereg_criterion_1_3": false
    }
  },
  "shuffled_contract_control": {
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
  "sham_control": {
    "n": 8,
    "mean_pp": -12.501,
    "sd_pp": 23.147,
    "ci95_pp": [
      -31.852,
      6.85
    ],
    "t_one_sided_p": 0.914773,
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
      "1103": -66.67,
      "1201": 0.0,
      "1307": -16.67
    }
  },
  "prereg_thresholds": "tau=4 vs tau=1: mean>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 (Bonferroni 2 tau) & MIA AUROC decreases & OOD_S >= -10pp & shuffled_contract negative control fails",
  "shuffled_control_excludes_format_smoothing": true,
  "prereg_diagnostic_pass": false,
  "outcome": "NOT_CONFIRMED_NEGATIVE_BOUNDARY",
  "anomaly_note": "tau2/tau4 hidden_S both hit floor 0/6 items on all 8 confirm seeds; identical -35.418pp deltas reflect a floor effect, not duplicated computation"
}

## Judge
{
  "reviewer": "hy4",
  "reviewer_family": "hunyuan",
  "role": "SAME_FAMILY_DIAGNOSTIC",
  "cross_family_acceptance_gate": "REVIEW_UNAVAILABLE",
  "n_judged": 960,
  "parse_ok_rate": 1
}

## Incomplete cells at analysis time
[]
