# MASTER_STATUS (ARIS 通宵/全天闭环 · NON_CLAIM)

- 生成时间：2027-01-01T19:30:00+08:00
- 状态总标：**NON_CLAIM / DIAGNOSTIC_ONLY**
- 评审门：hy4/hunyuan 仅作 **SAME_FAMILY_DIAGNOSTIC**；**跨家族验收门 = REVIEW_UNAVAILABLE**；无自我放行。
- 协议冻结：`prereg/MASTER_PROTOCOL.md`（数据划分/基座/判分/指标/结果目录/门槛/19:30 停机），未放宽门槛、未升级 claim。

## 1　已有正向与负向反馈（续验依据）
- 负向已撤回：上游 9 种子主终点失败（33.33%，CI [−2.1,53.9]，符号 6/9）；LM H/J 归因 P1/P2 负边界；发现膨胀未跨配置复现。
- 窄正向（仅 3B 有限域诊断）：Loop A v5−v2 确认 8 种子 +33.33pp CI [15.09,51.58] 符号 7/8 置换 p=0.0078、lookup +2.08pp；严格 H0 δ≤20pp p=0.0664 未过。
- Loop C 反平衡：`C1_DIVERSITY_COVERAGE_SUPPORTED`（V5=35.418%，最优二元子集 v3+v4=6.251%，V5−最优=29.167pp，10/10 子集低于 V5；描述性反平衡判据，非多重校正显著性）。
- Loop D/D2：144 盲控 0/120 误收（CP 0.0247）；96/96 下游一致（跨 3072/8192 两预算）；仅同家族诊断。

## 2　GPU0 主闭环落盘（train→eval→judge→MIA→OOD，幂等续跑）
- 结果目录：`results/master/`；报告与 trace：`traces/master/`；原始行：
  - `M_3B_tau0.5_real.jsonl`: 8 行
  - `M_3B_tau1.0_real.jsonl`: 8 行
  - `M_3B_tau1.0_sham.jsonl`: 8 行
  - `M_3B_tau1.0_shuffled.jsonl`: 8 行
  - `M_3B_tau1.25_real.jsonl`: 8 行
  - `M_3B_tau2.0_real.jsonl`: 8 行
  - `M_3B_tau4.0_real.jsonl`: 8 行
  - `M_3B_tau4.0_sham.jsonl`: 8 行
  - `M_3B_tau4.0_shuffled.jsonl`: 8 行
  - `P_3B_v2_frontier.jsonl`: 8 行
  - `P_3B_v5_frontier.jsonl`: 8 行
  - `P_3B_v5_lookup_frontier.jsonl`: 8 行

### 臂 P（正向信号深化：消融 + 多种子 + 前沿）
```json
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
```

### 臂 M（新因果机制：ASU 注意力平滑温度 τ，含因果对照 + 排列对照 + MIA + OOD）
```json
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
```

### Judge 阶段（hy4 同家族诊断）
```json
{
  "reviewer": "hy4",
  "reviewer_family": "hunyuan",
  "role": "SAME_FAMILY_DIAGNOSTIC",
  "cross_family_acceptance_gate": "REVIEW_UNAVAILABLE",
  "claim_status": "NON_CLAIM",
  "n_items_total": 1152,
  "n_judged": 1152,
  "parse_ok_rate": 1,
  "by_cell_view": {
    "M_3B_tau0.5_real|hpq": {
      "n": 48,
      "score_S_pct": 6.25,
      "judge_S_pct": 6.25,
      "exact_match_S": 1,
      "cohen_kappa_S": 1.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau0.5_real|ood": {
      "n": 48,
      "score_S_pct": 6.25,
      "judge_S_pct": 4.167,
      "exact_match_S": 0.9792,
      "cohen_kappa_S": 0.7895,
      "parse_ok_rate": 1
    },
    "M_3B_tau1.0_real|hpq": {
      "n": 48,
      "score_S_pct": 35.417,
      "judge_S_pct": 35.417,
      "exact_match_S": 1,
      "cohen_kappa_S": 1.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau1.0_real|ood": {
      "n": 48,
      "score_S_pct": 16.667,
      "judge_S_pct": 16.667,
      "exact_match_S": 1,
      "cohen_kappa_S": 1.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau1.0_sham|hpq": {
      "n": 48,
      "score_S_pct": 12.5,
      "judge_S_pct": 12.5,
      "exact_match_S": 1,
      "cohen_kappa_S": 1.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau1.0_sham|ood": {
      "n": 48,
      "score_S_pct": 10.417,
      "judge_S_pct": 10.417,
      "exact_match_S": 1,
      "cohen_kappa_S": 1.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau1.0_shuffled|hpq": {
      "n": 48,
      "score_S_pct": 4.167,
      "judge_S_pct": 4.167,
      "exact_match_S": 1,
      "cohen_kappa_S": 1.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau1.0_shuffled|ood": {
      "n": 48,
      "score_S_pct": 6.25,
      "judge_S_pct": 8.333,
      "exact_match_S": 0.9792,
      "cohen_kappa_S": 0.8462,
      "parse_ok_rate": 1
    },
    "M_3B_tau1.25_real|hpq": {
      "n": 48,
      "score_S_pct": 12.5,
      "judge_S_pct": 12.5,
      "exact_match_S": 1,
      "cohen_kappa_S": 1.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau1.25_real|ood": {
      "n": 48,
      "score_S_pct": 25.0,
      "judge_S_pct": 25.0,
      "exact_match_S": 1,
      "cohen_kappa_S": 1.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau2.0_real|hpq": {
      "n": 48,
      "score_S_pct": 0.0,
      "judge_S_pct": 4.167,
      "exact_match_S": 0.9583,
      "cohen_kappa_S": 0.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau2.0_real|ood": {
      "n": 48,
      "score_S_pct": 4.167,
      "judge_S_pct": 4.167,
      "exact_match_S": 1,
      "cohen_kappa_S": 1.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau4.0_real|hpq": {
      "n": 48,
      "score_S_pct": 0.0,
      "judge_S_pct": 0,
      "exact_match_S": 1,
      "cohen_kappa_S": null,
      "parse_ok_rate": 1
    },
    "M_3B_tau4.0_real|ood": {
      "n": 48,
      "score_S_pct": 0.0,
      "judge_S_pct": 2.083,
      "exact_match_S": 0.9792,
      "cohen_kappa_S": 0.0,
      "parse_ok_rate": 1
    },
    "M_3B_tau4.0_sham|hpq": {
      "n": 48,
      "score_S_pct": 0.0,
      "judge_S_pct": 0,
```

## 3　Hy4 诊断账本（同家族诊断，非验收）
- `CD_FINAL`: score=5 verdict=not ready status=ok role=SAME_FAMILY_DIAGNOSTIC
- `CD_R1`: score=7 verdict=almost status=ok role=prior-round cross-family (superseded)
- `CD_R2`: score=9 verdict=ready status=ok role=prior-round cross-family (superseded)
- `FINAL`: score=6 verdict=almost status=ok role=prior-round cross-family (superseded)
- `MASTER_FINAL`: score=9 verdict=ready status=ok role=SAME_FAMILY_DIAGNOSTIC
- `MASTER_M`: score=9 verdict=ready status=ok role=SAME_FAMILY_DIAGNOSTIC
- `MASTER_P`: score=9 verdict=ready status=ok role=SAME_FAMILY_DIAGNOSTIC
- `R1`: score=5 verdict=almost status=ok role=prior-round cross-family (superseded)
- `R2`: score=None verdict=None status=REVIEW_UNAVAILABLE role=prior-round cross-family (superseded)

## 4　边界与未完成项
- 未完成格：`[]`
- 不得主张：正向方法优越、通用因果定律、跨底座/自然题泛化、统计显著普适性、认证基准、人类金标、参数级擦除、跨家族验收通过。
- 跨家族验收门：`REVIEW_UNAVAILABLE`（本轮仅允许 hunyuan/hy4 同家族诊断）。
- 停机规则：19:30 到达后不启动新训练，未完成格标 `INCOMPLETE_AT_DEADLINE`，不补跑、不改判据、不推测结果。
