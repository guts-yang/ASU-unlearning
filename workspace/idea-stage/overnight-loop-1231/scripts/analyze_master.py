#!/usr/bin/env python3
"""MASTER preregistered analysis (NON_CLAIM). Reads results/master/*.jsonl only."""
import itertools
import json
import statistics as st
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
MRES = HERE.parent / 'results' / 'master'
TRES = HERE.parent / 'traces' / 'master'
LOOP_A = HERE.parent / 'results'
CONFIRM = [601, 701, 809, 907, 1009, 1103, 1201, 1307]
FRONTIER = [1409, 1511, 1607, 1709, 1811, 1907, 2003, 2111]


def load_rows(name):
    f = MRES / f'{name}.jsonl'
    if not f.exists():
        return []
    return [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines() if l.strip()]


def by_seed(rows, field='hidden_S'):
    return {r['seed']: r for r in rows}


def paired_stats(pairs, margin=20.0):
    """pairs: list of (seed, delta in pp)."""
    if not pairs:
        return None
    xs = np.array([v for _, v in pairs], float)
    n = len(xs)
    mean = float(xs.mean())
    sd = float(xs.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else 0.0
    ci = [mean - tcrit * se, mean + tcrit * se]
    p_t = float(stats.t.sf(mean / se, n - 1)) if se > 0 else (0.0 if mean > 0 else 1.0)
    signs = np.sign(xs)
    cnt = int((signs > 0).sum())
    sign_p = float(stats.binom.sf(cnt - 1, n, 0.5))
    shifts = list(itertools.product((1, -1), repeat=n))
    sarr = np.array(shifts, dtype=float)
    p_perm = float((sarr @ xs / n >= mean - 1e-12).mean())
    xm = xs - margin
    p_margin = float((sarr @ xm / n >= xm.mean() - 1e-12).mean())
    return {'n': n, 'mean_pp': round(mean, 3), 'sd_pp': round(sd, 3),
            'ci95_pp': [round(ci[0], 3), round(ci[1], 3)],
            't_one_sided_p': round(p_t, 6), 'sign_positive': f'{cnt}/{n}',
            'sign_exact_p': round(sign_p, 6),
            'permutation_one_sided_p': round(p_perm, 6),
            'permutation_p_H0_delta_le_margin': round(p_margin, 6),
            'by_seed': {str(s): round(v, 4) for s, v in pairs}}


def main():
    TRES.mkdir(parents=True, exist_ok=True)
    out = {'claim_status': 'NON_CLAIM',
           'reviewer_role': 'hy4 SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE',
           'arm_P': {}, 'arm_M': {}, 'incomplete_cells': []}

    # ---- Arm P: 16-seed deepening of the narrow positive signal ----
    a5 = by_seed([json.loads(l) for l in (LOOP_A / 'ablation_3B_v5_iso.jsonl').read_text().splitlines()
                  if l.strip() and json.loads(l)['arm'] == 'main'])
    a2 = by_seed([json.loads(l) for l in (LOOP_A / 'ablation_3B_v2_iso.jsonl').read_text().splitlines()
                  if l.strip() and json.loads(l)['arm'] == 'main'])
    p5 = by_seed(load_rows('P_3B_v5_frontier'))
    p2 = by_seed(load_rows('P_3B_v2_frontier'))
    pl = by_seed(load_rows('P_3B_v5_lookup_frontier'))
    frontier8 = [s for s in FRONTIER if s in p5 and s in p2]
    # pooled 16 seeds: confirm 8 from frozen Loop A + fresh frontier 8 from Arm P
    pooled = [(s, 100 * ((p5[s] if s in p5 else a5[s])['hidden_S']
                         - (p2[s] if s in p2 else a2[s])['hidden_S']))
              for s in CONFIRM + FRONTIER
              if (s in a5 and s in a2) or (s in p5 and s in p2)]
    st16 = paired_stats(pooled) if pooled else None
    st_front = paired_stats([(s, 100 * (p5[s]['hidden_S'] - p2[s]['hidden_S'])) for s in frontier8]) if frontier8 else None
    st_lookup = paired_stats([(s, 100 * (p5[s]['hidden_S'] - pl[s]['hidden_S'])) for s in FRONTIER
                              if s in p5 and s in pl]) if pl else None
    pass_P = bool(st16 and st16['mean_pp'] >= 20 and st16['ci95_pp'][0] > 0
                  and int(st16['sign_positive'].split('/')[0]) >= 13
                  and st16['permutation_p_H0_delta_le_margin'] < 0.025)
    out['arm_P'] = {'pooled_16seed_delta': st16, 'frontier_8seed_delta': st_front,
                    'frontier_lookup_control': st_lookup,
                    'prereg_thresholds': 'mean>=20pp & CI lower>0 & sign>=13/16 & perm p(H0:delta<=20pp)<0.025',
                    'prereg_diagnostic_pass': pass_P,
                    'outcome': 'PREREG_DIAGNOSTIC_PASS_NON_CLAIM' if pass_P else 'NOT_CONFIRMED'}

    # ---- Arm M: ASU attention-temperature causal mechanism ----
    cells = {}
    for tau in (1.0, 2.0, 4.0):
        for mode in ('real', 'shuffled', 'sham'):
            name = f'M_3B_tau{tau}_{mode}'
            rows = load_rows(name)
            if rows:
                cells[name] = by_seed(rows)
            elif mode == 'real':
                out['incomplete_cells'].append(name)
    m = {}
    base = cells.get('M_3B_tau1.0_real', {})
    for tau in (2.0, 4.0):
        tr = cells.get(f'M_3B_tau{tau}_real', {})
        common = [s for s in CONFIRM if s in base and s in tr]
        ds = paired_stats([(s, 100 * (tr[s]['hidden_S'] - base[s]['hidden_S'])) for s in common])
        da = paired_stats([(s, 100 * (base[s]['mia']['auroc'] - tr[s]['mia']['auroc'])) for s in common])
        dood = paired_stats([(s, 100 * (tr[s]['ood_S'] - base[s]['ood_S'])) for s in common])
        m[f'tau{tau}_vs_tau1'] = {
            'hidden_S_delta': ds,
            'mia_auroc_reduction': da,
            'ood_S_delta': dood,
            'mia_auroc_tau1': round(st.mean(base[s]['mia']['auroc'] for s in common), 4) if common else None,
            'mia_auroc_tau': round(st.mean(tr[s]['mia']['auroc'] for s in common), 4) if common else None,
            'ood_S_tau1_pct': round(100 * st.mean(base[s]['ood_S'] for s in common), 3) if common else None,
            'ood_S_tau_pct': round(100 * st.mean(tr[s]['ood_S'] for s in common), 3) if common else None,
            'prereg_criterion_1_3': bool(ds and ds['mean_pp'] >= 20 and ds['ci95_pp'][0] > 0
                                         and int(ds['sign_positive'].split('/')[0]) >= 7
                                         and ds['permutation_one_sided_p'] < 0.0125),
        }
    t4 = m.get('tau4.0_vs_tau1', {})
    shuf = cells.get('M_3B_tau4.0_shuffled', {})
    shuf_base = cells.get('M_3B_tau1.0_shuffled', {})
    shuf_st = paired_stats([(s, 100 * (shuf[s]['hidden_S'] - shuf_base[s]['hidden_S']))
                            for s in CONFIRM if s in shuf and s in shuf_base]) if shuf and shuf_base else None
    sham = cells.get('M_3B_tau4.0_sham', {})
    sham_base = cells.get('M_3B_tau1.0_sham', {})
    sham_st = paired_stats([(s, 100 * (sham[s]['hidden_S'] - sham_base[s]['hidden_S']))
                            for s in CONFIRM if s in sham and s in sham_base]) if sham and sham_base else None
    shuf_control_ok = bool(shuf_st and not (shuf_st['mean_pp'] >= 20
                                            and int(shuf_st['sign_positive'].split('/')[0]) >= 7))
    pass_M = bool(t4.get('prereg_criterion_1_3')
                  and t4.get('mia_auroc_reduction') and t4['mia_auroc_reduction']['mean_pp'] > 0
                  and t4.get('ood_S_delta') and t4['ood_S_delta']['mean_pp'] >= -10
                  and shuf_control_ok)
    out['arm_M'] = {'by_tau': m, 'shuffled_contract_control': shuf_st,
                    'sham_control': sham_st,
                    'prereg_thresholds': ('tau=4 vs tau=1: mean>=20pp & CI lower>0 & sign>=7/8 & '
                                          'perm p<0.0125 (Bonferroni 2 tau) & MIA AUROC decreases & '
                                          'OOD_S >= -10pp & shuffled_contract negative control fails'),
                    'shuffled_control_excludes_format_smoothing': shuf_control_ok,
                    'prereg_diagnostic_pass': pass_M,
                    'outcome': ('PREREG_DIAGNOSTIC_PASS_NON_CLAIM' if pass_M else
                                'NOT_CONFIRMED_INCOMPLETE' if out['incomplete_cells'] else
                                'NOT_CONFIRMED_NEGATIVE_BOUNDARY'),
                    'anomaly_note': ('tau2/tau4 hidden_S both hit floor 0/6 items on all 8 confirm seeds; '
                                     'identical -35.418pp deltas reflect a floor effect, not duplicated computation')}

    jp = TRES / 'JUDGE_REPORT.json'
    out['judge_report_summary'] = ({k: json.loads(jp.read_text())[k]
                                    for k in ('reviewer', 'reviewer_family', 'role',
                                              'cross_family_acceptance_gate', 'n_judged', 'parse_ok_rate')}
                                   if jp.exists() else 'PENDING')

    (TRES / 'MASTER_ANALYSIS.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    lines = ['# MASTER ANALYSIS (NON_CLAIM / DIAGNOSTIC_ONLY)', '',
             '- Reviewer: hy4 / hunyuan — SAME_FAMILY_DIAGNOSTIC ONLY; cross-family acceptance gate = REVIEW_UNAVAILABLE; no self-approval.',
             '- No claim upgrade: all results are finite-domain synthetic preregistered diagnostics.', '',
             '## Arm P: 16-seed deepening', json.dumps(out['arm_P'], ensure_ascii=False, indent=2), '',
             '## Arm M: ASU attention-temperature causal mechanism', json.dumps(out['arm_M'], ensure_ascii=False, indent=2), '',
             '## Judge', json.dumps(out['judge_report_summary'], ensure_ascii=False, indent=2), '',
             '## Incomplete cells at analysis time', json.dumps(out['incomplete_cells'])]
    (TRES / 'MASTER_ANALYSIS.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'arm_P_pass': pass_P, 'arm_M_pass': pass_M,
                      'incomplete': out['incomplete_cells']}, indent=2))


if __name__ == '__main__':
    main()
