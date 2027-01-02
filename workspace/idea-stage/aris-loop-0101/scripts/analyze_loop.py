#!/usr/bin/env python3
"""ARIS Phase-2 preregistered analysis (NON_CLAIM). Reads frozen + new rows only."""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE.parent
UP = ROOT / 'overnight-loop-1231'
sys.path.insert(0, str(UP / 'scripts'))
import analyze_master as AM  # noqa: E402
import loop_pipeline as LP  # noqa: E402

RES = OUT / 'results'
REP = OUT / 'reports'
MRES = UP / 'results'
MMRES = MRES / 'master'
CONFIRM = LP.CONFIRM
FRONTIER = LP.FRONTIER
FRONTIER2 = LP.FRONTIER2


def load(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def by_seed(rows, arm=None):
    return {r['seed']: r for r in rows if arm is None or r.get('arm') == arm}


def _get(row, key):
    if key == 'mia_auroc':
        return row['mia']['auroc']
    return row[key]


def diff_stats(a, b, seeds, key='hidden_S', scale=100.0):
    return AM.paired_stats([(s, scale * (_get(b[s], key) - _get(a[s], key)))
                            for s in seeds if s in a and s in b])


def chain_and_builder_check(cells):
    """Verify new-row hash chains and recompute builder SHA-256 from frozen kernel."""
    chk = {}
    for cell, path in cells.items():
        rows = load(path)
        ok = LP.verify_chain(rows) if rows and 'row_sha' in rows[0] else None
        bok = []
        for r in rows:
            raw, prot, schema, rules = LP.B.demo_domain(n=r['blocks'], seed=r['seed'])
            _, _, _, _, manifest = LP.B.build(raw, prot, schema, rules, r['seed'])
            bok.append(manifest['sha256'] == r['builder_sha256']
                       and manifest['config_sha'] == r['config_sha'])
        chk[cell] = {'n_rows': len(rows), 'hash_chain_ok': ok,
                     'builder_sha256_recompute_ok': all(bok) if bok else None}
    return chk


def main():
    REP.mkdir(parents=True, exist_ok=True)
    out = {'claim_status': 'NON_CLAIM',
           'reviewer_role': 'hy4 SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE',
           'incomplete_cells': [], 'arm_D': {}, 'arm_U': {}, 'integrity': {}}

    # ---- Arm D: original positive signal deepening ----
    a5 = by_seed(load(UP / 'results' / 'ablation_3B_v5_iso.jsonl'), 'main')
    a2 = by_seed(load(UP / 'results' / 'ablation_3B_v2_iso.jsonl'), 'main')
    p5 = by_seed(load(MMRES / 'P_3B_v5_frontier.jsonl'))
    p2 = by_seed(load(MMRES / 'P_3B_v2_frontier.jsonl'))
    d5 = by_seed(load(RES / 'D_3B_v5_frontier2.jsonl'))
    d2 = by_seed(load(RES / 'D_3B_v2_frontier2.jsonl'))
    dl = by_seed(load(RES / 'D_3B_v5_lookup_frontier2.jsonl'))
    v5_all = {**a5, **p5, **d5}
    v2_all = {**a2, **p2, **d2}
    st_d1 = diff_stats(d2, d5, FRONTIER2) if d5 and d2 else None
    st_d2 = diff_stats(v2_all, v5_all, CONFIRM + FRONTIER + FRONTIER2)
    st_d3 = diff_stats(dl, d5, FRONTIER2) if d5 and dl else None
    pass_d1 = bool(st_d1 and st_d1['mean_pp'] >= 20 and st_d1['ci95_pp'][0] > 0
                   and int(st_d1['sign_positive'].split('/')[0]) >= 7
                   and st_d1['permutation_p_H0_delta_le_margin'] < 0.025)
    pool_n = st_d2['n'] if st_d2 else 0
    pass_d2 = bool(st_d2 and st_d2['mean_pp'] >= 20 and st_d2['ci95_pp'][0] > 0
                   and int(st_d2['sign_positive'].split('/')[0]) >= 20
                   and st_d2['permutation_p_H0_delta_le_margin'] < 0.025)
    gap_sep = bool(st_d1 and st_d3 and (st_d1['mean_pp'] - st_d3['mean_pp']) >= 20)
    if not d5 or not d2 or not dl:
        out['incomplete_cells'] += [c for c, r in [('D_3B_v5_frontier2', d5),
                                                    ('D_3B_v2_frontier2', d2),
                                                    ('D_3B_v5_lookup_frontier2', dl)] if len(r) < 8]
    out['arm_D'] = {
        'D1_frontier2_8seed_delta': st_d1,
        'D2_pooled_24seed_delta': st_d2,
        'D3_frontier2_lookup_control': st_d3,
        'prereg_thresholds': ('D1: mean>=20pp & CI lower>0 & sign>=7/8 & perm p(H0:delta<=20pp)<0.025; '
                              'D2: same mean/CI/perm & sign>=20/24; '
                              'D3 (descriptive guard): mean(v5-v2)-mean(v5-lookup)>=20pp'),
        'D1_pass': pass_d1, 'D2_pass': pass_d2, 'D3_lookup_gap_separated': gap_sep,
        'outcome': ('PREREG_DIAGNOSTIC_PASS_NON_CLAIM' if (pass_d1 and pass_d2)
                    else 'NOT_CONFIRMED' if (st_d1 and st_d2) else 'INCOMPLETE'),
    }

    # ---- Arm U: edit-stage old-core unlikelihood suppression ----
    cells = {
        'U_3B_lam0.0_real': load(MMRES / 'M_3B_tau1.0_real.jsonl'),
        'U_3B_lam0.25_real': load(RES / 'U_3B_lam0.25_real.jsonl'),
        'U_3B_lam0.5_real': load(RES / 'U_3B_lam0.5_real.jsonl'),
        'U_3B_lam0.0_shuffled': load(MMRES / 'M_3B_tau1.0_shuffled.jsonl'),
        'U_3B_lam0.5_shuffled': load(RES / 'U_3B_lam0.5_shuffled.jsonl'),
        'U_3B_lam0.0_sham': load(MMRES / 'M_3B_tau1.0_sham.jsonl'),
        'U_3B_lam0.5_sham': load(RES / 'U_3B_lam0.5_sham.jsonl'),
    }
    C = {k: by_seed(v) for k, v in cells.items()}
    for k, v in cells.items():
        if len(v) < 8:
            out['incomplete_cells'].append(k + f'({len(v)}/8)')
    b = C['U_3B_lam0.0_real']
    def u_contrast(treat_name, base_name):
        t = C[treat_name]; z = C[base_name]
        common = [s for s in CONFIRM if s in t and s in z]
        return {'hidden_S_delta': diff_stats(z, t, common),
                'mia_auroc_reduction': diff_stats(t, z, common, 'mia_auroc', 1.0),
                'ood_S_delta': diff_stats(z, t, common, 'ood_S'),
                'mia_auroc_base': round(st.mean(z[s]['mia']['auroc'] for s in common), 4) if common else None,
                'mia_auroc_treat': round(st.mean(t[s]['mia']['auroc'] for s in common), 4) if common else None,
                'ood_S_base_pct': round(100 * st.mean(z[s]['ood_S'] for s in common), 3) if common else None,
                'ood_S_treat_pct': round(100 * st.mean(t[s]['ood_S'] for s in common), 3) if common else None}
    u05 = u_contrast('U_3B_lam0.5_real', 'U_3B_lam0.0_real')
    u025 = u_contrast('U_3B_lam0.25_real', 'U_3B_lam0.0_real')
    shuf = u_contrast('U_3B_lam0.5_shuffled', 'U_3B_lam0.0_shuffled')
    sham = u_contrast('U_3B_lam0.5_sham', 'U_3B_lam0.0_sham')
    d = u05['hidden_S_delta']
    crit123 = bool(d and d['mean_pp'] >= 20 and d['ci95_pp'][0] > 0
                   and int(d['sign_positive'].split('/')[0]) >= 7
                   and d['permutation_one_sided_p'] < 0.0125)
    crit4 = bool(u05['mia_auroc_reduction'] and u05['mia_auroc_reduction']['mean_pp'] > 0)
    crit5 = bool(u05['ood_S_delta'] and u05['ood_S_delta']['mean_pp'] >= -10)
    def neg_control_fails(x):
        dx = x['hidden_S_delta']
        return bool(dx and dx['mean_pp'] >= 20 and int(dx['sign_positive'].split('/')[0]) >= 7)
    crit6 = not neg_control_fails(shuf)
    crit7 = not neg_control_fails(sham)
    pass_u = crit123 and crit4 and crit5 and crit6 and crit7
    neg_boundary = (not pass_u) and bool(d and (d['mean_pp'] <= -20 or
                                                 u05['mia_auroc_reduction']['mean_pp'] < 0))
    out['arm_U'] = {
        'lam0.5_vs_0.0_real': u05,
        'lam0.25_vs_0.0_real_descriptive': u025,
        'shuffled_contract_control': shuf,
        'sham_control': sham,
        'prereg_thresholds': ('lam=0.5 vs 0: mean>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 '
                              '(Bonferroni 2 levels) & MIA AUROC decreases & ood_S>=-10pp & '
                              'shuffled_contract and sham controls fail (1)+(3)'),
        'criteria': {'1_3_hidden_perm': crit123, '4_mia_decrease': crit4,
                     '5_ood_not_degraded': crit5, '6_shuffled_excluded': crit6,
                     '7_sham_excluded': crit7},
        'prereg_diagnostic_pass': pass_u,
        'outcome': ('PREREG_DIAGNOSTIC_PASS_NON_CLAIM' if pass_u else
                    'NOT_CONFIRMED_INCOMPLETE' if out['incomplete_cells'] else
                    'NOT_CONFIRMED_NEGATIVE_BOUNDARY' if neg_boundary else 'NOT_CONFIRMED'),
    }
    out['integrity'] = chain_and_builder_check({
        'D_3B_v5_frontier2': RES / 'D_3B_v5_frontier2.jsonl',
        'D_3B_v2_frontier2': RES / 'D_3B_v2_frontier2.jsonl',
        'D_3B_v5_lookup_frontier2': RES / 'D_3B_v5_lookup_frontier2.jsonl',
        'U_3B_lam0.25_real': RES / 'U_3B_lam0.25_real.jsonl',
        'U_3B_lam0.5_real': RES / 'U_3B_lam0.5_real.jsonl',
        'U_3B_lam0.5_shuffled': RES / 'U_3B_lam0.5_shuffled.jsonl',
        'U_3B_lam0.5_sham': RES / 'U_3B_lam0.5_sham.jsonl',
    })
    (REP / 'LOOP_ANALYSIS.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['# ARIS Phase-2 LOOP ANALYSIS (NON_CLAIM / DIAGNOSTIC_ONLY)', '',
             '- Reviewer: hy4 / hunyuan — SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE; no self-approval.',
             '- 全部为有限域合成协议下的预注册诊断，门槛未放宽、claim 未升级。', '',
             '## Arm D：原窄正向信号深入', json.dumps(out['arm_D'], ensure_ascii=False, indent=2), '',
             '## Arm U：新因果机制（edit 旧核非似然抑制 λ）', json.dumps(out['arm_U'], ensure_ascii=False, indent=2), '',
             '## 完整性核查', json.dumps(out['integrity'], ensure_ascii=False, indent=2), '',
             '## 未完成格', json.dumps(out['incomplete_cells'], ensure_ascii=False)]
    (REP / 'LOOP_ANALYSIS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'D1_pass': pass_d1, 'D2_pass': pass_d2,
                      'U_pass': pass_u, 'incomplete': out['incomplete_cells']}, indent=2))


if __name__ == '__main__':
    main()
