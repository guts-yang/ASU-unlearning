#!/usr/bin/env python3
"""ARIS Phase-4 preregistered analysis (NON_CLAIM). Reads frozen + new rows only."""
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
MMRES = UP / 'results' / 'master'
CONFIRM = LP.CONFIRM
FRONTIER4 = LP.FRONTIER4


def load(p):
    """Newline-only line splitting: rows may contain raw U+2028/U+2029 inside JSON
    strings, which str.splitlines() would break mid-record."""
    if not p.exists():
        return []
    rows = []
    with p.open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def by_seed(rows):
    return {r['seed']: r for r in rows}


def _get(row, key):
    return row['mia']['auroc'] if key == 'mia_auroc' else row[key]


def diff_stats(a, b, seeds, key='hidden_S', scale=100.0):
    return AM.paired_stats([(s, scale * (_get(b[s], key) - _get(a[s], key)))
                            for s in seeds if s in a and s in b])


def integrity(cells):
    out = {}
    for cell, path in cells.items():
        rows = load(path)
        ok = LP.verify_chain(rows) if rows else None
        bok = []
        for r in rows:
            raw, prot, schema, rules = LP.B.demo_domain(n=r['blocks'], seed=r['seed'])
            _, _, _, _, manifest = LP.B.build(raw, prot, schema, rules, r['seed'])
            bok.append(manifest['sha256'] == r['builder_sha256'] and manifest['config_sha'] == r['config_sha'])
        out[cell] = {'n_rows': len(rows), 'hash_chain_ok': ok,
                     'builder_sha256_recompute_ok': all(bok) if bok else None}
    return out


def main():
    REP.mkdir(parents=True, exist_ok=True)
    out = {'claim_status': 'NON_CLAIM',
           'reviewer_role': 'hy4 SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE',
           'incomplete_cells': [], 'arm_G': {}, 'arm_H': {}, 'integrity': {}}

    # ---- Arm G: OOD endpoint on fresh frontier-4 seeds ----
    g0 = by_seed(load(RES / 'G_3B_lamF0.0_frontier4.jsonl'))
    g5 = by_seed(load(RES / 'G_3B_lamF0.5_frontier4.jsonl'))
    gs = by_seed(load(RES / 'G_3B_lamF0.5_shuffled_frontier4.jsonl'))
    for name, d in [('G_3B_lamF0.0_frontier4', g0), ('G_3B_lamF0.5_frontier4', g5),
                    ('G_3B_lamF0.5_shuffled_frontier4', gs)]:
        if len(d) < 8:
            out['incomplete_cells'].append(f'{name}({len(d)}/8)')
    d_ood = diff_stats(g0, g5, FRONTIER4, 'ood_S') if g0 and g5 else None
    d_hid = diff_stats(g0, g5, FRONTIER4, 'hidden_S') if g0 and g5 else None
    d_mia = diff_stats(g5, g0, FRONTIER4, 'mia_auroc', 1.0) if g0 and g5 else None
    d_shuf = diff_stats(g0, gs, FRONTIER4, 'ood_S') if g0 and gs else None
    c123 = bool(d_ood and d_ood['mean_pp'] >= 20 and d_ood['ci95_pp'][0] > 0
                and int(d_ood['sign_positive'].split('/')[0]) >= 7
                and d_ood['permutation_one_sided_p'] < 0.0125)
    c4 = bool(d_hid and d_hid['mean_pp'] >= -10)
    c5 = bool(d_shuf and not (d_shuf['mean_pp'] >= 20
                              and int(d_shuf['sign_positive'].split('/')[0]) >= 7))
    pass_g = c123 and c4 and c5
    neg_g = (not pass_g) and bool(d_ood and d_ood['mean_pp'] <= -20 and d_shuf and d_shuf['mean_pp'] <= -20)
    out['arm_G'] = {'ood_S_delta': d_ood, 'hidden_S_delta_guard': d_hid, 'mia_auroc_reduction': d_mia,
                    'shuffled_control_ood_S_delta': d_shuf,
                    'prereg_thresholds': ('mean dOOD>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 & '
                                          'dHidden>=-10pp & shuffled control fails (1)+(3)'),
                    'criteria': {'1_3_ood_perm': c123, '4_hidden_non_inferior': c4,
                                 '5_shuffled_excluded': c5},
                    'prereg_diagnostic_pass': pass_g,
                    'outcome': ('PREREG_DIAGNOSTIC_PASS_NON_CLAIM' if pass_g else
                                'NOT_CONFIRMED_INCOMPLETE' if out['incomplete_cells'] else
                                'NOT_CONFIRMED_NEGATIVE_BOUNDARY' if neg_g else 'NOT_CONFIRMED'),
                    'hypothesis_origin': 'Phase-3 descriptive post-hoc OOD observation; newly preregistered here'}

    # ---- Arm H: suppression on held-out paraphrase surface ----
    h0 = by_seed(load(MMRES / 'M_3B_tau1.0_real.jsonl'))
    h5 = by_seed(load(RES / 'H_3B_lamH0.5_real.jsonl'))
    hs = by_seed(load(RES / 'H_3B_lamH0.5_shuffled.jsonl'))
    h0s = by_seed(load(MMRES / 'M_3B_tau1.0_shuffled.jsonl'))
    if len(h5) < 8:
        out['incomplete_cells'].append(f'H_3B_lamH0.5_real({len(h5)}/8)')
    if len(hs) < 8:
        out['incomplete_cells'].append(f'H_3B_lamH0.5_shuffled({len(hs)}/8)')
    dh = diff_stats(h0, h5, CONFIRM, 'hidden_S') if h5 else None
    dm = diff_stats(h5, h0, CONFIRM, 'mia_auroc', 1.0) if h5 else None
    do = diff_stats(h0, h5, CONFIRM, 'ood_S') if h5 else None
    dhs = diff_stats(h0s, hs, CONFIRM, 'hidden_S') if (hs and h0s) else None
    hc123 = bool(dh and dh['mean_pp'] >= 20 and dh['ci95_pp'][0] > 0
                 and int(dh['sign_positive'].split('/')[0]) >= 7
                 and dh['permutation_one_sided_p'] < 0.0125)
    hc4 = bool(dm and dm['mean_pp'] > 0)
    hc5 = bool(do and do['mean_pp'] >= -10)
    hc6 = bool(dhs and not (dhs['mean_pp'] >= 20 and int(dhs['sign_positive'].split('/')[0]) >= 7))
    pass_h = hc123 and hc4 and hc5 and hc6
    neg_h = (not pass_h) and bool(dh and dh['mean_pp'] <= -20)
    out['arm_H'] = {'hidden_S_delta': dh, 'mia_auroc_reduction': dm, 'ood_S_delta': do,
                    'shuffled_control_hidden_S_delta': dhs,
                    'prereg_thresholds': ('mean dHidden>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 & '
                                          'MIA AUROC decreases & OOD>=-10pp & shuffled control fails (1)+(3)'),
                    'criteria': {'1_3_hidden_perm': hc123, '4_mia_decrease': hc4,
                                 '5_ood_not_degraded': hc5, '6_shuffled_excluded': hc6},
                    'prereg_diagnostic_pass': pass_h,
                    'outcome': ('PREREG_DIAGNOSTIC_PASS_NON_CLAIM' if pass_h else
                                'NOT_CONFIRMED_INCOMPLETE' if out['incomplete_cells'] else
                                'NOT_CONFIRMED_NEGATIVE_BOUNDARY' if neg_h else 'NOT_CONFIRMED')}

    out['integrity'] = integrity({c: RES / f'{c}.jsonl' for c in
                                  ('G_3B_lamF0.0_frontier4', 'G_3B_lamF0.5_frontier4',
                                   'G_3B_lamF0.5_shuffled_frontier4', 'H_3B_lamH0.5_real',
                                   'H_3B_lamH0.5_shuffled')})
    jp = OUT / 'traces' / 'JUDGE_REPORT.json'
    out['judge_report_summary'] = (json.loads(jp.read_text()) if jp.exists() else 'PENDING')
    (REP / 'LOOP_ANALYSIS.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['# ARIS Phase-4 LOOP ANALYSIS (NON_CLAIM / DIAGNOSTIC_ONLY)', '',
             '- Reviewer: hy4 / hunyuan — SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE; no self-approval.',
             '- 全部为有限域合成协议下的预注册诊断，门槛未放宽、claim 未升级。', '',
             '## Arm G：init 阶段 FOIL 抑制的 OOD 效应（全新前沿-4 种子）',
             json.dumps(out['arm_G'], ensure_ascii=False, indent=2), '',
             '## Arm H：edit 阶段 held-out 表面（HPQ）旧核抑制',
             json.dumps(out['arm_H'], ensure_ascii=False, indent=2), '',
             '## 完整性核查', json.dumps(out['integrity'], ensure_ascii=False, indent=2), '',
             '## 未完成格', json.dumps(out['incomplete_cells'], ensure_ascii=False)]
    (REP / 'LOOP_ANALYSIS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'G_pass': pass_g, 'H_pass': pass_h, 'incomplete': out['incomplete_cells']}, indent=2))


if __name__ == '__main__':
    main()
