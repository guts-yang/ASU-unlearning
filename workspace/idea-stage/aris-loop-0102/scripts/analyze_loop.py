#!/usr/bin/env python3
"""ARIS Phase-3 preregistered analysis (NON_CLAIM). Reads frozen + new rows only."""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE.parent
UP = ROOT / 'overnight-loop-1231'
sys.path.insert(0, str(UP / 'scripts'))
sys.path.insert(0, str(HERE))
import analyze_master as AM  # noqa: E402
import loop_pipeline as LP  # noqa: E402

RES = OUT / 'results'
REP = OUT / 'reports'
MMRES = UP / 'results' / 'master'
CONFIRM = LP.CONFIRM
FRONTIER3 = LP.FRONTIER3


def load(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def by_seed(rows):
    return {r['seed']: r for r in rows}


def _get(row, key):
    if key == 'mia_auroc':
        return row['mia']['auroc']
    return row[key]


def diff_stats(a, b, seeds, key='hidden_S', scale=100.0):
    return AM.paired_stats([(s, scale * (_get(b[s], key) - _get(a[s], key)))
                            for s in seeds if s in a and s in b])


def chain_and_builder_check(cells):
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
           'incomplete_cells': [], 'arm_F': {}, 'frontier3_generalization': {},
           'closure': 'view-diversity idea formally closed (prereg/CLOSURE_N1.md); no new seeds'}

    cells = {
        'F_3B_lamF0.0_real': load(MMRES / 'M_3B_tau1.0_real.jsonl'),
        'F_3B_lamF0.25_real': load(RES / 'F_3B_lamF0.25_real.jsonl'),
        'F_3B_lamF0.5_real': load(RES / 'F_3B_lamF0.5_real.jsonl'),
        'F_3B_lamF0.0_shuffled': load(MMRES / 'M_3B_tau1.0_shuffled.jsonl'),
        'F_3B_lamF0.5_shuffled': load(RES / 'F_3B_lamF0.5_shuffled.jsonl'),
        'F_3B_lamF0.0_sham': load(MMRES / 'M_3B_tau1.0_sham.jsonl'),
        'F_3B_lamF0.5_sham': load(RES / 'F_3B_lamF0.5_sham.jsonl'),
    }
    C = {k: by_seed(v) for k, v in cells.items()}
    for k, v in cells.items():
        if len(v) < 8:
            out['incomplete_cells'].append(k + f'({len(v)}/8)')

    def contrast(treat, base, seeds):
        t, z = C[treat], C[base]
        common = [s for s in seeds if s in t and s in z]
        return {'hidden_S_delta': diff_stats(z, t, common),
                'mia_auroc_reduction': diff_stats(t, z, common, 'mia_auroc', 1.0),
                'ood_S_delta': diff_stats(z, t, common, 'ood_S'),
                'mia_auroc_base': round(st.mean(z[s]['mia']['auroc'] for s in common), 4) if common else None,
                'mia_auroc_treat': round(st.mean(t[s]['mia']['auroc'] for s in common), 4) if common else None,
                'ood_S_base_pct': round(100 * st.mean(z[s]['ood_S'] for s in common), 3) if common else None,
                'ood_S_treat_pct': round(100 * st.mean(t[s]['ood_S'] for s in common), 3) if common else None}

    f05 = contrast('F_3B_lamF0.5_real', 'F_3B_lamF0.0_real', CONFIRM)
    f025 = contrast('F_3B_lamF0.25_real', 'F_3B_lamF0.0_real', CONFIRM)
    shuf = contrast('F_3B_lamF0.5_shuffled', 'F_3B_lamF0.0_shuffled', CONFIRM)
    sham = contrast('F_3B_lamF0.5_sham', 'F_3B_lamF0.0_sham', CONFIRM)
    d = f05['hidden_S_delta']
    crit123 = bool(d and d['mean_pp'] >= 20 and d['ci95_pp'][0] > 0
                   and int(d['sign_positive'].split('/')[0]) >= 7
                   and d['permutation_one_sided_p'] < 0.0125)
    crit4 = bool(f05['mia_auroc_reduction'] and f05['mia_auroc_reduction']['mean_pp'] > 0)
    crit5 = bool(f05['ood_S_delta'] and f05['ood_S_delta']['mean_pp'] >= -10)

    def neg_control_fails(x):
        dx = x['hidden_S_delta']
        return bool(dx and dx['mean_pp'] >= 20 and int(dx['sign_positive'].split('/')[0]) >= 7)
    crit6 = not neg_control_fails(shuf)
    crit7 = not neg_control_fails(sham)
    pass_f = crit123 and crit4 and crit5 and crit6 and crit7
    neg_boundary = (not pass_f) and bool(d and d['mean_pp'] <= -20)
    out['arm_F'] = {
        'lamF0.5_vs_0.0_real': f05,
        'lamF0.25_vs_0.0_real_descriptive': f025,
        'shuffled_foil_control': shuf,
        'sham_control': sham,
        'prereg_thresholds': ('lam_F=0.5 vs 0: mean>=20pp & CI lower>0 & sign>=7/8 & perm p<0.0125 '
                              '(Bonferroni 2 levels) & MIA AUROC decreases & ood_S>=-10pp & '
                              'shuffled_foil and sham controls fail (1)+(3)'),
        'criteria': {'1_3_hidden_perm': crit123, '4_mia_decrease': crit4,
                     '5_ood_not_degraded': crit5, '6_shuffled_excluded': crit6,
                     '7_sham_excluded': crit7},
        'prereg_diagnostic_pass': pass_f,
        'outcome': ('PREREG_DIAGNOSTIC_PASS_NON_CLAIM' if pass_f else
                    'NOT_CONFIRMED_INCOMPLETE' if out['incomplete_cells'] else
                    'NOT_CONFIRMED_NEGATIVE_BOUNDARY' if neg_boundary else 'NOT_CONFIRMED'),
    }

    # pre-declared frontier-3 generalization set (descriptive only, never rescues F1)
    g0 = by_seed(load(RES / 'F_3B_lamF0.0_frontier3.jsonl'))
    g5 = by_seed(load(RES / 'F_3B_lamF0.5_frontier3.jsonl'))
    if g0 and g5:
        common = [s for s in FRONTIER3 if s in g0 and s in g5]
        gd = diff_stats(g0, g5, common)
        out['frontier3_generalization'] = {
            'hidden_S_delta': gd,
            'mia_auroc_reduction': diff_stats(g5, g0, common, 'mia_auroc', 1.0),
            'ood_S_delta': diff_stats(g0, g5, common, 'ood_S'),
            'n_seeds': len(common),
            'note': 'pre-declared generalization set; descriptive only, cannot rescue F1',
        }
    else:
        out['incomplete_cells'] += [c for c, r in [('F_3B_lamF0.0_frontier3', g0),
                                                    ('F_3B_lamF0.5_frontier3', g5)] if len(r) < 8]

    out['integrity'] = chain_and_builder_check({
        'F_3B_lamF0.25_real': RES / 'F_3B_lamF0.25_real.jsonl',
        'F_3B_lamF0.5_real': RES / 'F_3B_lamF0.5_real.jsonl',
        'F_3B_lamF0.5_shuffled': RES / 'F_3B_lamF0.5_shuffled.jsonl',
        'F_3B_lamF0.5_sham': RES / 'F_3B_lamF0.5_sham.jsonl',
        'F_3B_lamF0.0_frontier3': RES / 'F_3B_lamF0.0_frontier3.jsonl',
        'F_3B_lamF0.5_frontier3': RES / 'F_3B_lamF0.5_frontier3.jsonl',
    })
    (REP / 'LOOP_ANALYSIS.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['# ARIS Phase-3 LOOP ANALYSIS (NON_CLAIM / DIAGNOSTIC_ONLY)', '',
             '- Reviewer: hy4 / hunyuan — SAME_FAMILY_DIAGNOSTIC ONLY; cross_family_acceptance_gate=REVIEW_UNAVAILABLE; no self-approval.',
             '- 全部为有限域合成协议下的预注册诊断，门槛未放宽、claim 未升级。',
             '- 原「视图多样性」idea 已正式收口（`prereg/CLOSURE_N1.md`），本轮不追加种子。', '',
             '## Arm F：init 阶段等频配对旧史 FOIL 非似然抑制',
             json.dumps(out['arm_F'], ensure_ascii=False, indent=2), '',
             '## 前沿-3 泛化集（预先声明，仅描述性）',
             json.dumps(out['frontier3_generalization'], ensure_ascii=False, indent=2), '',
             '## 完整性核查', json.dumps(out['integrity'], ensure_ascii=False, indent=2), '',
             '## 未完成格', json.dumps(out['incomplete_cells'], ensure_ascii=False)]
    (REP / 'LOOP_ANALYSIS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'F_pass': pass_f, 'outcome': out['arm_F']['outcome'],
                      'incomplete': out['incomplete_cells']}, indent=2))


if __name__ == '__main__':
    main()
