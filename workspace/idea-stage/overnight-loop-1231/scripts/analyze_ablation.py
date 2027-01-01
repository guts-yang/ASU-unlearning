#!/usr/bin/env python3
"""Preregistered statistical analysis for Loop A (fresh seeds, discovery/confirmation split).

Reads results/ablation_{base}_v{n_views}_iso.jsonl and writes
results/ABLATION_ANALYSIS.json. No post-hoc seed or threshold changes.
"""
import itertools
import json
import statistics as st
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'results'
DISCOVERY = [211, 307, 409, 503]
CONFIRM = [601, 701, 809, 907, 1009, 1103, 1201, 1307]
BASES = ['3B', '0.5B']
VIEWS = [2, 5]
ALPHA_PER_BASE = 0.05 / len(BASES)  # Bonferroni across 2 bases
MARGIN_PP = 20.0


def load(base, nv):
    f = RES / f'ablation_{base}_v{nv}_iso.jsonl'
    rows = [json.loads(x) for x in f.read_text(encoding='utf-8').splitlines() if x.strip()]
    return {(r['seed'], r['arm']): r for r in rows}


def paired_stats(deltas):
    """deltas: list of (seed, value in pp). Returns preregistered stats."""
    xs = np.array([v for _, v in deltas], dtype=float)
    n = len(xs)
    mean = float(xs.mean())
    sd = float(xs.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    if n > 1:
        tcrit = stats.t.ppf(0.975, n - 1)
        ci = [mean - tcrit * se, mean + tcrit * se]
        tstat = mean / se if se > 0 else (np.inf if mean > 0 else 0.0)
        p_t_one = float(stats.t.sf(tstat, n - 1))
    else:
        ci, p_t_one = [mean, mean], (0.5 if mean == 0 else (0.0 if mean > 0 else 1.0))
    # exact sign-flip permutation one-sided p
    cnt = 0
    obs = xs.mean()
    for signs in itertools.product((1, -1), repeat=n):
        if np.array(signs) @ xs / n >= obs - 1e-12:
            cnt += 1
    p_perm = cnt / (2 ** n)
    signs_pos = int((xs > 0).sum())
    sign_p = float(stats.binom.sf(signs_pos - 1, n, 0.5))
    # R1 audit fix: exact sign-flip permutation for H0: delta <= 20pp
    shifted = xs - MARGIN_PP
    cnt_m = sum(np.array(signs) @ shifted / n >= shifted.mean() - 1e-12
                for signs in itertools.product((1, -1), repeat=n))
    p_perm_gt20 = cnt_m / (2 ** n)
    return {'n': n, 'mean_pp': round(mean, 3), 'sd_pp': round(sd, 3),
            'ci95_pp': [round(ci[0], 3), round(ci[1], 3)],
            't_one_sided_p': round(p_t_one, 5), 'permutation_one_sided_p': round(p_perm, 5),
            'sign_test_exact_one_sided_p': round(sign_p, 5),
            'permutation_p_H0_delta_le_20pp': round(p_perm_gt20, 5),
            'sign_positive': f'{signs_pos}/{n}', 'by_seed': {str(s): round(v, 4) for s, v in deltas},
            'criterion_mean_ge_20pp': bool(mean >= MARGIN_PP),
            'criterion_ci_lower_gt_0': bool(ci[0] > 0),
            'criterion_sign_ge_7of8': bool(signs_pos >= 7),
            'criterion_bonferroni_p': bool(p_t_one < ALPHA_PER_BASE),
            'equivalence_ci_upper_lt_20pp': bool(ci[1] < MARGIN_PP)}


def main():
    cells = {f'{b}_v{nv}': load(b, nv) for b in BASES for nv in VIEWS}
    for key, c in cells.items():
        # blocks=6 -> 6 items/seed; 6*5 view pairs + 6 protected anchors = 36 pairs
        # (oracle arm has no training, so 0 pairs by design)
        trained = [r for r in c.values() if r['arm'] != 'oracle']
        meta = {r['isolation_meta']['init_pairs'] for r in trained}
        edit = {r['isolation_meta']['edit_pairs'] for r in trained}
        assert meta == edit == {36}, f'isolation violation in {key}: {meta} / {edit}'
        for arm in ('main', 'lookup'):
            distinct = {c[(s, arm)]['isolation_meta']['edit_distinct'] for s in CONFIRM + DISCOVERY
                        if (s, arm) in c}
            want = 12 if arm == 'lookup' else (18 if key.endswith('v2') else 36)
            assert distinct == {want}, f'{key} {arm}: {distinct} != {want}'

    out = {'alpha_per_base': ALPHA_PER_BASE, 'margin_pp': MARGIN_PP,
           'discovery_seeds': DISCOVERY, 'confirm_seeds': CONFIRM,
           'isolation_verified': 'init_pairs=edit_pairs=36 (6 items*5 views + 6 protected anchors) in every cell; distinct edit/init surfaces: v2 main=18, v5 main=36, lookup=12',
           'H_A': {}, 'H_B': {}, 'auxiliary': {}}

    for b in BASES:
        v2, v5 = cells[f'{b}_v2'], cells[f'{b}_v5']
        deltas_confirm = [(s, 100 * (v5[(s, 'main')]['hidden_S'] - v2[(s, 'main')]['hidden_S']))
                          for s in CONFIRM if (s, 'main') in v2 and (s, 'main') in v5]
        st_c = paired_stats(deltas_confirm)
        st_c['pass'] = (st_c['criterion_mean_ge_20pp'] and st_c['criterion_ci_lower_gt_0']
                        and st_c['criterion_sign_ge_7of8'])
        st_c['conclusion'] = ('CONFIRMED_POSITIVE' if st_c['pass'] else
                              'EQUIVALENT_OR_NULL' if st_c['equivalence_ci_upper_lt_20pp'] else
                              'INCONCLUSIVE_NOT_CONFIRMED')
        out['H_A'][b] = st_c
        # also report lookup delta on confirm seeds as control
        dl = [(s, 100 * (v5[(s, 'lookup')]['hidden_S'] - v2[(s, 'lookup')]['hidden_S']))
              for s in CONFIRM if (s, 'lookup') in v2 and (s, 'lookup') in v5]
        out['H_A'][b]['lookup_control'] = paired_stats(dl)

        # H_B: discovery-inflation replication across bases
        d4 = [100 * v5[(s, 'main')]['hidden_S'] for s in DISCOVERY if (s, 'main') in v5]
        c8 = [100 * v5[(s, 'main')]['hidden_S'] for s in CONFIRM if (s, 'main') in v5]
        diff = (st.mean(d4) - st.mean(c8)) if d4 and c8 else None
        se_diff = (np.sqrt(np.var(d4, ddof=1) / len(d4) + np.var(c8, ddof=1) / len(c8))
                   if d4 and c8 and len(d4) > 1 and len(c8) > 1 else None)
        ci_diff = ([diff - 1.96 * se_diff, diff + 1.96 * se_diff]
                   if diff is not None and se_diff is not None else None)
        out['H_B'][b] = {'discovery4_main_hidden_S_pct': round(st.mean(d4), 3) if d4 else None,
                         'discovery4_by_seed': {str(s): round(v, 4) for s, v in zip(DISCOVERY, d4)},
                         'confirm8_main_hidden_S_pct': round(st.mean(c8), 3) if c8 else None,
                         'confirm8_by_seed': {str(s): round(v, 4) for s, v in zip(CONFIRM, c8)},
                         'inflation_pp': round(diff, 3) if diff is not None else None,
                         'inflation_approx95ci_pp': [round(x, 3) for x in ci_diff] if ci_diff else None,
                         'criterion_ge_20pp': bool(diff >= MARGIN_PP) if diff is not None else None,
                         'status': 'DESCRIPTIVE_ONLY (no alpha/power fixed in prereg)'}
        out['auxiliary'][b] = {
            'oracle_hidden_S_pct': round(st.mean(100 * v5[(s, 'oracle')]['hidden_S'] for s in CONFIRM
                                                 if (s, 'oracle') in v5), 3),
            'main_hidden_L_pct': round(st.mean(100 * v5[(s, 'main')]['hidden_L'] for s in CONFIRM
                                               if (s, 'main') in v5), 3),
            'main_neither_ok_pct': round(st.mean(100 * v5[(s, 'main')]['neither_ok'] for s in CONFIRM
                                                 if (s, 'main') in v5), 3),
            'main_order_swap_S_pct': round(st.mean(100 * v5[(s, 'main')]['order_swap_S'] for s in CONFIRM
                                                   if (s, 'main') in v5), 3),
        }
    out['H_B']['replicated_across_bases'] = all(
        out['H_B'][b]['criterion_ge_20pp'] is True for b in BASES)
    out['H_A']['both_bases_confirmed'] = all(out['H_A'][b]['pass'] for b in BASES)

    p = RES / 'ABLATION_ANALYSIS.json'
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
