#!/usr/bin/env python3
"""Preregistered counterbalance analysis (Loop C): 10 two-template subsets vs 5-template V5."""
import itertools
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'results'
CONFIRM = [601, 701, 809, 907, 1009, 1103, 1201, 1307]
PAIRS = list(itertools.combinations(range(1, 6), 2))


def main():
    v5 = {}
    for line in (RES / 'ablation_3B_v5_iso.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if r['arm'] == 'main' and r['seed'] in CONFIRM:
            v5[r['seed']] = r['hidden_S']
    assert len(v5) == len(CONFIRM)
    M = 100 * st.mean(v5.values())

    subs = {}
    for a, b in PAIRS:
        f = RES / f'counterbalance_3B_v{a}{b}_iso.jsonl'
        rows = {json.loads(l)['seed']: json.loads(l) for l in f.read_text(encoding='utf-8').splitlines() if l.strip()}
        assert set(rows) == set(CONFIRM), f'{f.name}: {sorted(rows)}'
        for r in rows.values():
            assert r['isolation_meta']['init_pairs'] == r['isolation_meta']['edit_pairs'] == 36
            assert r['isolation_meta']['edit_distinct'] == 18
        m_ab = {s: 100 * rows[s]['hidden_S'] for s in CONFIRM}
        subs[f'v{a}+v{b}'] = {
            'mean_pct': round(st.mean(m_ab.values()), 3),
            'by_seed': {str(s): round(v, 4) for s, v in m_ab.items()},
            'mean_gap_V5_minus_subset_pp': round(st.mean(v5[s] - m_ab[s] for s in CONFIRM) * 100, 3),
            'n_seeds_V5_gt_subset': sum(v5[s] > m_ab[s] for s in CONFIRM),
            'hidden_L_pct': round(100 * st.mean(rows[s]['hidden_L'] for s in CONFIRM), 3),
            'neither_ok_pct': round(100 * st.mean(rows[s]['neither_ok'] for s in CONFIRM), 3),
        }
    means = [x['mean_pct'] for x in subs.values()]
    best_key = max(subs, key=lambda k: subs[k]['mean_pct'])
    worst_key = min(subs, key=lambda k: subs[k]['mean_pct'])
    mean_ab = st.mean(means)
    M_minus_max = M - subs[best_key]['mean_pct']
    M_minus_mean = M - mean_ab
    if M > subs[best_key]['mean_pct'] and M_minus_mean >= 20.0:
        verdict = 'C1_DIVERSITY_COVERAGE_SUPPORTED'
    elif subs[best_key]['mean_pct'] >= M:
        verdict = 'C2_TEMPLATE_IDENTITY_OR_REPEATS_SUFFICE'
    else:
        verdict = 'C3_MIXED_NO_CAUSAL_ATTRIBUTION'
    out = {
        'V5_mean_pct': round(M, 3), 'V5_by_seed': {str(s): round(100 * v, 4) for s, v in v5.items()},
        'n_subsets': len(subs), 'subsets': subs,
        'subset_mean_distribution': {'min': round(min(means), 3), 'median': round(st.median(means), 3),
                                     'max': round(max(means), 3), 'mean': round(mean_ab, 3),
                                     'sd': round(st.stdev(means), 3)},
        'best_subset': best_key, 'worst_subset': worst_key,
        'V5_minus_best_subset_pp': round(M_minus_max, 3),
        'V5_minus_mean_of_subsets_pp': round(M_minus_mean, 3),
        'n_subsets_below_V5': sum(x['mean_pct'] < M for x in subs.values()),
        'prereg_verdict': verdict,
        'statistical_boundary': ('10 subsets share templates and are NOT independent; C1/C2/C3 are '
                                 'conservative descriptive counterbalance criteria, NOT multiplicity-controlled '
                                 'significance tests. No cross-base or natural-question generalization claimed.'),
    }
    p = RES / 'COUNTERBALANCE_ANALYSIS.json'
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
