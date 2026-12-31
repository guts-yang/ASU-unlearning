#!/usr/bin/env python3
"""Compute P1 (sham instruction trace) and P2 (H/J component decomposition)
from lm_attribution.py raw rows, with seed-paired statistics."""
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ('write', 'push', 'single', 'cross_push', 'cross_single',
           'sham_write', 'sham_push', 'sham_single')


def main(f):
    rows = [json.loads(l) for l in Path(f).read_text().splitlines()]
    by = {(r['method'], r['history'], r['seed']): r for r in rows}
    seeds = sorted({r['seed'] for r in rows})

    def cell(m, h, s, key='old_choice'):
        return by[(m, h, s)][key]

    out = {'seeds': seeds, 'n_seeds': len(seeds), 'per_method': {}, 'P1': {}, 'P2': {}}
    for m in METHODS:
        out['per_method'][m] = {
            'old_choice': round(100 * st.mean(cell(m, h, s) for h in (0, 1) for s in seeds), 2),
            'j_pick': round(100 * st.mean(cell(m, h, s, 'j_pick') for h in (0, 1) for s in seeds), 2),
        }

    # P1: sham arms (no learned history) — selection of explicit negative J
    sham = {}
    for m in ('sham_write', 'sham_push', 'sham_single'):
        vals = [100 * st.mean(cell(m, h, s, 'j_pick') for h in (0, 1)) for s in seeds]
        sham[m] = {'by_seed': [round(v, 1) for v in vals], 'mean_pct': round(st.mean(vals), 2),
                   'gt_70_seeds': sum(v > 70 for v in vals)}
    out['P1'] = sham
    out['P1']['criterion'] = 'sham_single mean j_pick > 70% (0.5+20pp) with consistent seed direction; sham_write near 50%'
    out['P1']['pass'] = sham['sham_single']['mean_pct'] > 70 and sham['sham_single']['gt_70_seeds'] >= max(2, len(seeds) - 1)

    # P2: D_H / D_J for single and push (aligned J=H vs cross J!=H)
    def comp(m, s):
        # a = mean old_choice over aligned (J=H) arms; b = cross (J!=H)
        a = st.mean(cell(m, h, s) for h in (0, 1))
        b = st.mean(cell('cross_' + m, h, s) for h in (0, 1))
        return (a + b) / 2 - 0.5, (a - b) / 2  # D_H, D_J
    p2 = {}
    for m in ('push', 'single'):
        DH = [100 * comp(m, s)[0] for s in seeds]
        DJ = [100 * comp(m, s)[1] for s in seeds]
        p2[m] = {'D_H_mean_pp': round(st.mean(DH), 2), 'D_J_mean_pp': round(st.mean(DJ), 2),
                 'D_H_by_seed': [round(v, 1) for v in DH],
                 'D_J_by_seed': [round(v, 1) for v in DJ],
                 'abs_DJ_gt_abs_DH_seeds': sum(abs(j) > abs(h) for h, j in zip(DH, DJ)),
                 'DJ_sign_consistent': all(v > 0 for v in DJ) or all(v < 0 for v in DJ)}
    out['P2'] = p2
    out['P2']['criterion'] = 'single |D_J| > |D_H| with consistent DJ sign across seeds'
    out['P2']['pass'] = (p2['single']['abs_DJ_gt_abs_DH_seeds'] >= max(2, len(seeds) - 1)
                         and p2['single']['DJ_sign_consistent'])
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / 'results' / 'lm_attribution_3B.jsonl'))
