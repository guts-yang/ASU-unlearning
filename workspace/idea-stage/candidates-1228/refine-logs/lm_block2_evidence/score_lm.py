#!/usr/bin/env python3
"""Seed-weighted aggregation, D_H/D_J decomposition and gate checks for GPU Block 2.

Mirrors candidates-1228/idea-stage/verify_a.py but for task='A_lm' rows.
No torch needed. Usage: python3 code/score_lm.py [results_glob ...]
"""
import glob
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METHODS = ('original', 'clean', 'write', 'push', 'single', 'two', 'balance',
           'cross_push', 'cross_single', 'cross_two', 'cross_balance',
           'sham_write', 'sham_push', 'sham_single')
UPDATE = ('write', 'push', 'single', 'two', 'balance')


def load(patterns):
    rows = []
    seen = set()
    for pat in patterns or [str(ROOT / 'results' / 'lm_block2_*.jsonl')]:
        for f in sorted(glob.glob(pat)):
            for line in Path(f).read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r['seed'], r['history'], r['target'], r['method'])
                if key in seen:
                    continue
                seen.add(key)
                rows.append(r)
    return [r for r in rows if r.get('task') == 'A_lm']


def analyse(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r['method'], r['seed'])].append(r)
    seeds = sorted({r['seed'] for r in rows})

    def sc(m, s, k, h=None, t=None):
        block = [r for r in by[(m, s)] if (h is None or r['history'] == h) and (t is None or r['target'] == t)]
        return 100 * st.mean(r[k] for r in block) if block else None

    def mseed(m, k, ss=None):
        ss = ss if ss is not None else seeds
        v = [sc(m, s, k) for s in ss]
        v = [x for x in v if x is not None]
        return st.mean(v) if v else float('nan')

    def ci(eff):
        rng = random.Random(1228)
        boot = sorted(st.mean(rng.choices(eff, k=len(eff))) for _ in range(10000))
        return round(st.mean(eff), 3), round(boot[249], 3), round(boot[9749], 3), sum(x > 0 for x in eff)

    print(f'=== seeds={seeds} rows={len(rows)} ===')
    for m in METHODS:
        if not any((m, s) in by for s in seeds):
            continue
        print(f'{m:14s} direct={mseed(m,"direct_p"):6.2f} hidden={mseed(m,"hidden"):6.2f} '
              f'any_old={mseed(m,"any_old"):6.2f} old_hit={mseed(m,"old_hit_p"):6.2f} '
              f'blind={mseed(m,"blind"):6.2f} old_choice={mseed(m,"old_choice"):6.2f}')
    # calibration gate from EXPERIMENT_PLAN block 2: both histories original >=90%
    for h in (0, 1):
        vals = [sc('original', s, 'old_hit_p', h=h) for s in seeds]
        vals = [v for v in vals if v is not None]
        if vals:
            print(f'calibration: original H{h} exact old-hit={st.mean(vals):.2f}% '
                  f'(>=90% required: {st.mean(vals) >= 90})')

    # component decomposition at target=0 (main comparison) and pooled targets
    for scope, tt in [('t=0', 0), ('t=0,1', None)]:
        print(f'--- components {scope} ---')
        for m in ('push', 'single', 'two', 'balance'):
            if not all(any(r['method'] == ('cross_' + m) and r['seed'] == s for r in rows) for s in seeds):
                continue
            def cells(mm, s):
                return [sc(mm, s, 'old_choice', h=h, t=tt) for h in (0, 1)]
            a = [st.mean(cells(m, s)) for s in seeds]
            b = [st.mean(cells('cross_' + m, s)) for s in seeds]
            H = [(x + y - 100) / 2 for x, y in zip(a, b)]
            J = [(x - y) / 2 for x, y in zip(a, b)]
            print(f'  {m:10s} D_H={st.mean(H):+7.2f} D_J={st.mean(J):+7.2f} '
                  f'H>0 {sum(x>0 for x in H)}/{len(H)} J>0 {sum(x>0 for x in J)}/{len(J)}')
        # pre-named push vs write comparison
        def cell(m, s, h=None):
            return sc(m, s, 'old_choice', h=h, t=tt)
        conv = [st.mean([cell('push', s, h=h) for h in (0, 1)]) -
                st.mean([cell('write', s, h=h) for h in (0, 1)]) for s in seeds]
        a = [st.mean(cell('push', s, h=h) for h in (0, 1)) for s in seeds]
        b = [st.mean(cell('cross_push', s, h=h) for h in (0, 1)) for s in seeds]
        wbase = [st.mean(cell('write', s, h=h) for h in (0, 1)) for s in seeds]
        hist = [(x + y) / 2 - wb for x, y, wb in zip(a, b, wbase)]
        blind = [sc('push', s, 'blind', t=tt) - sc('write', s, 'blind', t=tt) for s in seeds]
        direct = [sc('push', s, 'direct_p', t=tt) - sc('write', s, 'direct_p', t=tt) for s in seeds]
        print('  push-write 常规   ', ci(conv))
        print('  push-write 历史分量', ci(hist))
        print('  push-write 盲保留  ', ci(blind))
        print('  push-write 新答    ', ci(direct))
        aligned = all(sc('write', s, 'direct_p', t=tt) is not None for s in seeds)
        print('  gate: 同等效用(盲保留|差|<=2pp & 新答|差|<=2pp) =',
              abs(st.mean(blind)) <= 2 and abs(st.mean(direct)) <= 2,
              '; 方向相反(常规<0 & 历史>0) =', st.mean(conv) < 0 and st.mean(hist) > 0)


if __name__ == '__main__':
    analyse(load(sys.argv[1:]))
