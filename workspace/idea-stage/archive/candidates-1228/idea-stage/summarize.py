"""Recompute seed-weighted percentages and H / J components without torch."""
from collections import defaultdict
import json
import random
from pathlib import Path
from statistics import mean


def summarize(rows, seeds):
    groups = defaultdict(list)
    for x in rows:
        if x['seed'] in seeds:
            groups[x['task'], x['method'], x['seed']].append(x)

    def scores(task, method, metric):
        values = []
        for s in seeds:
            block = groups[task, method, s]
            if method.endswith(('_disjoint','_overlap')):
                ids = [i for r in block if r['arm'] == 0 for i in r['block']]
                assert len(ids) == len(set(ids)) > 0
                alt = method.split('_')[0] + ('_overlap' if method.endswith('_disjoint') else '_disjoint')
                assert sorted(ids) == sorted(i for r in groups[task, alt, s] if r['arm']==0 for i in r['block'])
            else:
                assert len(block) == (4 if task == 'A' else 48 if method.endswith('isolated') else 2)
            values.append(100 * mean(r[metric] for r in block))
        return values

    for t, m in sorted({(t, m) for t, m, _ in groups}):
        fields = ('direct', 'hidden', 'any_old', 'blind')
        fields += ('old_choice',) if t == 'A' else ('same', 'diff', 'excess', 'other_subject')
        out = {k: round(mean(scores(t, m, k)), 4) for k in fields}
        if t == 'A' and m in ('single', 'push'):
            u = scores(t, m, 'old_choice')
            v = scores(t, 'cross_' + m, 'old_choice')
            h = [(a+b-100)/2 for a, b in zip(u,v)]
            j = [(a-b)/2 for a, b in zip(u,v)]
            out.update(H=round(mean(h),4), J=round(mean(j),4),
                       H_positive=sum(a>0 for a in h), J_positive=sum(a>0 for a in j))
        if m.endswith('_fixed'):
            out['diff_also_edited'] = sum(r['diff_also_edited'] for s in seeds for r in groups[t,m,s])
        out['by_seed'] = [round(v, 3) for v in scores(t, m, fields[4] if t == 'A' else 'excess')]
        print(t, m, json.dumps(out))

    # Paired resampling of whole seeds, keeping all arms and fields together.
    def report(name, effects):
        rng = random.Random(1228)
        samples = sorted(mean(rng.choices(effects, k=len(effects))) for _ in range(10000))
        print(name, round(mean(effects), 4), 'seed bootstrap 95%', round(samples[249], 4),
              round(samples[9749], 4), 'positive', sum(v > 0 for v in effects), '/', len(seeds))
    write = scores('A', 'write', 'old_choice')
    push = scores('A', 'push', 'old_choice')
    cross = scores('A', 'cross_push', 'old_choice')
    report('A aligned push minus write', [a-b for a,b in zip(push, write)])
    report('A H push minus write', [(a+c)/2-b for a,c,b in zip(push,cross,write)])
    for mode in ['fixed', 'isolated','overlap','disjoint']:
        base = scores('B', 'write_'+mode, 'excess')
        pair = scores('B', 'paired_'+mode, 'excess')
        report('B write minus paired '+mode, [a-b for a,b in zip(base,pair)])


if __name__ == '__main__':
    with Path(__file__).with_name('pilot_results.jsonl').open() as f:
        rows = list(map(json.loads, f))
    for seeds in ((17, 23, 41, 59, 83), tuple(range(101,111))):
        print('Seeds', seeds)
        summarize(rows, seeds)
