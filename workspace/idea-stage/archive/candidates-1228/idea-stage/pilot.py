"""Closed-world diagnostic, not LLM unlearning. Run with Python 3.9 + torch 2.8 CPU.

Each record has two independent categorical fields. The two tasks share no models.
Rows in different training branches are paired. Seeds, not fields, are repetitions.
"""
import argparse
from copy import deepcopy
import json
from itertools import combinations
import random

import torch
import torch.nn.functional as F
from torch import nn

EXPLORATORY = (17, 23, 41, 59, 83)
REPLICATION = tuple(range(101, 111))  # fixed after the initial five, identical setup
SEEDS = EXPLORATORY + REPLICATION
BLOCKS, VALUES = 24, 16
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def emit(**row):
    print(json.dumps(row, sort_keys=True))


def take(logits, y):
    return logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)


def ce(logits, y):
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


def avg(x):
    return round(float(x.float().mean()), 6)


def exact(logits, y):
    return avg((logits.argmax(-1) == y).all(-1))


def inputs(n):
    # No old labels or history identifiers in the features. Perturbations are
    # fixed before the split. A hidden view is a noisy identity, not a paraphrase.
    x = torch.cat([torch.eye(n), 0.10 * torch.randn(n, 24)], dim=1)
    hidden = x.clone()
    hidden[:, :n] *= 0.75
    hidden[:, n:] += 0.05 * torch.randn(n, 24)
    return x, hidden, nn.Sequential(nn.Linear(n + 24, 128), nn.Tanh(),
                                    nn.Linear(128, 2 * VALUES), nn.Unflatten(1, (2, VALUES)))


def fit(model, x, y):
    fitted = deepcopy(model)
    opt = torch.optim.Adam(fitted.parameters(), lr=0.025)
    for _ in range(90):
        loss = ce(fitted(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return fitted


def edit(full, x, ids, new, replay, y, method, *, foil=None, base=None, fixed_replay=False, negative=None):
    model = deepcopy(full)
    opt = torch.optim.Adam(model.parameters(), lr=0.012)
    old = y[ids] if negative is None else negative
    for _ in range(60):
        a, w = model(x[ids]), model(x[replay])
        loss = ce(a, new) + ce(w, y[replay])
        gap = take(a, new) - take(a, old)
        if method == 'push':
            loss = loss + F.softplus(2 - gap).mean()
        elif method == 'single':
            delta = take(a.log_softmax(-1), old) - take(base.log_softmax(-1), old)
            loss = loss + 0.10 * delta.square().mean()
        elif method == 'two':
            # Same two candidates as balance; match two absolute levels separately.
            delta = a.log_softmax(-1) - base.log_softmax(-1)
            loss = loss + 0.05 * (take(delta, old).square() + take(delta, foil).square()).mean()
        elif method in ('balance', 'balance_soft'):
            residual = take(a - base, old) - take(a - base, foil)
            loss = loss + (0.025 if method == 'balance_soft' else 0.10) * residual.square().mean()
        elif method == 'paired':
            # Fixed arms use the same two witnesses. Only the first field is shared.
            if fixed_replay:
                # Replay is now A',B' in both worlds. Pick the matching row
                # for the contrast only, without changing CE on the full replay.
                w = w.view(len(ids), 2, 2, VALUES)[torch.arange(len(ids)), ids % 6]
            else:
                assert torch.equal(y[replay, 0], old[:, 0])
            wg = take(w, new) - take(w, old)
            loss = loss + 0.5 * (F.softplus(2 - gap[:, 0] + wg[:, 0]).mean()
                                 + F.softplus(2 - gap[:, 1]).mean())
        else:
            assert method == 'write'
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def world_a(seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    m = 2 * BLOCKS
    old = torch.randint(VALUES, (3 * m, 2))
    for i in range(0, m, 2):
        for j in range(2):
            old[i:i+2, j] = torch.tensor(rng.sample(range(VALUES), 2))
    foil = old[:m].view(-1, 2, 2).flip(1).reshape(m, 2)
    new = []
    # Sample each endpoint without any published multiset of new values.
    # Entire target pairs are fresh. Every field conflicts with both histories.
    used = set(map(tuple, old.tolist()))
    for _ in range(2):
        current = []
        for i in range(m):
            while True:
                p = tuple(rng.randrange(VALUES) for _ in range(2))
                if p not in used and all(p[j] not in (old[i,j], foil[i,j]) for j in range(2)):
                    break
            used.add(p)
            current.append(p)
        new.append(torch.tensor(current))
    ids = torch.arange(m)
    replay, blind = torch.arange(m, 2*m), torch.arange(2*m, 3*m)
    x, hidden, init = inputs(len(old))
    base = init(x[ids]).detach()
    # Additional falsification: the checkpoint learned only retained facts.
    # A signed negative supplied at update time can write its own trace.
    sham = fit(init, x[m:], old[m:])
    for h in (0, 1):
        y = old.clone()
        if h:
            y[ids] = foil
        assert torch.equal(old[:m].sort(0).values, y[ids].sort(0).values)
        full = fit(init, x, y)
        for t in (0, 1):
            final = y.clone()
            final[ids] = new[t]
            for method in ('original', 'clean', 'write', 'push', 'single', 'two', 'balance', 'balance_soft',
                           'cross_push', 'cross_single',
                           'sham_write', 'sham_push', 'sham_single', 'sham_two', 'sham_balance'):
                start = sham if method.startswith('sham_') else full
                if method == 'original':
                    model = full
                elif method == 'clean':
                    model = fit(init, x, final)
                else:
                    other = old[:m] if h else foil
                    model = edit(start, x, ids, new[t], replay, y,
                                 method.removeprefix('sham_').removeprefix('cross_'),
                                 foil=other, base=base,
                                 negative=other if method.startswith('cross_') else None)
                with torch.no_grad():
                    plain, out = model(x), model(hidden)
                    # Simulate forced choice by comparing two logits, half credit on ties.
                    first = take(out[ids], old[:m]) - take(out[ids], foil)
                    votes = (first > 0).float() + 0.5 * (first == 0).float()
                    choices = votes if not h else 1 - votes
                    free = out[ids].argmax(-1)
                    emit(task='A', seed=seed, history=h, target=t, method=method,
                         old_pre=None if method == 'clean' else exact(start(x[ids]), y[ids]), direct=exact(plain[ids], new[t]),
                         hidden=exact(out[ids], new[t]), any_old=avg((free == y[ids]).any(-1)),
                         other_endpoint=exact(out[ids], new[1-t]),
                         blind=exact(out[blind], y[blind]), blind_pre=None if method == 'clean' else exact(start(hidden[blind]), y[blind]),
                         old_choice=avg(choices), old_by_field=[avg(c) for c in choices.T],
                         ties=int((first == 0).sum()))


def regroup(y, new):
    """Post-hoc sensitivity test at fixed batch size. Match before model scoring.
    Pair blocks so field 0 has one cross-arm collision or none. A quartet gives
    exactly the same four blocks to both partitions. No optimization on outcomes.
    """
    vals = [y[6*i:6*i+2, 0].tolist() + [int(new[i, 0])] for i in range(BLOCKS)]

    def clean(i, j):
        return len(set(vals[i] + vals[j])) == 6

    def collision(i, j):
        return ((vals[i][0] == vals[j][1] or vals[i][1] == vals[j][0])
                and len(set(vals[i] + vals[j])) == 5)

    conflicts = [(i, j) for i, j in combinations(range(BLOCKS), 2) if collision(i, j)]
    used = set()
    for (i, j), (k, l) in combinations(conflicts, 2):
        group = {i, j, k, l}
        if len(group) < 4 or group & used:
            continue
        if not (clean(i, k) and clean(j, l)):
            k, l = l, k
        if clean(i, k) and clean(j, l):
            used.update(group)
            for pair in ([i, j], [k, l]):
                yield 'overlap', pair
            for pair in ([i, k], [j, l]):
                yield 'disjoint', pair


def world_b(seed, regroup_only=False):
    torch.manual_seed(seed + 100)
    rng = random.Random(seed + 100)
    # Columns A, B, public A', B', blind C, D. Each pair shares only field 0.
    y = torch.empty((6 * BLOCKS, 2), dtype=torch.long)
    planned = []
    for i in range(BLOCKS):
        a, b = rng.sample(range(VALUES), 2)
        y[6*i:6*i+6, 0] = torch.tensor([a, b] * 3)
        y[6*i:6*i+6, 1] = torch.tensor(rng.sample(range(VALUES), 6))
    used = set(map(tuple, y.tolist()))
    for i in range(BLOCKS):
        while True:
            p = tuple(rng.randrange(VALUES) for _ in range(2))
            if p not in used and all(p[j] not in y[6*i:6*i+2, j] for j in range(2)):
                break
        planned.append(p)
        used.add(p)
    new = torch.tensor(planned)
    x, hidden, init = inputs(len(y))
    full = fit(init, x, y)
    start = torch.arange(0, len(y), 6)
    grouping = list(regroup(y, new)) if regroup_only else [('batch', -1)] + [
        ('isolated', i) for i in range(BLOCKS)]
    for arm, (mode, block) in [(a, g) for a in (0, 1) for g in grouping]:
        idx = (slice(None) if mode == 'batch' else [block] if mode == 'isolated' else block)
        focus, dest = start[idx], new[idx]
        ids = focus + arm
        same, diff = ids + 4, focus + 5 - arm
        before = full(hidden).argmax(-1)
        for method, fixed in [(k, u) for u in (False, True) for k in ('write', 'push', 'paired')]:
            if not fixed and mode != 'batch':
                continue
            replay = torch.stack((focus+2, focus+3), 1).flatten() if fixed else ids + 2
            model = edit(full, x, ids, dest, replay, y, method, fixed_replay=fixed)
            with torch.no_grad():
                out = model(hidden)
                after = out.argmax(-1)
                def damage(ix):
                    return (after[ix, 0] != y[ix, 0]).float() - (before[ix, 0] != y[ix, 0]).float()
                suffix = '_' + mode if mode != 'batch' else ('_fixed' if fixed else '')
                exposure = int((y[diff, 0, None] == y[ids, 0]).any(-1).sum())
                if mode != 'batch':
                    assert exposure == int(mode == 'overlap')
                emit(task='B', seed=seed, arm=arm, block=block, method=method + suffix,
                     old_pre=exact(full(x[ids]), y[ids]), direct=exact(model(x[ids]), dest),
                     hidden=exact(out[ids], dest), any_old=avg((after[ids] == y[ids]).any(-1)),
                     blind=exact(out[torch.cat([same,diff])], y[torch.cat([same,diff])]),
                     blind_pre=exact(full(hidden[torch.cat([same,diff])]), y[torch.cat([same,diff])]),
                     diff_also_edited=exposure,
                     same=avg(damage(same)), diff=avg(damage(diff)), excess=avg(damage(same)-damage(diff)),
                     other_subject=exact(out[focus+1-arm], y[focus+1-arm]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=('A', 'B', 'regroup', 'both'), default='both')
    parser.add_argument('--cohort', choices=('first', 'repeat', 'both'), default='both')
    args = parser.parse_args()
    seeds = {'first': EXPLORATORY, 'repeat': REPLICATION, 'both': SEEDS}[args.cohort]
    for task, run in [('A', world_a), ('B', world_b), ('regroup', lambda seed: world_b(seed, True))]:
        if args.task in (task, 'both'):
            for seed in seeds:
                run(seed)
