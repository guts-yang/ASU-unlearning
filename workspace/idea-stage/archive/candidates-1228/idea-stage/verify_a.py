"""A 方向核验：从 pilot_results.jsonl 复算结构约束、诊断信号与训练门槛。

仅用标准库。在 idea-stage/ 下运行 python3 verify_a.py。
判据来自 ../idea-stage/IDEA_REPORT.md 的「先导判据」与
../refine-logs/FINAL_PROPOSAL.md 第 6 节的决策条件。
"""
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

FIRST = (17, 23, 41, 59, 83)
REPEAT = tuple(range(101, 111))
ALL = FIRST + REPEAT
METHODS = ('original', 'clean', 'write', 'push', 'single', 'two', 'balance',
           'balance_soft', 'cross_push', 'cross_single', 'sham_write',
           'sham_push', 'sham_single', 'sham_two', 'sham_balance')
UPDATE = ('write', 'push', 'single', 'two', 'balance', 'balance_soft')


def load():
    rows = [json.loads(l) for l in Path(__file__).with_name('pilot_results.jsonl').open()
            if json.loads(l)['task'] == 'A']
    groups = defaultdict(list)
    for r in rows:
        groups[(r['method'], r['seed'])].append(r)
    return groups


def score(groups, method, seed, key):
    block = groups[(method, seed)]
    return 100 * st.mean(r[key] for r in block) if block else None


def mean(groups, method, seeds, key):
    vals = [score(groups, method, s, key) for s in seeds]
    vals = [v for v in vals if v is not None]
    return st.mean(vals) if vals else float('nan')


def ci(effects):
    rng = random.Random(1228)
    boot = sorted(st.mean(rng.choices(effects, k=len(effects))) for _ in range(10000))
    return round(st.mean(effects), 3), round(boot[249], 3), round(boot[9749], 3)


def checks(groups):
    """结构完整性：四格齐全、洁净与无史负控落在机会值、任务完成且旧值不外露。"""
    issues = []
    for s in ALL:
        for m in METHODS:
            if len(groups[(m, s)]) != 4:
                issues.append(f'seed={s} method={m} 行数={len(groups[(m, s)])} != 4')
    # clean 与不使用负例的无史伪删除臂应落在机会值；sham_push / sham_single
    # 是「删除指令本身留下痕迹」的反例臂，预期偏离 50%，不纳入零对照。
    for m in ('clean', 'sham_write', 'sham_two', 'sham_balance'):
        vals = [score(groups, m, s, 'old_choice') for s in ALL]
        if any(abs(v - 50.0) > 1e-6 for v in vals):
            issues.append(f'{m} 的无史对照未按机会值 50% 对齐: {vals}')
    for m in ('sham_push', 'sham_single'):
        dev = [abs(score(groups, m, s, 'old_choice') - 50) for s in ALL]
        if min(dev) < 10:
            issues.append(f'{m} 的指令痕迹反例未见 >=10pp 偏离: {dev}')
    for m in UPDATE:
        direct = mean(groups, m, ALL, 'direct')
        if direct < 99.0:
            issues.append(f'{m} 新答直接命中 {direct:.2f}% < 99%')
    for m in ('write', 'push', 'two', 'balance', 'balance_soft'):
        leak = mean(groups, m, ALL, 'any_old')
        if leak > 2.0:
            issues.append(f'{m} 旧值自由暴露 {leak:.2f}% > 2%')
    return issues


def components(groups, method, seeds):
    pairs = [(score(groups, method, s, 'old_choice'), score(groups, 'cross_' + method, s, 'old_choice'))
             for s in seeds if score(groups, 'cross_' + method, s, 'old_choice') is not None]
    H = [(a + b - 100) / 2 for a, b in pairs]
    J = [(a - b) / 2 for a, b in pairs]
    return H, J


def report(groups, label, seeds):
    print(f'\n=== {label} ({len(seeds)} 种子) ===')
    for m in ('write', 'push', 'single', 'two', 'balance', 'balance_soft',
              'cross_push', 'cross_single', 'sham_push', 'sham_single'):
        if mean(groups, m, seeds, 'old_choice') != mean(groups, m, seeds, 'old_choice'):
            continue
        print(f'{m:14s} old_choice={mean(groups, m, seeds, "old_choice"):6.2f} '
              f'blind={mean(groups, m, seeds, "blind"):6.2f} '
              f'direct={mean(groups, m, seeds, "direct"):6.2f} '
              f'any_old={mean(groups, m, seeds, "any_old"):5.2f}')
    for m in ('push', 'single'):
        H, J = components(groups, m, seeds)
        if H:
            print(f'{m:14s} D_H={st.mean(H):+6.2f} D_J={st.mean(J):+6.2f} '
                  f'H>0 {sum(v > 0 for v in H)}/{len(H)} J>0 {sum(v > 0 for v in J)}/{len(J)}')
    d = ci([score(groups, 'push', s, 'old_choice') - score(groups, 'write', s, 'old_choice') for s in seeds])
    h_write = [score(groups, 'write', s, 'old_choice') - 50 for s in seeds]
    h_push = components(groups, 'push', seeds)[0]
    h_ci = ci([p - w for p, w in zip(h_push, h_write)])
    print(f'push-write 常规旧选率差 {d[0]:+.3f} pp 95%CI [{d[1]:+.3f},{d[2]:+.3f}]')
    print(f'push-write 历史分量差    {h_ci[0]:+.3f} pp 95%CI [{h_ci[1]:+.3f},{h_ci[2]:+.3f}]')
    print(f'push-write 盲保留差      {ci([score(groups, "push", s, "blind") - score(groups, "write", s, "blind") for s in seeds])}')
    print(f'balance-two 盲保留差     {ci([score(groups, "balance", s, "blind") - score(groups, "two", s, "blind") for s in seeds])}')


def gates(groups, seeds):
    """先导判据：诊断信号（主线）与训练收益（可撤回假设）分开判。"""
    notes = []
    # 诊断信号：新答正确、旧答自由输出低；旧选偏离机会值 >=10pp 且方向一致 >=4/5；干净重训无偏移。
    ok = checks(groups)
    write_dev = [score(groups, 'write', s, 'old_choice') - 50 for s in seeds]
    consistent = sum(v >= 10 for v in write_dev) >= 4 * len(seeds) / 5
    clean_flat = all(abs(score(groups, 'clean', s, 'old_choice') - 50) < 1e-6 for s in seeds)
    H_push, J_push = components(groups, 'push', seeds)
    H_single, J_single = components(groups, 'single', seeds)
    cross_flip = (sum(a > b + 10 for a, b in
                      zip([score(groups, 'cross_push', s, 'old_choice') for s in seeds],
                          [score(groups, 'push', s, 'old_choice') for s in seeds])) >= 4 * len(seeds) / 5
                  and sum(a < b - 10 for a, b in
                          zip([score(groups, 'cross_single', s, 'old_choice') for s in seeds],
                              [score(groups, 'single', s, 'old_choice') for s in seeds])) >= 4 * len(seeds) / 5)
    diag_pass = not ok and consistent and clean_flat and cross_flip and bool(H_push) and bool(H_single)
    notes.append(f'诊断信号: {"PASS" if diag_pass else "FAIL"} '
                 f'(write偏离>=10pp {sum(v >= 10 for v in write_dev)}/{len(seeds)}, '
                 f'clean=50% {clean_flat}, 交叉翻转 {cross_flip})')
    # 训练收益：相对最强同信息基线 two，绝对历史偏移减少 >=5pp，且新答与盲保留下降 <=2pp。
    shift = lambda m: abs(mean(groups, m, seeds, 'old_choice') - 50)
    gain_two = shift('two') - shift('balance')
    blind_drop = mean(groups, 'two', seeds, 'blind') - mean(groups, 'balance', seeds, 'blind')
    direct_drop = mean(groups, 'two', seeds, 'direct') - mean(groups, 'balance', seeds, 'direct')
    train_pass = gain_two >= 5 and blind_drop <= 2 and direct_drop <= 2
    notes.append(f'训练收益(balance vs two): {"PASS" if train_pass else "FAIL"} '
                 f'(绝对偏移减少 {gain_two:+.2f} pp, 盲保留下降 {blind_drop:+.2f} pp, '
                 f'新答下降 {direct_drop:+.2f} pp)')
    return diag_pass, train_pass, notes


def claim_checks(groups):
    """逐条核验 FINAL_PROPOSAL.md 第 7 节数值表中的每一项声称。

    此处只核可从 pilot_results.jsonl 复算的项；环境容差（3 行 <=0.0104）与
    文献标识（33 条 / 30 arXiv / 3 Crossref）须由各自的复放命令与核验日志单独证实，
    本脚本不覆盖，故不声称"一键复算全部"。
    """
    rows = []
    def check(name, ok, got):
        rows.append((name, bool(ok), got))

    seeds = ALL
    # 任务完成与自由旧值暴露
    direct = {m: mean(groups, m, seeds, 'direct') for m in UPDATE}
    check('全部更新臂 direct=100%', all(abs(v - 100) < 1e-6 for v in direct.values()),
          {m: round(v, 2) for m, v in direct.items()})
    leak = {m: round(mean(groups, m, seeds, 'any_old'), 4)
            for m in ('write', 'push', 'two', 'balance', 'balance_soft')}
    check('主更新臂 any_old <=2%', max(leak.values()) <= 2.0, leak)
    # 零对照：按 (method,seed) 四行均值
    nulls = {m: [round(score(groups, m, s, 'old_choice'), 4) for s in seeds]
             for m in ('clean', 'sham_write', 'sham_two', 'sham_balance')}
    check('零对照 15 种子四行均值精确 50%',
          all(abs(v - 50) < 1e-6 for vals in nulls.values() for v in vals), 'all==50.0')
    # 指令痕迹反例
    sham = {m: round(mean(groups, m, seeds, 'old_choice'), 2)
            for m in ('sham_push', 'sham_single')}
    check('sham_push/sham_single 偏离 >=10pp',
          all(abs(v - 50) >= 10 for v in sham.values()), sham)
    # 偏离机会值计数（全 15 种子）
    dev = {m: [score(groups, m, s, 'old_choice') - 50 for s in seeds]
           for m in ('write', 'push', 'single')}
    cnt = {m: sum(v >= 10 for v in vals) for m, vals in dev.items()}
    check('write/push/single 偏离 >=10pp 计数 (15/13/15)',
          cnt == {'write': 15, 'push': 13, 'single': 15}, cnt)
    # 偏离机会值的确切均值（15 种子）
    dev_mean = {m: round(st.mean(dev[m]), 2) for m in dev}
    check('write/push/single 偏离均值 +22.10/+12.66/+48.63',
          dev_mean == {'write': 22.10, 'push': 12.66, 'single': 48.63}, dev_mean)
    two_plus = {s: v for s, v in zip(seeds, dev['push']) if 0 < v < 10}
    check('push 另 2 种子为 +9.64pp',
          len(two_plus) == 2 and all(abs(v - 9.64) < 0.01 for v in two_plus.values()),
          {s: round(v, 2) for s, v in two_plus.items()})
    # 交叉翻转：分队列分别断言首轮 5/5 与追加 10/10
    def flips(ss):
        return (sum(score(groups, 'cross_push', s, 'old_choice')
                    > score(groups, 'push', s, 'old_choice') + 10 for s in ss),
                sum(score(groups, 'cross_single', s, 'old_choice')
                    < score(groups, 'single', s, 'old_choice') - 10 for s in ss))
    check('交叉翻转 首轮 push/single 5/5', flips(FIRST) == (5, 5), flips(FIRST))
    check('交叉翻转 追加 push/single 10/10', flips(REPEAT) == (10, 10), flips(REPEAT))
    H_push, J_push = components(groups, 'push', seeds)
    H_single, J_single = components(groups, 'single', seeds)
    check('15/15 种子 D_H>0 (push & single)',
          sum(v > 0 for v in H_push) == 15 and sum(v > 0 for v in H_single) == 15,
          {'push': sum(v > 0 for v in H_push), 'single': sum(v > 0 for v in H_single)})
    # D_H / D_J 确切均值
    comp = {'push_D_H': round(st.mean(H_push), 2), 'push_D_J': round(st.mean(J_push), 2),
            'single_D_H': round(st.mean(H_single), 2), 'single_D_J': round(st.mean(J_single), 2)}
    check('分量均值 push +23.74/−11.09, single +5.69/+42.93',
          comp == {'push_D_H': 23.74, 'push_D_J': -11.09,
                   'single_D_H': 5.69, 'single_D_J': 42.93}, comp)
    # 训练收益确切数值
    shift = lambda m: abs(mean(groups, m, seeds, 'old_choice') - 50)
    gain = round(shift('two') - shift('balance'), 2)
    check('balance 绝对偏移减少 16.42pp', abs(gain - 16.42) < 0.01, gain)
    # 关键差值与区间
    d_aligned = ci([score(groups, 'push', s, 'old_choice') - score(groups, 'write', s, 'old_choice')
                    for s in seeds])
    h_write = [score(groups, 'write', s, 'old_choice') - 50 for s in seeds]
    d_hist = ci([p - w for p, w in zip(H_push, h_write)])
    d_blind = ci([score(groups, 'push', s, 'blind') - score(groups, 'write', s, 'blind')
                  for s in seeds])
    d_bal = ci([score(groups, 'balance', s, 'blind') - score(groups, 'two', s, 'blind')
                for s in seeds])
    check('push-write 常规 −9.444 [−10.087,−8.802]',
          abs(d_aligned[0] + 9.444) < 0.01 and abs(d_aligned[1] + 10.087) < 0.01
          and abs(d_aligned[2] + 8.802) < 0.01, d_aligned)
    check('push-write 历史分量 +1.641 [+1.059,+2.196]',
          abs(d_hist[0] - 1.641) < 0.01 and abs(d_hist[1] - 1.059) < 0.01
          and abs(d_hist[2] - 2.196) < 0.01, d_hist)
    check('push-write 盲保留 −9.861 [−11.111,−8.681]',
          abs(d_blind[0] + 9.861) < 0.01 and abs(d_blind[1] + 11.111) < 0.01
          and abs(d_blind[2] + 8.681) < 0.01, d_blind)
    check('balance-two 盲保留 −4.444 [−5.104,−3.785]',
          abs(d_bal[0] + 4.444) < 0.01 and abs(d_bal[1] + 5.104) < 0.01
          and abs(d_bal[2] + 3.785) < 0.01, d_bal)
    return rows


def main():
    groups = load()
    issues = checks(groups)
    print('结构核验:', 'PASS' if not issues else 'FAIL')
    for x in issues:
        print('  -', x)
    for label, seeds in [('首轮', FIRST), ('追加复查', REPEAT), ('全部', ALL)]:
        report(groups, label, seeds)
        _, _, notes = gates(groups, seeds)
        for n in notes:
            print(' ', label, n)
    claims = claim_checks(groups)
    print('\n第 7 节数值声称逐条核验:')
    for name, ok, got in claims:
        print(f'  {"PASS" if ok else "FAIL"}  {name}  ->  {got}')
    _, _, verdict = gates(groups, ALL)
    print('\n结论:', ' | '.join(verdict))
    print('按 FINAL_PROPOSAL.md 第 6 节：保留诊断增量（限候选偏好），撤回对称校准损失的算法优越性与同等效用排序反转表述。')
    print('不在本脚本覆盖范围：torch 版本 3 行 <=0.0104 环境容差（用 pilot.py | diff 复放）、文献标识核验日志。')


if __name__ == '__main__':
    main()
