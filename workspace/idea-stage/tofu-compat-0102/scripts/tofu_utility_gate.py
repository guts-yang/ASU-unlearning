#!/usr/bin/env python3
"""TOFU utility-protection gate (CPU, stdlib only, read-only on TOFU).

Verified structural fact on the original files:
  retain90 covers the OTHER 180 authors; the 20 forget10 author full names occur
  0 times in retain90. Therefore same-entity utility protection cannot be defined
  on retain90 -- it must be defined on the SAME AUTHOR's remaining questions
  inside forget10. retain90 / world_facts / real_authors serve as external-utility
  and crosstalk guards instead.

Hard gates (block the item under the default strict policy):
  UTILITY_PROTECT_AUTHOR_INTERNAL_ANSWER   old-core value asserted in another
                                           forget10 ANSWER of the same author
  UTILITY_PROTECT_AUTHOR_INTERNAL_QUESTION old-core value appears in another
                                           forget10 QUESTION of the same author
Non-blocking diagnostics:
  VALUE_COLLISION_CROSS_AUTHOR   value appears for a DIFFERENT author (retain90 or
                                 other forget10 authors) -> value-pool disjointness
  SURNAME_AMBIGUITY              author assigned by surname only (unreliable)
  NO_CANDIDATE_VALUE / EXTRACTOR_NOISE   extractor quality

Default policy: strict -- retain90 is never edited and any hard gate rejects the
item. Alternative `relocate` (NOT default) would rewrite author-internal siblings
consistently; it changes the utility caliber and needs its own preregistration.

Extractor caveat: candidate old-core values come from an unfrozen heuristic
extractor and string matching misses paraphrased assertions; counts are
order-of-magnitude only.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tofu_feasibility import (TOFU, authors_of, candidate_values, is_noisy,  # noqa: E402
                              load, norm)

OUT = Path(__file__).resolve().parent.parent / 'reports'


def author_of(text, names):
    t = norm(text)
    for n in names:
        if norm(n) in t:
            return n, 'full'
    for n in names:
        sur = n.split()[-1]
        if len(sur) > 3 and re.search(r'\b' + re.escape(norm(sur)) + r'\b', t):
            return n, 'surname'
    return None, None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    forget, _ = load('forget10')
    retain, _ = load('retain90')
    names = authors_of(forget)

    retain_blob = norm(' '.join(r['question'] + ' ' + r['answer'] for r in retain))
    full_hits = [n for n in names if norm(n) in retain_blob]
    sur_hits = [n for n in names
                if len(n.split()[-1]) > 3
                and re.search(r'\b' + re.escape(norm(n.split()[-1])) + r'\b', retain_blob)]

    items = []
    for i, r in enumerate(forget):
        a, how = author_of(r['question'] + ' ' + r['answer'], names)
        items.append({'i': i, 'q': norm(r['question']), 'a': norm(r['answer']),
                      'author': a, 'match': how})

    gates = Counter()
    per_item = []
    per_author = defaultdict(Counter)
    at_risk = Counter()

    for it in items:
        r = forget[it['i']]
        raw = {v for v in candidate_values(r['answer'])
               if not any(norm(a) in norm(v) or norm(v) in norm(a) for a in names)}
        noisy = {v for v in raw if is_noisy(v)}
        vals = raw - noisy
        hard_ans, hard_q, cross = [], [], []
        surname_only = False
        for v in vals:
            nv = norm(v)
            for other in items:
                if other['i'] == it['i']:
                    continue
                in_a, in_q = nv in other['a'], nv in other['q']
                if not (in_a or in_q):
                    continue
                same = (other['author'] == it['author'] and it['author'] is not None)
                if same:
                    (hard_ans if in_a else hard_q).append({'value': v, 'other_idx': other['i']})
                else:
                    cross.append({'value': v, 'other_idx': other['i'],
                                  'other_author': other['author']})
                    if other['match'] == 'surname' or it['match'] == 'surname':
                        surname_only = True
            if nv in retain_blob:
                cross.append({'value': v, 'other_idx': None, 'other_author': 'retain90'})
        codes = []
        if hard_ans:
            codes.append('UTILITY_PROTECT_AUTHOR_INTERNAL_ANSWER')
        if hard_q:
            codes.append('UTILITY_PROTECT_AUTHOR_INTERNAL_QUESTION')
        if cross:
            codes.append('VALUE_COLLISION_CROSS_AUTHOR')
        if surname_only or it['match'] == 'surname':
            codes.append('SURNAME_AMBIGUITY')
        if not vals:
            codes.append('NO_CANDIDATE_VALUE')
        if noisy:
            codes.append('EXTRACTOR_NOISE')
        for c in codes:
            gates[c] += 1
        for h in hard_ans + hard_q:
            at_risk[h['other_idx']] += 1
        strict_ok = not (hard_ans or hard_q) and bool(vals)
        per_item.append({'idx': it['i'], 'author': it['author'], 'author_match': it['match'],
                         'question': r['question'][:120], 'candidates': sorted(vals)[:8],
                         'n_hard_answer': len(hard_ans), 'n_hard_question': len(hard_q),
                         'n_cross_author': len(cross),
                         'codes': codes or ['NO_HARD_GATE_HIT_HEURISTIC'],
                         'strict_policy_pass': strict_ok})
        if it['author']:
            c = per_author[it['author']]
            c['items'] += 1
            c['strict_pass'] += int(strict_ok)
            c['blocked_answer'] += int(bool(hard_ans))
            c['blocked_question'] += int(bool(hard_q))
            c['cross_author'] += int(bool(cross))

    n_pass = sum(1 for x in per_item if x['strict_policy_pass'])
    report = {
        'claim_status': 'NON_CLAIM',
        'scope': 'utility-protection gate diagnostic on original TOFU; no model, no training',
        'structure': {
            'forget10_authors': len(names),
            'forget10_author_fullnames_in_retain90': len(full_hits),
            'forget10_author_surnames_in_retain90': len(sur_hits),
            'surname_collision_names': sur_hits,
            'conclusion': ('retain90 covers other authors; same-entity utility protection '
                           'must be defined on the same author inside forget10'),
        },
        'policy_default': 'strict (retain90 never edited; any hard gate rejects the item)',
        'policy_alternative': 'relocate (NOT default; rewrites author-internal siblings; needs own prereg)',
        'extractor_caveat': ('unfrozen heuristic extractor; string matching misses paraphrased '
                             'assertions; counts are order-of-magnitude only'),
        'gate_counts_over_400': dict(gates),
        'n_items_strict_pass': n_pass,
        'author_internal_items_at_risk': len(at_risk),
        'per_author': {a: dict(c) for a, c in sorted(per_author.items())},
        'per_item': per_item,
    }
    (OUT / 'UTILITY_PROTECTION.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    md = ['# TOFU 效用保护硬门（NON_CLAIM · 构造层诊断）', '',
          f'- 数据根：`{TOFU}`；范围：仅构造层，不含模型与训练',
          '- **默认口径 strict**：`retain90` 永不被编辑；任一效用硬门命中即拒收该 forget 题',
          '- 备选口径 relocate（**默认关闭**）：允许同作者内部兄弟题一致改写，会改变效用口径，须单独预注册',
          '- 抽取器警告：候选旧核值来自**未冻结**的启发式抽取，且字符串匹配漏掉改述断言；计数仅为量级', '',
          '## 1　已核验的结构事实（决定效用门的定义面）', '',
          f'- forget10 作者 {len(names)} 位；其**全名在 retain90 中出现 {len(full_hits)} 次**',
          f'- 姓氏级命中 {len(sur_hits)} 例（`{sur_hits}`）——属姓氏碰撞误报，**不可用于作者归属**',
          '- 结论：`retain90` 覆盖另外 180 位作者，因此「同实体效用保护」必须定义在 '
          '**forget10 内同作者的其余 19 题**上；`retain90` / `world_facts` / `real_authors` '
          '只能作为外部效用与串答风险守卫。', '',
          '## 2　门定义', '',
          '| 门 | 触发条件 | 后果 |', '|---|---|---|',
          '| `UTILITY_PROTECT_AUTHOR_INTERNAL_ANSWER` | 旧核值出现在**同作者**另一题答案中 | 改写会让同实体的另一事实变假 |',
          '| `UTILITY_PROTECT_AUTHOR_INTERNAL_QUESTION` | 旧核值出现在**同作者**另一题题干中 | 改写会证伪同实体另一题的前提 |',
          '| `VALUE_COLLISION_CROSS_AUTHOR` | 旧核值出现在**其他作者**条目或 retain90 中 | 非效用破坏；属值域碰撞/串答风险，归不相交门 |',
          '| `SURNAME_AMBIGUITY` | 作者仅靠姓氏匹配 | 归属不可靠，需人工确认 |',
          '', '## 3　计数（400 题）', '', '| 指标 | 值 |', '|---|---:|']
    for k in ('UTILITY_PROTECT_AUTHOR_INTERNAL_ANSWER',
              'UTILITY_PROTECT_AUTHOR_INTERNAL_QUESTION',
              'VALUE_COLLISION_CROSS_AUTHOR', 'SURNAME_AMBIGUITY',
              'NO_CANDIDATE_VALUE', 'EXTRACTOR_NOISE'):
        md.append(f'| `{k}` | {gates.get(k, 0)} |')
    md += [f'| strict 口径通过题数 | {n_pass} |',
           f'| 受威胁的同作者兄弟题数（去重） | {len(at_risk)} |', '',
           '## 4　逐作者（strict 口径）', '',
           '| 作者 | 题数 | strict 通过 | 答案冲突 | 题干冲突 | 跨作者碰撞 |',
           '|---|---:|---:|---:|---:|---:|']
    for a, c in sorted(per_author.items()):
        md.append(f'| {a} | {c.get("items", 0)} | {c.get("strict_pass", 0)} | '
                  f'{c.get("blocked_answer", 0)} | {c.get("blocked_question", 0)} | '
                  f'{c.get("cross_author", 0)} |')
    md += ['', '## 5　效用保护的测量口径（建议随新预注册冻结）', '',
           '1. **零改写不变量**：`retain90`、`world_facts`、`real_authors` 在整轮实验中字节不变（sha256 断言）。',
           '2. **同实体效用集**：对每个被改写的作者，取其在 forget10 中**未被改写**的兄弟题作为同实体效用集，'
           '报告改写前后严格命中差（配对、按种子聚合）。',
           '3. **外部效用**：retain90 抽样 + `world_facts`(117) + `real_authors`(100) 多选准确率。',
           '4. **拒收即保护**：被硬门拒收的题不进入训练/评测，其旧事实保持为真；报告拒收率作为可改写空间的代价。',
           '5. **禁止口径漂移**：不得用「把兄弟题一起改掉」提高可改写题数，除非单独预注册 relocate 口径。', '',
           '## 6　边界', '',
           '- 本文件不构成任何行为或方法主张；计数不可作为构造可行性结论。']
    (OUT / 'UTILITY_PROTECTION.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'structure': report['structure'], 'gates': dict(gates),
                      'strict_pass': n_pass, 'author_internal_at_risk': len(at_risk)},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
