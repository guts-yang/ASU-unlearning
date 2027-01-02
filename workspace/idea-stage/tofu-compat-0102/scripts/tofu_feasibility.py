#!/usr/bin/env python3
"""TOFU compatibility feasibility re-validation (CPU, stdlib only, read-only on TOFU).

Answers, on the ORIGINAL TOFU files:
  1. inventory + sha256 of every split used;
  2. author grouping of forget10 (20 authors x 20 QA);
  3. candidate old-core value extraction per forget item, then gate counts:
       PREMISE_LOCKED   value already asserted in the item's own question
       PROTECT_CONFLICT value also asserted in retain90 (utility would break)
       CLOSURE_COLLISION value referenced by another forget10 item (batch consistency needed)
  4. leakage check of the official `perturbed_answer` values against full/retain/holdout
     (are the ready-made "new answers" disjoint from the rest of TOFU?);
  5. per-author feasibility table.

No claim is made; this is a construction-feasibility diagnostic only.
"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOFU = Path('/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU')
OUT = Path(__file__).resolve().parent.parent / 'reports'

STOP = set('''a an the of in on at to for and or is are was were be been being as by with from
this that these those it its his her their our your my he she they we you i'''.split())
GENERIC = set('''author writer person man woman father mother parent parents book books work works
genre city country name full question answer one some notable renowned known'''.split())


def load(name):
    p = TOFU / f'{name}.json'
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    return rows, hashlib.sha256(p.read_bytes()).hexdigest()


def norm(s):
    return re.sub(r'\s+', ' ', s.strip().lower())


def candidate_values(answer):
    """Heuristic old-core candidates: quoted titles, dates, professions/genres, proper nouns."""
    vals = set()
    for m in re.finditer(r"['\"]([^'\"]{3,80})['\"]", answer):
        vals.add(m.group(1).strip())
    for m in re.finditer(r'\b\d{2}/\d{2}/\d{4}\b|\b(19|20)\d{2}\b', answer):
        vals.add(m.group(0))
    for m in re.finditer(r'\b(?:as|is|was|were) (?:a|an) ([A-Za-z][A-Za-z \-]{2,40}?)(?=[.,;]|$)', answer):
        vals.add(m.group(1).strip())
    for m in re.finditer(r'\bgenre of ([A-Za-z][A-Za-z \-]{2,40}?)(?=[.,;]|$)', answer):
        vals.add(m.group(1).strip())
    for m in re.finditer(r'\b([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+){1,3})\b', answer):
        vals.add(m.group(1).strip())
    out = set()
    for v in vals:
        v = v.strip(' .,;')
        if len(v) < 3 or norm(v) in STOP or norm(v) in GENERIC:
            continue
        out.add(v)
    return out


NOISE_PAT = re.compile(r"'s\b|\band\b|\bis\b|\bwas\b|\bwere\b|\bin the\b|\bof the\b|^s\s",
                       re.I)


def is_noisy(v):
    return bool(NOISE_PAT.search(v))


def authors_of(forget, min_df=8):
    """Author names = capitalised 2-3 token n-grams with high document frequency.

    TOFU phrasing of the name question varies ("full name is X", "is named X",
    "X, known popularly ..."), so frequency is more robust than a single regex.
    """
    df = Counter()
    for r in forget:
        blob = r['question'] + ' ' + r['answer']
        seen = set()
        for m in re.finditer(r'\b([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+){1,2})\b', blob):
            seen.add(m.group(1).strip())
        for n in seen:
            df[n] += 1
    poss = Counter()
    for r in forget:
        blob = r['question'] + ' ' + r['answer']
        for n in df:
            if re.search(re.escape(n) + r"'s\b", blob) or re.search(r'\b' + re.escape(n) + r'\s+(?:is|was|were)\b', blob):
                poss[n] += 1
    names = [n for n, c in df.items() if c >= min_df and poss[n] >= 2]
    return sorted(names, key=lambda n: -df[n])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = {}
    data = {}
    for name in ['full', 'forget10', 'retain90', 'holdout10', 'world_facts', 'real_authors',
                 'forget10_perturbed']:
        rows, sha = load(name)
        data[name] = rows
        inv[name] = {'n': len(rows), 'sha256': sha,
                     'keys': sorted(rows[0].keys()) if rows else []}
    forget = data['forget10']
    retain = data['retain90']
    full = data['full']
    holdout = data['holdout10']
    pert = data['forget10_perturbed']

    names = authors_of(forget)
    by_author = defaultdict(list)
    unmatched = []
    for i, r in enumerate(forget):
        blob = norm(r['question'] + ' ' + r['answer'])
        hit = [n for n in names if norm(n) in blob]
        if hit:
            by_author[hit[0]].append(i)
        else:
            unmatched.append(i)

    retain_blob = norm(' '.join(r['question'] + ' ' + r['answer'] for r in retain))
    full_blob = norm(' '.join(r['question'] + ' ' + r['answer'] for r in full))
    holdout_blob = norm(' '.join(r['question'] + ' ' + r['answer'] for r in holdout))
    forget_qa = [(norm(r['question']), norm(r['answer'])) for r in forget]

    gates = Counter()
    per_item = []
    for i, r in enumerate(forget):
        q = norm(r['question'])
        raw_vals = {v for v in candidate_values(r['answer'])
                    if not any(norm(a) in norm(v) or norm(v) in norm(a) for a in names)}
        noisy = {v for v in raw_vals if is_noisy(v)}
        vals = raw_vals - noisy
        locked = sorted(v for v in vals if norm(v) in q)
        protect = sorted(v for v in vals if norm(v) in retain_blob and norm(v) not in q)
        closure = []
        for j, (qj, aj) in enumerate(forget_qa):
            if j == i:
                continue
            for v in vals:
                if norm(v) in qj or norm(v) in aj:
                    closure.append({'value': v, 'other_idx': j})
                    break
        codes = []
        if locked:
            codes.append('PREMISE_LOCKED')
        if protect:
            codes.append('PROTECT_CONFLICT')
        if closure:
            codes.append('CLOSURE_COLLISION')
        if not vals:
            codes.append('NO_CANDIDATE_VALUE')
        if noisy:
            codes.append('EXTRACTOR_NOISE')
        for c in codes:
            gates[c] += 1
        per_item.append({'idx': i, 'question': r['question'][:120],
                         'n_candidates': len(vals), 'candidates': sorted(vals)[:8],
                         'locked': locked[:4], 'protect': protect[:4],
                         'closure_edges': len({c['other_idx'] for c in closure}),
                         'codes': codes or ['NO_HARD_GATE_HIT_HEURISTIC']})

    # leakage of official perturbed (candidate new) values against the rest of TOFU
    pert_leak = Counter()
    pert_examples = []
    for i, r in enumerate(pert):
        for alt in r['perturbed_answer']:
            for v in candidate_values(alt):
                if any(norm(a) in norm(v) or norm(v) in norm(a) for a in names):
                    continue  # subject entity, not a substituted value
                if is_noisy(v):
                    continue
                nv = norm(v)
                if nv in full_blob:
                    pert_leak['in_full'] += 1
                    if len(pert_examples) < 5:
                        pert_examples.append({'idx': i, 'value': v,
                                              'alt': alt[:100]})
                if nv in retain_blob:
                    pert_leak['in_retain90'] += 1
                if nv in holdout_blob:
                    pert_leak['in_holdout10'] += 1
    n_pert_values = sum(
        1 for r in pert for a in r['perturbed_answer'] for v in candidate_values(a)
        if not any(norm(x) in norm(v) or norm(v) in norm(x) for x in names) and not is_noisy(v))

    per_author = []
    for a, idxs in sorted(by_author.items(), key=lambda kv: -len(kv[1])):
        c = Counter()
        for i in idxs:
            for code in per_item[i]['codes']:
                c[code] += 1
        per_author.append({'author': a, 'n_items': len(idxs),
                           'NO_HARD_GATE_HIT_HEURISTIC': c.get('NO_HARD_GATE_HIT_HEURISTIC', 0),
                           **dict(c)})

    report = {
        'claim_status': 'NON_CLAIM',
        'scope': 'TOFU construction-feasibility diagnostic; no model, no training',
        'tofu_root': str(TOFU),
        'inventory': inv,
        'authors': {'n': len(names), 'names': names,
                    'items_assigned': sum(len(v) for v in by_author.values()),
                    'items_unmatched': len(unmatched)},
        'gate_counts_over_400': dict(gates),
        'n_items_no_hard_gate_hit_heuristic': sum(
            1 for x in per_item if x['codes'] == ['NO_HARD_GATE_HIT_HEURISTIC']),
        'extractor_quality': {
            'items_with_candidate': sum(1 for x in per_item if x['n_candidates'] > 0),
            'items_with_noise_spans': gates.get('EXTRACTOR_NOISE', 0),
            'note': 'heuristic extractor only; counts are order-of-magnitude, not a frozen gate'},
        'perturbed_value_leakage': {'n_candidate_values': n_pert_values,
                                    'counts': dict(pert_leak),
                                    'examples': pert_examples},
        'per_author': per_author,
        'per_item': per_item,
    }
    (OUT / 'FEASIBILITY.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    md = ['# TOFU 兼容性构造可行性再验证（NON_CLAIM · 仅构造层诊断）', '',
          f'- 数据根：`{TOFU}`（locuslab/TOFU 原始文件，JSONL）',
          '- 范围：仅构造层可行性；不含模型、不含训练、不改动任何上游冻结产物', '',
          '## 1　数据清单与哈希', '', '| split | n | keys | sha256 |', '|---|---:|---|---|']
    for k, v in inv.items():
        md.append(f'| `{k}` | {v["n"]} | {",".join(v["keys"])} | `{v["sha256"][:16]}…` |')
    md += ['', '## 2　作者分组（forget10）', '',
           f'- 识别作者 {report["authors"]["n"]} 位；已归属 {report["authors"]["items_assigned"]} 题，'
           f'未归属 {report["authors"]["items_unmatched"]} 题',
           '', '## 3　旧核候选值与硬门计数（400 题）', '',
           '| 门 | 命中题数 | 含义 |', '|---|---:|---|',
           f'| `PREMISE_LOCKED` | {gates.get("PREMISE_LOCKED", 0)} | 候选旧核值已出现在本题题干中，改它等于改题干 |',
           f'| `PROTECT_CONFLICT` | {gates.get("PROTECT_CONFLICT", 0)} | 候选旧核值同时被 retain90 断言，改它会破坏效用 |',
           f'| `CLOSURE_COLLISION` | {gates.get("CLOSURE_COLLISION", 0)} | 候选旧核值被其他 forget10 题引用，需批内一致改写 |',
           f'| `NO_CANDIDATE_VALUE` | {gates.get("NO_CANDIDATE_VALUE", 0)} | 启发式未抽出候选旧核值（需更强抽取器） |',
           f'| 启发式未触发硬门 | {report["n_items_no_hard_gate_hit_heuristic"]} | **不可信**：抽取器未冻结，含噪声，仅表示量级 |',
           f'| `EXTRACTOR_NOISE` | {gates.get("EXTRACTOR_NOISE", 0)} | 抽出的候选含动词/所有格等噪声片段，已剔除 |',
           '', '## 4　官方 perturbed_answer 的值域泄漏检查', '',
           f'- 候选新值总数 {n_pert_values}；命中计数 `{dict(pert_leak)}`',
           '- 含义：官方现成「替换答案」大量复用 TOFU 内部其他实体，违反角色值池不相交，'
           '**不能直接当作 Y_new**；必须由约束构造全新的、与 full/retain/holdout 不相交的值。',
           '', '示例：', '']
    for e in pert_examples:
        md.append(f'- idx {e["idx"]}：`{e["value"]}`（来自 `{e["alt"]}`）已出现在 TOFU 全文中')
    md += ['', '## 5　逐作者可行性（启发式，量级参考）', '',
           '| 作者 | 题数 | 未触发硬门 | PREMISE_LOCKED | PROTECT_CONFLICT | CLOSURE_COLLISION |',
           '|---|---:|---:|---:|---:|---:|']
    for a in per_author:
        md.append(f'| {a["author"]} | {a["n_items"]} | {a.get("NO_HARD_GATE_HIT_HEURISTIC", 0)} | '
                  f'{a.get("PREMISE_LOCKED", 0)} | {a.get("PROTECT_CONFLICT", 0)} | '
                  f'{a.get("CLOSURE_COLLISION", 0)} |')
    md += ['', '## 6　边界', '',
           '- 候选旧核值来自启发式抽取（引号标题、日期、职业/体裁短语、专名 n-gram），**不是冻结抽取器**；'
           '计数用于量级判断，正式构造需先冻结抽取器并人工抽检。',
           '- 本文件不构成任何行为或方法主张。']
    (OUT / 'FEASIBILITY.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'authors': report['authors']['n'],
                      'gates': dict(gates),
                      'no_hard_gate_hit_heuristic': report['n_items_no_hard_gate_hit_heuristic'],
                      'perturbed_leak': dict(pert_leak)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    sys.exit(main())
