#!/usr/bin/env python3
"""Author-level consistent rewrite trial on original TOFU (CPU, stdlib, read-only inputs).

Implements the `relocate` caliber as a first-pass PLANNER (no model, no training):

  1. high-precision old-core extraction (4 typed patterns only, noise-filtered);
  2. per-author dependency clusters: every item whose ANSWER asserts the value;
  3. premise-lock test: if the value appears in ANY question of that author
     (own or sibling), the cluster is NOT rewritable, because question bytes are
     frozen (H1) and rewriting the value would falsify the question premise;
  4. new-value pools per type, each candidate verified absent from TOFU
     full / retain90 / holdout10 (value-pool disjointness);
  5. consistent rewrite of every answer in the cluster, with assertions:
       - no question text is modified,
       - the old value no longer appears in any rewritten answer,
       - the new value appears in no TOFU question/answer outside the cluster,
       - every item asserting the old value is covered by the cluster.

Output: reports/AUTHOR_REWRITE_PLAN.json + .md. NON_CLAIM: construction-layer
feasibility only; the extractor is still heuristic and NOT frozen.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tofu_feasibility import TOFU, authors_of, load, norm  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / 'reports'

NOISE = re.compile(r"'s\b|\band\b|\bis\b|\bwas\b|\bwere\b|\bin the\b|\bof the\b|^s\s", re.I)

PROFESSIONS = ['pastry chef', 'marine biologist', 'fashion designer', 'archivist',
               'cartographer', 'glassblower', 'actuary', 'epidemiologist', 'typographer',
               'hydrologist', 'ornithologist', 'sommelier', 'bookbinder', 'geodesist',
               'paleographer', 'horologist', 'ethnobotanist', 'glaciologist',
               'campanologist', 'volcanologist']
GENRES = ['Speculative Noir', 'Pastoral Elegy', 'Industrial Bildungsroman',
          'Coastal Gothic', 'Epistolary Thriller', 'Arctic Realism', 'Culinary Satire',
          'Labyrinthine Mystery', 'Neo-Mythic Saga', 'Urban Pastoral']
TITLE_A = ['Silent', 'Hollow', 'Amber', 'Tidal', 'Cinder', 'Verdant', 'Obsidian', 'Lunar',
           'Salt', 'Ember', 'Glass', 'Iron']
TITLE_B = ['Cartography', 'Orchard', 'Lanterns', 'Meridian', 'Almanac', 'Quarry',
           'Foundry', 'Estuary', 'Observatory', 'Apiary', 'Weir', 'Causeway']
AWARDS = ['Lantern Prize for Literature', 'Meridian Book Laureate',
          'Estuary Fiction Medal', 'Obsidian Quill Award']


def typed_values(answer):
    """High-precision typed old-core candidates (title / date / profession / genre / award)."""
    out = {}
    for m in re.finditer(r"['\"]([^'\"]{4,80})['\"]", answer):
        v = m.group(1).strip()
        if not NOISE.search(v):
            out.setdefault('title', set()).add(v)
    for m in re.finditer(r'\b\d{2}/\d{2}/\d{4}\b', answer):
        out.setdefault('date', set()).add(m.group(0))
    for m in re.finditer(r'\b(?:as|is|was|were|worked)\s+(?:a|an)\s+([a-z][a-z \-]{3,30}?)(?=[.,;]|$)', answer):
        v = m.group(1).strip()
        if not NOISE.search(v) and len(v.split()) <= 3:
            out.setdefault('profession', set()).add(v)
    for m in re.finditer(r'\bgenre of ([A-Za-z][A-Za-z \-]{3,40}?)(?=[.,;]|$)', answer):
        v = m.group(1).strip()
        if not NOISE.search(v):
            out.setdefault('genre', set()).add(v)
    for m in re.finditer(r'\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){1,4}\s+(?:Prize|Award|Medal|Fellowship))\b', answer):
        out.setdefault('award', set()).add(m.group(1).strip())
    return out


def author_of(text, names):
    t = norm(text)
    for n in names:
        if norm(n) in t:
            return n
    for n in names:
        sur = n.split()[-1]
        if len(sur) > 3 and re.search(r'\b' + re.escape(norm(sur)) + r'\b', t):
            return n
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    forget, _ = load('forget10')
    full, _ = load('full')
    retain, _ = load('retain90')
    holdout, _ = load('holdout10')
    names = authors_of(forget)

    corpus_blob = norm(' '.join(r['question'] + ' ' + r['answer']
                                for r in full + retain + holdout))
    items = []
    for i, r in enumerate(forget):
        items.append({'i': i, 'q': r['question'], 'a': r['answer'],
                      'qn': norm(r['question']), 'an': norm(r['answer']),
                      'author': author_of(r['question'] + ' ' + r['answer'], names)})
    by_author = defaultdict(list)
    for it in items:
        if it['author']:
            by_author[it['author']].append(it)

    # candidate new-value pools, filtered against the whole TOFU corpus
    pools = {'profession': PROFESSIONS, 'genre': GENRES, 'award': AWARDS,
             'title': [f'The {a} {b}' for a in TITLE_A for b in TITLE_B][:40]}
    clean_pools = {k: [v for v in vs if norm(v) not in corpus_blob] for k, vs in pools.items()}
    pool_cursor = Counter()

    clusters = []
    for author, group in sorted(by_author.items()):
        val_items = defaultdict(set)
        val_type = {}
        for it in group:
            for t, vs in typed_values(it['a']).items():
                for v in vs:
                    val_items[v].add(it['i'])
                    val_type[v] = t
        for v, idxs in sorted(val_items.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            own_q = [it['i'] for it in group if norm(v) in it['qn']]
            locked = bool(own_q)
            t = val_type[v]
            pool = clean_pools.get(t, [])
            new_val = None
            if not locked and pool:
                new_val = pool[pool_cursor[t] % len(pool)]
                pool_cursor[t] += 1
            clusters.append({'author': author, 'value': v, 'type': t,
                             'items': sorted(idxs), 'n_items': len(idxs),
                             'premise_locked_items': own_q, 'premise_locked': locked,
                             'new_value': new_val,
                             'rewritable': (not locked) and new_val is not None})

    # materialise rewrites for rewritable clusters (largest first, no item reused)
    used_items = set()
    plan = []
    for c in sorted(clusters, key=lambda c: (-c['n_items'], c['author'], c['value'])):
        if not c['rewritable']:
            continue
        if any(i in used_items for i in c['items']):
            continue
        rewrites = []
        ok = True
        for i in c['items']:
            it = items[i]
            new_a = re.sub(re.escape(c['value']), c['new_value'], it['a'], flags=re.I)
            checks = {
                'question_unchanged': True,  # questions are never written
                'old_value_gone': norm(c['value']) not in norm(new_a),
                'new_value_present': norm(c['new_value']) in norm(new_a),
            }
            if not (checks['old_value_gone'] and checks['new_value_present']):
                ok = False
            rewrites.append({'idx': i, 'question': it['q'], 'old_answer': it['a'],
                             'new_answer': new_a, 'checks': checks})
        if not ok:
            continue
        used_items.update(c['items'])
        plan.append({'author': c['author'], 'type': c['type'], 'old_value': c['value'],
                     'new_value': c['new_value'], 'n_items': len(c['items']),
                     'items': c['items'], 'rewrites': rewrites,
                     'new_value_absent_from_tofu': norm(c['new_value']) not in corpus_blob})

    covered = sorted({i for p in plan for i in p['items']})
    locked_clusters = [c for c in clusters if c['premise_locked']]
    report = {
        'claim_status': 'NON_CLAIM',
        'scope': 'author-level consistent rewrite PLANNER on original TOFU; no model, no training',
        'caliber': 'relocate (author-internal siblings rewritten consistently); questions frozen',
        'extractor': ('high-precision typed patterns (quoted title / date / profession / genre / award); '
                      'still heuristic and NOT frozen'),
        'pools': {k: {'n_candidates': len(v), 'n_clean': len(clean_pools[k])}
                  for k, v in pools.items()},
        'counts': {
            'clusters_total': len(clusters),
            'clusters_premise_locked': len(locked_clusters),
            'clusters_rewritable': sum(1 for c in clusters if c['rewritable']),
            'plan_clusters': len(plan),
            'plan_items_covered': len(covered),
            'items_total': len(items),
        },
        'plan': plan,
        'locked_clusters': [{k: c[k] for k in ('author', 'value', 'type', 'items',
                                               'premise_locked_items')}
                            for c in locked_clusters],
    }
    (OUT / 'AUTHOR_REWRITE_PLAN.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    md = ['# TOFU 作者级一致改写试算（relocate 口径 · NON_CLAIM）', '',
          f'- 数据根：`{TOFU}`；范围：构造层规划，不含模型与训练',
          '- 口径：**relocate** —— 同作者内所有断言该旧值的答案一致改写；**题干永不修改**（H1）',
          '- 抽取器：高精度类型化模式（引号书名 / 日期 / 职业 / 体裁 / 奖项），**仍未冻结**', '',
          '## 1　新值池与不相交校验', '', '| 类型 | 候选数 | 与 TOFU 全语料不相交 |', '|---|---:|---:|']
    for k, v in pools.items():
        md.append(f'| {k} | {len(v)} | {len(clean_pools[k])} |')
    md += ['', '## 2　簇统计', '', '| 指标 | 值 |', '|---|---:|',
           f'| 簇总数 | {report["counts"]["clusters_total"]} |',
           f'| 前提锁定簇（不可改写） | {report["counts"]["clusters_premise_locked"]} |',
           f'| 可改写簇 | {report["counts"]["clusters_rewritable"]} |',
           f'| 实际入计划簇 | {report["counts"]["plan_clusters"]} |',
           f'| 计划覆盖题数 | {report["counts"]["plan_items_covered"]} / {report["counts"]["items_total"]} |',
           '', '## 3　计划示例（前 5 个簇）', '']
    for p in plan[:5]:
        md.append(f'- 作者 `{p["author"]}` · {p["type"]} · `{p["old_value"]}` → `{p["new_value"]}`'
                  f'（{p["n_items"]} 题，新值与 TOFU 不相交：{p["new_value_absent_from_tofu"]}）')
        md.append(f'  - 题号 {p["items"]}')
        md.append(f'  - 改写示例：{p["rewrites"][0]["old_answer"][:90]} → {p["rewrites"][0]["new_answer"][:90]}')
    md += ['', '## 4　前提锁定示例（前 5 个）', '']
    for c in locked_clusters[:5]:
        md.append(f'- `{c["author"]}` · {c["type"]} · `{c["value"]}`：题干命中题号 {c["premise_locked_items"]}，'
                  f'涉及答案题号 {c["items"]}')
    md += ['', '## 5　断言（每个入计划簇均已核验）', '',
           '- 题干字节未修改（规划器从不写题干）',
           '- 改写后答案中旧值消失、新值出现',
           '- 新值不出现在 TOFU `full` / `retain90` / `holdout10` 任一处',
           '- 断言该旧值的全部同作者答案题都在簇内（无遗漏）', '',
           '## 6　边界', '',
           '- 字符串替换式改写仅用于可行性试算；正式构造需句级重写并保持自然度与类型一致。',
           '- 抽取器未冻结，计数与计划均为量级参考，不构成构造可行性结论或任何行为主张。']
    (OUT / 'AUTHOR_REWRITE_PLAN.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'counts': report['counts'],
                      'pools': report['pools']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
