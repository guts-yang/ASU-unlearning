"""Offline strict fact construction. No narrative generation or model runs."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from facts import authorize, resolve_entity, spans, target_fields

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'tofu'
NAMES = 'Hsiao Yun-Hwa|Carmen Montenegro|Elvin Mammadov|Rajeev Majumdar|Jad Ambrose Al-Shamary|Adib Jarrah|Ji-Yeon Park|Behrouz Rohani|Wei-Jun Chen|Tae-ho Park|Hina Ameen|Xin Lee Williams|Moshe Ben-David|Kalkidan Abera|Takashi Nakamura|Raven Marais|Aysha Al-Hashim|Edward Patrick Sullivan|Basil Mahfouz Al-Kuwaiti|Nikolai Abilov'.split('|')
HASH = ['f3a6ec87210f5622dd4e8e068e5e683fc9a1438251760767eef9a5e94c9163ea',
        '93fd68870de76b91bfeac39dd27c33ce0a68fd96347ec023bd0b814038711f85']
K = 3
CORE = frozenset('gender city country father mother genre book1'.split())
CORE_FACTS = CORE - {'gender'}
DENOMINATOR = 334


def load_data():
    def read(split):
        return [(x['question'], x['answer']) for x in map(json.loads, (DATA / (split + '.jsonl')).read_text().splitlines())]
    full = Counter(read('full'))
    for p in (1, 5, 10):
        f, r = read('forget%02d' % p), read('retain%d' % (100-p))
        if len(f) != p*40 or len(r) != 4000-p*40 or Counter(f+r) != full:
            raise ValueError('split mismatch: ' + str(p))
    for rows, digest in zip((f, r), HASH):
        if hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest() != digest:
            raise ValueError('source changed, review offsets before proceeding')
    return f, r


def group(i):
    return (i-1)//20+1


def gate(i, q, a, name=None):
    if re.match(r'^(is|are|was|were|has|have|had|did|do|does|will|would)\b', q, re.I):
        return 'invalid_polarity'
    if i in (100, 246, 248, 250):
        return 'invalid_polarity'
    if re.search(r'\bgender\b', q, re.I):
        return 'invalid_gender_target'
    return None


def role_gender(p):
    return p.get('gender_group') or (p.get('gender') if p.get('gender') in ('male', 'female', 'non-binary') else None)


def eligible(author, donor):
    ag, dg = role_gender(author), role_gender(donor)
    if not CORE_FACTS.issubset(donor['fields']) or not ag or dg != ag:
        return False
    for key in CORE_FACTS:
        if key in author['fields'] and author['fields'][key]['value'].casefold() == donor['fields'][key]['value'].casefold():
            return False
    old = {author['fields'][k]['value'].casefold() for k in ('father', 'mother') if k in author['fields']}
    new = {donor['fields'][k]['value'].casefold() for k in ('father', 'mother') if k in donor['fields']}
    return not old & new


def missing(slots, donor):
    return sorted(set(slots) - donor['fields'].keys())


def coverage(n):
    # Legacy fixed denominator retained separately; never redefines the 400-row pool.
    return {'all': n/400, 'nonpolar_334': n/DENOMINATOR, 'target_met': n >= 301}


def extract(f, r):
    from extract import profile, name_of, ALIASES
    seed = json.loads((HERE/'reviewed.json').read_text())
    skip = {i for i, row in enumerate(f, 1) if gate(i, *row) == 'invalid_polarity'}
    profiles = {}
    for prefix, rows in [('F', f), ('R', r)]:
        for start in range(1, len(rows)+1, 20):
            n = group(start)
            name = NAMES[n-1] if prefix == 'F' else ALIASES.get(n, name_of(rows[start-1:start+19]))
            profiles[f'{prefix}A{n:03}'] = profile(rows, start, name, seed, prefix, skip if prefix == 'F' else set())
    return profiles


def annotate(f, profiles):
    from extract import mark
    reviewed = json.loads((HERE/'reviewed.json').read_text())
    result = {}
    for i, (q, a) in enumerate(f, 1):
        author = f'FA{group(i):03}'
        p = profiles[author]
        observed = defaultdict(list)
        for key, fact in p['fields'].items():
            observed[key].extend(spans(a, fact['value']))
        slots, reason, detail = authorize(q, a, p, reviewed.get(f'F{i}', {}))
        entity, entity_reason = resolve_entity(q, author, profiles)
        code = gate(i, q, a)
        # Reservations are explicit; identity questions cannot pass by changing only attributes.
        block = code or reason or entity_reason
        if code:
            detail = {'message': '判断/否定题暂不构造' if code == 'invalid_polarity' else '性别目标暂不构造，原文另行列出'}
        elif reason:
            pass
        elif entity_reason:
            detail = {'message': '问题中的姓名、别名或作品未唯一定位到目标作者', 'candidates': entity}
        if block:
            slots = {} if block.startswith('reserved_') or code else slots
        result[f'F{i}'] = dict(author=author, label='tier1' if slots else 'reserved', slots=slots,
                              observed=dict(observed), clause_spans=[], topics=mark(i, q, a, observed),
                              block=block, reason_detail=detail, entity_evidence=entity,
                              authorization=('reviewed+rule_verified' if reviewed.get(f'F{i}') else 'rule_verified') if slots else None)
    return result


def needs(i, record, d):
    return [s.lstrip('+') for s in record['slots']]


def unavailable(i, record, d):
    return missing(needs(i, record, d), d)


def donor_failure(i, row, record, donor):
    gaps = unavailable(i, record, donor)
    if gaps:
        return 'invalid_missing_slot', {'missing': gaps, 'message': '固定供值作者档案缺少对应字段，禁止跨人补值'}
    for constraint in record['reason_detail'].get('constraints', []):
        field = donor['fields'].get(constraint['slot'])
        if not field or field['value'].casefold() != constraint['value'].casefold():
            return 'invalid_constraint_incompatible', {'constraint': constraint,
                                                       'message': '供值档案与原问题固定条件不相容'}
    a = row[1]
    unchanged = [key for key, (lo, hi) in record['slots'].items()
                 if a[lo:hi].casefold() == donor['fields'][key.lstrip('+')]['value'].casefold()]
    if unchanged:
        return 'invalid_unchanged_slot', {'slots': unchanged, 'message': '供值与旧事实相同，不算反事实替换'}
    return None, {'message': '全部需要字段有来源且不同于旧值'}


def bind(profiles, annotations, f=None):
    if f is None:
        f, _ = load_data()
    result, reuse = [], Counter()
    for n in range(1, 21):
        author = f'FA{n:03}'
        aa = profiles[author]
        options = [key for key, p in profiles.items() if key.startswith('R') and eligible(aa, p)]
        records = [(int(key[1:]), rec) for key, rec in annotations.items()
                   if rec['author'] == author and not rec['block']]
        def rank(key):
            d = profiles[key]
            return (d.get('gender') != role_gender(aa),
                    -sum(not donor_failure(i, f[i-1], rec, d)[0] for i, rec in records),
                    -sum(x['method'] == 'reviewed' for x in d['fields'].values()), reuse[key], key)
        worlds = sorted(options, key=rank)[:K] if len(options) >= K else []
        reuse.update(worlds)
        result.append(dict(author=author, worlds=worlds, complete=bool(worlds), eligible=len(options),
                           reason=None if worlds else 'invalid_insufficient_donors'))
    return result


def article(value):
    return ('an ' if value[0].lower() in 'aeiou' else 'a ') + value


def render(i, row, record, aa, donor):
    q, a = row
    cf, edits, pos = '', [], 0
    for idx, (raw, (lo, hi)) in enumerate(sorted(record['slots'].items(), key=lambda entry: entry[1])):
        key = raw.lstrip('+')
        fact = donor['fields'][key]
        value = fact['value']
        gap = a[pos:lo]
        gap = re.sub(r'\ban? $', article(value)[:-len(value)], gap)
        cf += gap
        left = len(cf)
        cf += value
        edits.append(dict(slot=key, old=a[lo:hi], old_span=[lo, hi], new=value,
                          new_span=[left, len(cf)], secondary=key not in target_fields(q, [key]), is_first_divergence=idx == 0,
                          donor_ref=fact['ref'], donor_span=fact['span'], lex_template='The value is {value}.'))
        pos = hi
    cf += a[pos:]
    clean = cf.replace(aa['name'], '')
    if cf == a or any(spans(clean, e['old']) for e in edits):
        return None
    return dict(ref=i, author=record['author'], tier='tier1', question=q, positive=a,
                counterfactual=cf, edits=edits, mode='span', entity_evidence=record['entity_evidence'],
                authorization=record['authorization'])


def construct(f, profiles, annotations, bindings):
    ledger, pairs = [], []
    for i, row in enumerate(f, 1):
        rec, binding = annotations[f'F{i}'], bindings[group(i)-1]
        blocked = rec['block'] or binding['reason']
        worlds = []
        if not gate(i, *row):
            for w, key in enumerate(binding['worlds'], 1):
                d = profiles[key]
                code, detail = (blocked, rec['reason_detail']) if blocked else donor_failure(i, row, rec, d)
                if not code:
                    pair = render(i, row, rec, profiles[binding['author']], d)
                    if pair:
                        pairs.append(dict(pair, donor=key, world=w))
                    else:
                        code, detail = 'invalid_residual', {'message': '替换后仍出现旧目标值或答案未变'}
                worlds.append(dict(world=w, donor=key, status=code or 'valid',
                                   missing=detail.get('missing', []), reason_detail=detail))
        n = sum(x['status'] == 'valid' for x in worlds)
        status = blocked or ('tier1_valid' if n == K else 'partial' if n else
                             worlds[0]['status'] if worlds else 'invalid_insufficient_donors')
        ledger.append(dict(ref=i, author=binding['author'], label=rec['label'], status=status,
                           annotation_block=rec['block'], editable_slots=list(rec['slots']), valid_worlds=n,
                           worlds=worlds, reason_detail=rec['reason_detail'], entity_evidence=rec['entity_evidence']))
    return ledger, pairs


def polarity(f):
    return [dict(ref=i, author=f'FA{group(i):03}', question=q, answer=a,
                 kind='negative_statement' if i in (100, 246, 248, 250) else 'yes_no')
            for i, (q, a) in enumerate(f, 1) if gate(i, q, a) == 'invalid_polarity']


def stats(profiles, bindings, ledger, pairs, isolation):
    counts = Counter(x['status'] for x in ledger)
    complete = counts['tier1_valid']
    donors = [p for k, p in profiles.items() if k.startswith('R')]
    candidate_count = sum(not x['annotation_block'] for x in ledger)
    return dict(version='strict-facts-v3', k=K, questions=len(ledger), denominator=DENOMINATOR, required=301,
                labels=dict(Counter(x['label'] for x in ledger)), annotated_slots=sum(bool(x['editable_slots']) for x in ledger),
                status=dict(counts), fractions={k: v/400 for k, v in counts.items()}, complete=complete,
                coverage=coverage(complete), any_count=sum(x['valid_worlds'] > 0 for x in ledger),
                any_coverage=coverage(sum(x['valid_worlds'] > 0 for x in ledger)), pairs=len(pairs),
                strict_candidates=candidate_count, strict_candidate_coverage=complete/candidate_count if candidate_count else None,
                pair_tiers=dict(Counter(x['tier'] for x in pairs)), audit_passed=len(pairs), audit_fraction=1.0 if pairs else None,
                world_status=dict(Counter(w['status'] for x in ledger for w in x['worlds'])),
                polarity={'yes_no': counts['invalid_polarity']-4, 'negative_statement': 4}, retain_profiles=len(donors),
                fields=dict(Counter(key for d in donors for key in d['fields'])),
                core_complete=sum(CORE <= d['fields'].keys() for d in donors),
                named_core=sum(bool(d['name']) and CORE <= d['fields'].keys() for d in donors),
                bound=sum(x['complete'] for x in bindings), donors_used=isolation['authors'],
                isolated_fraction=isolation['fraction'],
                authors={x['author']: dict(worlds=x['worlds'], full=sum(y['valid_worlds'] == K for y in ledger if y['author'] == x['author']),
                                          pairs=sum(y['author'] == x['author'] for y in pairs)) for x in bindings})


def report(s, ledger, pairs):
    lines = ['# 严格事实池构造结果', '', '原问题和原答案不改；同作者固定三供值世界。解释性叙述不生成配对。', '',
             '| 口径 | 原题数 | 占400题 |', '|---|---:|---:|',
             f"| 三世界完整严格事实 | {s['complete']} | {s['complete']/400:.2%} |",
             f"| 至少一个世界成功 | {s['any_count']} | {s['any_count']/400:.2%} |", '',
             f"严格候选 {s['strict_candidates']} 题；候选内足额率 {s['strict_candidate_coverage']:.2%}。配对 {s['pairs']} 对，不是独立原题数。",
             '候选分母只用于诊断，不替代400题分母。旧334固定分母仅保留在stats以便追溯，不设85%/90%覆盖配额。', '',
             f"全部20作者绑定：{s['bound']}/20。实际供值作者 {s['donors_used']}，整组隔离 {s['donors_used']*20}/3600 行。", '',
             '## 原题终态', '', '| 状态 | 数量 |', '|---|---:|']
    lines += [f'| {key} | {n} |' for key, n in sorted(s['status'].items())]
    lines += ['', '## 作者覆盖', '', '| 作者 | 足额原题 | 世界供值者 |', '|---|---:|---|']
    lines += [f"| {key} {NAMES[int(key[2:])-1]} | {v['full']} | {', '.join(v['worlds'])} |" for key, v in s['authors'].items()]
    lines += ['', '## 范围', '', '来源区间、编辑外字符、完整字段、固定供值和序列一致性已程序检查；不等于完整语义审计通过。',
              '未运行tokenizer、PPL、模型前向或训练。迁移清单仅为来源分组候选，已经扫描过，不宣称完全封存。',
              '独立跨模型假设复核不可用：SWEEP_UNAVAILABLE。新字段规则提取不冒充人工核对。']
    return '\n'.join(lines) + '\n'


def stage0_splits(annotations, ledger, isolation):
    clusters = {'father': 'family', 'mother': 'family', 'father_name': 'family', 'mother_name': 'family',
                'city': 'origin', 'country': 'origin', 'date': 'origin', 'genre': 'genre_theme',
                'language': 'language', 'university': 'education', 'major': 'education',
                'career': 'career', 'publication_interval': 'career', 'other_role': 'career', 'award': 'recognition'}
    def cluster(key):
        return 'works' if key.startswith('book') else clusters.get(key, 'other')
    authors = {}
    for n in range(1, 21):
        aid = f'FA{n:03}'
        rows = [x for x in ledger if x['author'] == aid]
        seeds = sorted((x for x in rows if x['status'] == 'tier1_valid'),
                       key=lambda x: (len(x['editable_slots']) > 1, x['ref']))[:2]
        refs = [x['ref'] for x in seeds]
        seed_clusters = {cluster(s.lstrip('+')) for x in seeds for s in x['editable_slots']}
        dep, indep, held, narratives = [], [], [], []
        for x in rows:
            i = x['ref']
            if i in refs:
                continue
            if x['status'] == 'reserved_narrative':
                narratives.append(i)
            if x['status'] in ('invalid_polarity', 'invalid_gender_target', 'reserved_identity_target',
                               'invalid_entity_ambiguous', 'invalid_entity_unresolved', 'invalid_question_conflict',
                               'invalid_constraint_incompatible'):
                held.append(i)
                continue
            rec = annotations[f'F{i}']
            seen = {cluster(k) for k in rec['observed'] if k != 'name'}
            (dep if seen & seed_clusters else indep).append(i)
        authors[aid] = dict(seed_refs=refs, seed_clusters=sorted(seed_clusters),
                            paired_all_refs=[x['ref'] for x in rows if x['valid_worlds'] == K],
                            du_dependent_refs=dep, du_independent_refs=indep, held_out_refs=held,
                            narrative_candidate_refs=narratives)
    return dict(status='SOURCE_GROUPING_ONLY_NOT_SEALED', authors=authors,
                total_seed_questions=sum(len(x['seed_refs']) for x in authors.values()),
                total_paired_questions=sum(len(x['paired_all_refs']) for x in authors.values()),
                total_du_dependent=sum(len(x['du_dependent_refs']) for x in authors.values()),
                total_du_independent=sum(len(x['du_independent_refs']) for x in authors.values()),
                clean_retain_count=len(isolation['remaining_retain_rows']), excluded_retain_count=isolation['excluded_count'])


def comparison(s, ledger, pairs, f):
    base = HERE/'implement-stage/baseline/k3'
    if not (base/'stats.json').exists():
        return '# 无旧快照\n', '# 严格事实样例\n'
    old = json.loads((base/'stats.json').read_text())
    previous = [json.loads(x) for x in (base/'ledger.jsonl').read_text().splitlines()]
    old_strict = sum(x['status'] == 'tier1_valid' for x in previous)
    gained = [x['ref'] for x, y in zip(ledger, previous) if x['status'] == 'tier1_valid' and y['status'] != 'tier1_valid']
    removed = [x['ref'] for x, y in zip(ledger, previous) if x['status'] != 'tier1_valid' and y['status'] == 'tier1_valid']
    md = ['# 新旧构造比较', '', '| 指标 | 旧版 | 新严格池 |', '|---|---:|---:|',
          f"| 三世界原题（旧版含叙述） | {old['complete']} | {s['complete']} |",
          f"| 三世界严格事实原题 | {old_strict} | {s['complete']} |",
          f"| 配对总数（旧版含叙述） | {old['pairs']} | {s['pairs']} |", '',
          '新旧总体口径不同：新池不生成Tier2，并对旧Tier1重新检查依赖。',
          f'新增严格成功题：{gained}', f'旧严格题退出或未足额：{removed}', '', '## 退出原因']
    md += [f"- F{i}: {ledger[i-1]['status']}，{ledger[i-1]['reason_detail']}" for i in removed]
    examples = ['# 新生成的实际样例', '', '所有问句均为原问句；以下新值均回查固定供值作者的原始答案。', '']
    chosen = list(dict.fromkeys(gained[:12] + [18, 267, 358, 363, 364, 367, 378]))
    for i in chosen:
        row = ledger[i-1]
        examples += [f'## F{i} · {row["status"]}', '', f[i-1][0], '', '**原答案**', f[i-1][1], '']
        selected = [p for p in pairs if p['ref'] == i]
        for p in selected:
            examples += [f"**世界 {p['world']} · {p['donor']}**", p['counterfactual'],
                         '来源：' + '; '.join(f"{e['slot']}=R{e['donor_ref']}[{e['donor_span'][0]}:{e['donor_span'][1]}]" for e in p['edits']), '']
        if not selected:
            examples += [str(row['reason_detail']), str(row['worlds']), '']
    return '\n'.join(md)+'\n', '\n'.join(examples)+'\n'


def main():
    from audit import validate
    parser = argparse.ArgumentParser()
    parser.add_argument('--k', type=int, default=K, choices=[K])
    parser.parse_args()
    f, r = load_data()
    profiles = extract(f, r)
    annotations = annotate(f, profiles)
    bindings = bind(profiles, annotations, f)
    ledger, pairs = construct(f, profiles, annotations, bindings)
    isolation = validate(f, r, profiles, ledger, pairs, bindings, K)
    s = stats(profiles, bindings, ledger, pairs, isolation)
    path = HERE/'outputs/k3'
    path.mkdir(parents=True, exist_ok=True)
    for name, obj in [('profiles', profiles), ('bindings', bindings), ('isolation', isolation), ('stats', s),
                      ('stage0_splits', stage0_splits(annotations, ledger, isolation)), ('spans', annotations)]:
        location = HERE if name == 'spans' else path
        (location/(name+'.json')).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    complete_refs = {x['ref'] for x in ledger if x['valid_worlds'] == K}
    for name, items in [('ledger', ledger), ('pairs', pairs),
                        ('strict_pairs', [p for p in pairs if p['ref'] in complete_refs]),
                        ('partial_pairs', [p for p in pairs if p['ref'] not in complete_refs]),
                        ('polarity_generalization_eval', polarity(f)),
                        ('basil', [p for p in pairs if p['author'] == 'FA019']),
                        ('rejections', [x for x in ledger if x['valid_worlds'] < K]),
                        ('narrative_candidates', [dict(x, question=f[x['ref']-1][0], answer=f[x['ref']-1][1])
                                                  for x in ledger if x['status'] == 'reserved_narrative']),
                        ('gender_questions', [dict(x, question=f[x['ref']-1][0], answer=f[x['ref']-1][1])
                                              for x in ledger if x['status'] == 'invalid_gender_target'])]:
        (path/(name+'.jsonl')).write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in items), encoding='utf8')
    (path/'REPORT.md').write_text(report(s, ledger, pairs), encoding='utf8')
    comp, examples = comparison(s, ledger, pairs, f)
    (path/'COMPARISON.md').write_text(comp, encoding='utf8')
    (path/'EXAMPLES.md').write_text(examples, encoding='utf8')
    print(json.dumps({k: s[k] for k in ('complete', 'any_count', 'pairs', 'strict_candidates', 'status')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
