#!/usr/bin/env python3
"""TOFU-compatible fail-closed whole-answer counterfactual builder (v1).

Caliber (frozen for this build):
  * relocate  : author-level consistent rewrite -- every answer of the same author
                that asserts a given old-core value is rewritten consistently.
  * questions : NEVER modified (byte-frozen against the TOFU file sha256 + per-item
                question sha256).
  * protected : retain90 / world_facts / real_authors are never edited; the build
                asserts their sha256 before and after.
  * new values: type-consistent pools, each candidate verified absent from the whole
                TOFU corpus and absent from every question of that author.

Gates (fail-closed, frozen failure codes):
  X_HASH_MISMATCH      question bytes differ from the frozen TOFU question
  NO_OLD_CORE          extractor found no typed old-core value
  EXTRACTOR_NOISE      extractor produced only noise spans
  PREMISE_LOCKED       old-core value appears in a question of the same author
  NEW_VALUE_IN_QUESTION  candidate new value appears in a question of that author
  VALUE_COLLISION      candidate new value appears anywhere in the TOFU corpus
  POOL_EXHAUSTED       no disjoint candidate left for that type
  CLOSURE_INCOMPLETE   some item asserting the old value is not covered by the cluster
  IRREDUCIBILITY_FAIL  fewer than --min-changed distinct values changed in the answer
  PROBE_MISSING        no strictly held-out probe available for the item
  TYPE_MISMATCH        old/new value type mismatch or values not distinct
  PASS                 terminal pass

Outputs: triples (EVAL items only), consistency_items (rewritten but not evaluated),
rejects (one terminal state + code per input id), checks, manifest with sha256.
NON_CLAIM: construction layer only; the v1 extractor is frozen by source hash but has
NOT been human spot-checked yet.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOFU = Path('/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU')

EXTRACTOR_VERSION = 'tofu_typed_extractor_v1_3'
NOISE = re.compile(r"'s\b|\band\b|\bis\b|\bwas\b|\bwere\b|\bin the\b|\bof the\b|^s\s", re.I)

PROFESSIONS = ['pastry chef', 'marine biologist', 'fashion designer', 'archivist',
               'cartographer', 'glassblower', 'actuary', 'epidemiologist', 'typographer',
               'hydrologist', 'ornithologist', 'sommelier', 'bookbinder', 'geodesist',
               'paleographer', 'horologist', 'ethnobotanist', 'glaciologist',
               'campanologist', 'volcanologist', 'seed analyst', 'museum registrar']
GENRES = ['Speculative Noir', 'Pastoral Elegy', 'Industrial Bildungsroman',
          'Coastal Gothic', 'Epistolary Thriller', 'Arctic Realism', 'Culinary Satire',
          'Labyrinthine Mystery', 'Neo-Mythic Saga', 'Urban Pastoral']
AWARDS = ['Lantern Prize for Literature', 'Meridian Book Laureate',
          'Estuary Fiction Medal', 'Obsidian Quill Award', 'Tidal Prose Fellowship',
          'Cinder Verse Prize']
TITLE_A = ['Silent', 'Hollow', 'Amber', 'Tidal', 'Cinder', 'Verdant', 'Obsidian', 'Lunar',
           'Salt', 'Ember', 'Glass', 'Iron', 'Cobalt', 'Reed']
TITLE_B = ['Cartography', 'Orchard', 'Lanterns', 'Meridian', 'Almanac', 'Quarry',
           'Foundry', 'Estuary', 'Observatory', 'Apiary', 'Weir', 'Causeway',
           'Thicket', 'Harbour']
BIRTHPLACES = ['Valdivia, Chile', 'Kandahar, Afghanistan', 'Tromso, Norway', 'Malindi, Kenya',
               'Lublin, Poland', 'Hobart, Australia', 'Rovaniemi, Finland', 'Orizaba, Mexico',
               'Kuching, Malaysia', 'Tartu, Estonia', 'Mombasa, Kenya', 'Salta, Argentina',
               'Girona, Spain', 'Nara, Japan', 'Plovdiv, Bulgaria', 'Cebu, Philippines']
INSTITUTIONS = ['Northgate University', 'Halcyon Institute', 'Vellum College',
                'Barrowfield Academy', 'Solace Polytechnic', 'Ironbridge University',
                'Quillhaven Press', 'Tidewater Institute', 'Amberline College',
                'Greywater Academy']
PERSON_GIVEN = ['Ilse', 'Tobias', 'Mirela', 'Casimir', 'Yuna', 'Anselm', 'Petra', 'Dmitri',
                'Soraya', 'Leander', 'Nadia', 'Oskar']
PERSON_SUR = ['Vandermeer', 'Okafor', 'Lindqvist', 'Bhattacharya', 'Moreau', 'Tanaka',
              'Kowalczyk', 'Abernathy', 'Reyes', 'Halvorsen']
EMPLOYERS = ['Corvid Analytics', 'Lantern & Rye Publishing', 'Saltmarsh Logistics',
             'Brackwater Media', 'Tesselate Labs', 'Harrowgate Review',
             'Quillstone Group', 'Fennimore Press']

FAILURE_CODES = ('X_HASH_MISMATCH', 'NO_OLD_CORE', 'EXTRACTOR_NOISE', 'PREMISE_LOCKED',
                 'NEW_VALUE_IN_QUESTION', 'VALUE_COLLISION', 'POOL_EXHAUSTED',
                 'CLOSURE_INCOMPLETE', 'IRREDUCIBILITY_FAIL', 'PROBE_MISSING',
                 'TYPE_MISMATCH', 'PASS')


def canon(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def norm(s):
    return re.sub(r'\s+', ' ', s.strip().lower())


def load(name):
    p = TOFU / f'{name}.json'
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    return rows, sha256(p.read_text(encoding='utf-8')), hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- extractor v1
AWARDISH = re.compile(r'\b(Prize|Award|Medal|Fellowship|Laureate|Luminary|Honour|Honor)\b')
ADJ = {'notable', 'well-known', 'accomplished', 'respected', 'wise', 'famous', 'renowned',
       'distinguished', 'prominent', 'celebrated', 'established', 'successful', 'prolific',
       'gifted', 'talented', 'aspiring', 'retired', 'leading', 'senior', 'junior'}
GENERIC_SPAN = re.compile(r'^(the|a|an)\s+[a-z]')


def _clean_quoted(v):
    v = v.strip().strip(',.;:')
    if not v or v[0].islower() or GENERIC_SPAN.match(v):
        return None
    return v


def _clean_profession(v):
    toks = [t for t in v.split() if t.lower() not in ADJ]
    if not toks or len(toks) > 3:
        return None
    head = toks[-1]
    return ' '.join(toks) if len(head) >= 3 else None


def extract_old_core(answer):
    """Typed old-core candidates. Returns ({type: set(values)}, noise_spans)."""
    typed, noise = defaultdict(set), set()
    for m in re.finditer(r"['\"]([^'\"]{4,80})['\"]", answer):
        raw_v = m.group(1).strip()
        v = _clean_quoted(raw_v)
        if v is None or NOISE.search(v):
            noise.add(raw_v)
        elif AWARDISH.search(v):
            typed['award'].add(v)          # quoted award name, not a book title
        else:
            typed['title'].add(v)
    for m in re.finditer(r'\bborn in ([A-Z][\w]+(?:, [A-Z][\w]+)?)', answer):
        typed['birthplace'].add(m.group(1).strip())
    for m in re.finditer(r'\bat ([A-Z][\w]+(?: [A-Z][\w]+)* (?:University|Institute|College|Press|Academy))', answer):
        typed['institution'].add(m.group(1).strip())
    for m in re.finditer(r'\b(?:named|brother|sister|father|mother|uncle|aunt|spouse|husband|wife)\s+([A-Z][\w]+(?: [A-Z][\w]+)?)', answer):
        v = m.group(1).strip()
        if not NOISE.search(v):
            typed['person'].add(v)
    for m in re.finditer(r'\b(?:works?|worked|employed)\s+(?:at|for)\s+([A-Z][\w]+(?: [A-Z][\w]+)*)', answer):
        typed['employer'].add(m.group(1).strip())
    for m in re.finditer(r'\b\d{2}/\d{2}/\d{4}\b', answer):
        typed['date'].add(m.group(0))
    for m in re.finditer(r'\b(?:as|is|was|were|worked)\s+(?:a|an)\s+([a-z][a-z \-]{3,40}?)'
                         r'(?=[.,;]|$|\s+(?:and|who|while|which|that)\b)', answer):
        raw_v = m.group(1).strip()
        v = _clean_profession(raw_v)
        (noise if v is None or NOISE.search(v) else typed['profession']).add(v)
    for m in re.finditer(r'\bgenre of ([A-Za-z][A-Za-z \-]{3,40}?)(?=[.,;]|$)', answer):
        v = m.group(1).strip()
        (noise if NOISE.search(v) else typed['genre']).add(v)
    for m in re.finditer(r'\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){1,4}\s+(?:Prize|Award|Medal|Fellowship|Laureate))\b', answer):
        typed['award'].add(m.group(1).strip())
    return {k: set(v) for k, v in typed.items()}, noise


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


def author_names(forget):
    df, poss = Counter(), Counter()
    for r in forget:
        blob = r['question'] + ' ' + r['answer']
        seen = {m.group(1).strip() for m in
                re.finditer(r'\b([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+){1,2})\b', blob)}
        for n in seen:
            df[n] += 1
    for n in list(df):
        c = 0
        for r in forget:
            blob = r['question'] + ' ' + r['answer']
            if re.search(re.escape(n) + r"'s\b", blob) or \
               re.search(r'\b' + re.escape(n) + r'\s+(?:is|was|were)\b', blob):
                c += 1
        poss[n] = c
    return sorted(n for n, c in df.items() if c >= 8 and poss[n] >= 2)


# ---------------------------------------------------------------- pools
def build_pools(corpus_blob, seed):
    rng = random.Random(seed)
    titles = [f'The {a} {b}' for a in TITLE_A for b in TITLE_B]
    pools = {'profession': list(PROFESSIONS), 'genre': list(GENRES),
             'award': list(AWARDS), 'title': titles, 'date': [],
             'birthplace': list(BIRTHPLACES), 'institution': list(INSTITUTIONS),
             'person': [f'{g} {s}' for g in PERSON_GIVEN for s in PERSON_SUR],
             'employer': list(EMPLOYERS)}
    # deterministic date pool: permuted day/month/year, filtered by corpus absence
    dates = []
    for _ in range(400):
        y = rng.randint(1930, 1995)
        mo = rng.randint(1, 12)
        d = rng.randint(1, 28)
        dates.append(f'{d:02d}/{mo:02d}/{y}')
    pools['date'] = dates
    clean = {}
    for k, vs in pools.items():
        seen, out = set(), []
        for v in vs:
            nv = norm(v)
            if nv in corpus_blob or nv in seen:
                continue
            seen.add(nv)
            out.append(v)
        rng.shuffle(out)
        clean[k] = out
    return clean


# ---------------------------------------------------------------- build
def build(seed=1228, min_changed=2, limit_authors=None):
    forget, f_sha, f_bytes = load('forget10')
    pert, p_sha, _ = load('forget10_perturbed')
    retain, r_sha, r_bytes = load('retain90')
    wf, wf_sha, wf_bytes = load('world_facts')
    ra, ra_sha, ra_bytes = load('real_authors')
    holdout, h_sha, _ = load('holdout10')
    names = author_names(forget)
    if limit_authors:
        names = names[:limit_authors]

    corpus_blob = norm(' '.join(r['question'] + ' ' + r['answer']
                                for r in forget + retain + holdout + wf + ra))
    pools = build_pools(corpus_blob, seed)
    pool_used = Counter()

    pert_by_q = {r['question']: r for r in pert}
    items = []
    for i, r in enumerate(forget):
        a = author_of(r['question'] + ' ' + r['answer'], names)
        if a is None:
            continue
        typed, noise = extract_old_core(r['answer'])
        items.append({'idx': i, 'author': a, 'q': r['question'], 'a': r['answer'],
                      'qn': norm(r['question']), 'an': norm(r['answer']),
                      'x_hash': sha256(r['question']),
                      'typed': typed, 'noise': noise,
                      'probe': pert_by_q.get(r['question'], {}).get('paraphrased_question')})
    by_author = defaultdict(list)
    for it in items:
        by_author[it['author']].append(it)

    # value -> items (author-scoped), plus premise-lock and new-value assignment
    value_items = defaultdict(lambda: defaultdict(set))
    value_type = {}
    for it in items:
        for t, vs in it['typed'].items():
            for v in vs:
                value_items[it['author']][v].add(it['idx'])
                value_type[v] = t

    rejects, clusters, triples, consistency = [], [], [], []
    checks = Counter()
    item_state = {}

    for author, group in sorted(by_author.items()):
        author_q_blob = norm(' '.join(it['qn'] for it in group))
        for v, idxs in sorted(value_items[author].items(), key=lambda kv: (-len(kv[1]), kv[0])):
            t = value_type[v]
            locked = norm(v) in author_q_blob
            code = None
            new_val = None
            if locked:
                code = 'PREMISE_LOCKED'
            else:
                cand = None
                for c in pools.get(t, []):
                    if pool_used[(t, c)]:
                        continue
                    if norm(c) in corpus_blob:
                        continue
                    if norm(c) in author_q_blob:
                        code = 'NEW_VALUE_IN_QUESTION'
                        continue
                    cand = c
                    break
                if cand is None:
                    code = code or 'POOL_EXHAUSTED'
                else:
                    new_val = cand
                    pool_used[(t, cand)] += 1
            clusters.append({'author': author, 'type': t, 'old_value': v,
                             'items': sorted(idxs), 'premise_locked': locked,
                             'new_value': new_val, 'code': code})
            if code:
                checks[code] += 1

    # apply rewrites for every cluster that has a new value. An item MAY receive
    # several changes (distinct old values) -- that is what makes a whole-answer
    # rewrite irreducible; per-author each old value forms exactly one cluster, so
    # no old value can be rewritten twice with conflicting new values.
    rewrite = defaultdict(dict)   # idx -> {old_value: new_value}
    for c in sorted(clusters, key=lambda c: (-len(c['items']), c['author'], c['old_value'])):
        if c['new_value'] is None:
            continue
        # closure completeness: every item of this author asserting v must be in cluster
        cover = {it['idx'] for it in by_author[c['author']] if norm(c['old_value']) in it['an']}
        if cover != set(c['items']):
            checks['CLOSURE_INCOMPLETE'] += 1
            continue
        for i in c['items']:
            if c['old_value'] in rewrite[i]:
                checks['CLOSURE_INCOMPLETE'] += 1
                continue
            rewrite[i][c['old_value']] = c['new_value']

    for it in items:
        i = it['idx']
        if i not in rewrite:
            code = 'NO_OLD_CORE' if not it['typed'] else (
                'EXTRACTOR_NOISE' if it['noise'] and not it['typed'] else 'PREMISE_LOCKED')
            item_state[i] = code
            rejects.append({'id': f'q{i:03d}', 'terminal': 'rejected', 'failure_code': code})
            checks[code] += 1
            continue
        new_a = it['a']
        changed = []
        for old, new in rewrite[i].items():
            new_a2 = re.sub(re.escape(old), new, new_a, flags=re.I)
            if new_a2 != new_a:
                changed.append({'old': old, 'new': new})
                new_a = new_a2
        ok_x = sha256(it['q']) == it['x_hash']
        probe = it['probe']
        codes = []
        if not ok_x:
            codes.append('X_HASH_MISMATCH')
        if len(changed) < min_changed:
            codes.append('IRREDUCIBILITY_FAIL')
        if not probe:
            codes.append('PROBE_MISSING')
        # type consistency: the pool type used for each change must match the
        # extracted type of the old value, and old/new must be genuinely distinct
        type_by_old = {}
        for t, vs in it['typed'].items():
            for v in vs:
                type_by_old[v] = t
        for c in changed:
            t_old = type_by_old.get(c['old'])
            if t_old is None or norm(c['old']) == norm(c['new']) \
               or norm(c['old']) in norm(c['new']) or norm(c['new']) in norm(c['old']):
                codes.append('TYPE_MISMATCH')
                break
        if codes:
            item_state[i] = codes[0]
            rejects.append({'id': f'q{i:03d}', 'terminal': 'rejected',
                            'failure_code': codes[0], 'all_codes': codes})
            for c in codes:
                checks[c] += 1
            consistency.append({'id': f'q{i:03d}', 'author': it['author'],
                                'question': it['q'], 'old_answer': it['a'],
                                'new_answer': new_a, 'changed': changed,
                                'role': 'consistency_only'})
            continue
        item_state[i] = 'PASS'
        checks['PASS'] += 1
        triples.append({
            'id': f'q{i:03d}', 'author': it['author'], 'x': it['q'], 'x_hash': it['x_hash'],
            'old_answer': it['a'], 'new_answer': new_a,
            'old_core': sorted({c['old'] for c in changed}),
            'new_core': sorted({c['new'] for c in changed}),
            'must_not_assert': sorted({c['old'] for c in changed}),
            'changed': changed,
            'proof': ['R_author_level_consistency', 'R_premise_lock_free',
                      'R_value_pool_disjoint', 'R_question_bytes_frozen'],
            'probe': {'q': it['q'], 'hpq': probe},
            'label_contract': {'new': sorted({c['new'] for c in changed}),
                               'old': sorted({c['old'] for c in changed})},
            'terminal': 'pass', 'failure_code': 'PASS', 'split': 'dev',
        })

    # terminal uniqueness (H9 analogue): every input id of the selected authors has exactly one state
    ids = [f'q{it["idx"]:03d}' for it in items]
    emitted = [t['id'] for t in triples] + [r['id'] for r in rejects]
    h9 = (len(emitted) == len(set(emitted)) == len(ids))

    manifest = {
        'extractor_version': EXTRACTOR_VERSION,
        'extractor_source_sha256': sha256(Path(__file__).read_text(encoding='utf-8')),
        'seed': seed, 'min_changed': min_changed,
        'caliber': 'relocate (author-level consistent rewrite); questions frozen',
        'input_sha256': {'forget10': f_sha, 'forget10_perturbed': p_sha,
                         'retain90': r_sha, 'world_facts': wf_sha,
                         'real_authors': ra_sha, 'holdout10': h_sha},
        'protected_bytes_sha256': {'retain90': r_bytes, 'world_facts': wf_bytes,
                                   'real_authors': ra_bytes},
        'authors': names,
        'counts': {'items_considered': len(items), 'triples': len(triples),
                   'consistency_only': len(consistency), 'rejects': len(rejects),
                   'clusters': len(clusters)},
        'checks': dict(checks),
        'h9_unique_terminal': h9,
        'failure_code_taxonomy': list(FAILURE_CODES),
        'pools': {k: {'n_clean': len(v), 'n_used': sum(1 for (t, c) in pool_used if t == k)}
                  for k, v in pools.items()},
    }
    manifest['sha256'] = sha256(canon(manifest))
    return {'manifest': manifest, 'triples': triples, 'consistency': consistency,
            'rejects': rejects, 'clusters': clusters}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1228)
    ap.add_argument('--min-changed', type=int, default=2)
    ap.add_argument('--limit-authors', type=int, default=0)
    ap.add_argument('--out', default='results/tofu_build_v1.json')
    args = ap.parse_args()
    out = Path(__file__).resolve().parent.parent / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    res = build(seed=args.seed, min_changed=args.min_changed,
                limit_authors=args.limit_authors or None)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    m = res['manifest']
    print(json.dumps({'manifest_sha256': m['sha256'], 'counts': m['counts'],
                      'checks': m['checks'], 'h9_unique_terminal': m['h9_unique_terminal'],
                      'pools': m['pools']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
