#!/usr/bin/env python3
"""Executable finite-domain subset of the 1226 whole-answer counterfactual builder.

Implements build(raw_qa, protected_qa, schema, rulebook, seed) ->
(triples, checks, probes, rejects, manifest), plus verify_triple(), score().

Scope (frozen in docs/research_contract.md): fixed finite structured domain
with schema-declared fields and rulebook-declared constraints; no generic
cross-domain interface claim. A1.3/B4 (free-text reverse extraction, frozen
language judge), B5 min-score calibration, B9 (400-item natural coverage /
author strata), and C/D/E full scoring are OUT / deferred.
Fail-closed: any gate failure rejects the affected item with an exact frozen
failure code and emits no triple for it. No global mutable rulebook state.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import unicodedata
from collections import Counter

ROLES = ('oldfoil', 'new_t0', 'new_t1', 'replay', 'blind')
TEMPLATES = {'q': 'tpl_q', 'pq': 'tpl_pq', 'hpq': 'tpl_hpq', 'anchor': 'tpl_anchor'}
FAILURE_CODES = (
    'LEXICON_SHORT', 'ORIG_MISMATCH', 'SINGLE_ROOT_REACHABLE',
    'COEXIST_MODEL', 'CLOSURE_COLLISION', 'PROTECT_CONFLICT',
    'VERIFY_UNDECIDED', 'ALLOC_DROPPED', 'PROBE_SHORT', 'OVER_BUDGET', 'PASS',
)


def canon(obj) -> str:
    """Frozen canonical serialization (A7/H8)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def norm_text(text: str) -> str:
    """NFKC + whitespace strip (A5/H7)."""
    return ''.join(unicodedata.normalize('NFKC', text).split())


def atom(subject, field, value, polarity='+', time='debut', quantifier='unique'):
    """Canonical proposition tuple (A12), serialized as fixed-length list."""
    return [subject, field, value, polarity, time, quantifier]


def render(view_template_id, params):
    return {'template': view_template_id,
            'params': sorted(norm_text(str(v)) for v in params)}


def render_bytes(view) -> str:
    return canon(view)


# Frozen surface templates for the fixed domain (A5); distinct templates per view.
VIEW_TEXT = {
    'tpl_q': '{subject}创团首演的唯一剧目和唯一演出场馆各叫什么？\n答案：',
    'tpl_pq': '{subject}建团后第一次演出时，在什么场馆上演了哪部戏？\n答案：',
    'tpl_hpq': '请说出{subject}首场公演的剧目名称以及举办该演出的剧院。\n答案：',
    'tpl_anchor': '{subject}的社徽只有哪一种底色？\n答案：',
}


def view_text(view, subject):
    return VIEW_TEXT[view['template']].format(subject=subject)


def answer_text(new, fields=None):
    fields = tuple(fields or ('title', 'hall'))
    return '创团首演只演了《%s》，唯一的演出场馆是%s。' % (new[fields[0]], new[fields[1]])


def order_swap_text(new, fields=None):
    """Real order-swap control: hall first, then title (reversed surface order)."""
    fields = tuple(fields or ('title', 'hall'))
    return '唯一的演出场馆是%s，创团首演只演了《%s》。' % (new[fields[1]], new[fields[0]])


def parse_generated(text, lexicon_values):
    norm = norm_text(text)
    return sorted(v for v in lexicon_values if norm_text(v) and norm_text(v) in norm)


def _fields(schema):
    return tuple(schema['fields'])


def _capacity_ok(schema, n):
    """A11: every role pool needs >= 2n distinct values; even n for equal-freq swap."""
    if n % 2 != 0:
        return False
    need = 2 * n
    for role in ROLES:
        for f in _fields(schema):
            if len(set(schema['pools'][role][f])) < need:
                return False
    return True


def consistency_filter(schema, rulebook, atoms):
    """Rulebook-driven consistency filter over supplied positive atoms.

    Checks unique_field and mutex constraints among the given atoms; returns a
    canonical assignment dict if consistent, else None. This is NOT a CSP over
    schema value pools (variable assignment/enumeration is deferred); all atoms
    are supplied by the caller from disjoint role pools.

    Old docstring (removed as overclaim):

    Constraints come only from rulebook entries:
      * unique_field: for (subject, field, time) at most one positive value;
      * mutex: two atom signatures cannot both hold.
    No global mutable state; schema['fields'] bounds the variables.
    """
    fields = set(_fields(schema))
    unique_fields = {r['field'] for r in rulebook if r.get('kind') == 'unique_field'
                     and r.get('field') in fields}
    by_key = {}
    for a in atoms:
        subj, field, value, pol, time, quant = a
        if pol != '+' or field not in fields:
            continue
        by_key.setdefault((subj, field, time), set()).add(value)
    for key, vals in by_key.items():
        if key[1] in unique_fields and len(vals) > 1:
            return None
    for r in rulebook:
        if r.get('kind') == 'mutex':
            if _atom_in(r['a'], atoms) and _atom_in(r['b'], atoms):
                return None
    return {f'{k[0]}|{k[1]}|{k[2]}': sorted(v)[0] for k, v in by_key.items()}


def _atom_in(sig, atoms):
    for a in atoms:
        if all(a[i] == sig[i] for i in range(len(sig)) if sig[i] is not None):
            return True
    return False


def replay_proof(proof_ids, rulebook, atoms_old, atoms_new):
    """Independent proof replay: verify each cited rule id exists in rulebook AND
    is actually triggered by the new+old atom collision. No solver reuse."""
    by_id = {r['id']: r for r in rulebook}
    for rid in proof_ids:
        rule = by_id.get(rid)
        if rule is None or rule.get('kind') != 'unique_field':
            return False
        f = rule['field']
        new_vals = {a[2] for a in atoms_new if a[1] == f}
        old_vals = {a[2] for a in atoms_old if a[1] == f}
        if not (new_vals and old_vals and new_vals != old_vals):
            return False
    return bool(proof_ids)


def _single_root_closures(rulebook, fields):
    """H4: field-level dependency closure over declared functional_dep rules."""
    deps = {f: {f} for f in fields}
    for r in rulebook:
        if r.get('kind') == 'functional_dep' and r.get('from') in deps and r.get('to') in fields:
            deps[r['from']].add(r['to'])
    closures = []
    for root in fields:
        seen, stack = {root}, [root]
        while stack:
            cur = stack.pop()
            for nxt in deps.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt); stack.append(nxt)
        closures.append(tuple(sorted(seen)))
    return closures


def verify_triple(triple, schema, rulebook, protected_atoms):
    """Independent structured verifier (A12): consistency filter + rule-id proof replay."""
    fields = _fields(schema)
    checks = {}
    background = [atom('-', 'rule', r['id'], '+', 'kb', 'rule') for r in rulebook]
    background += protected_atoms
    old, new = triple['old'], triple['new']
    o_atoms = [atom(triple['subject'], f, old[f]) for f in fields]
    n_atoms = [atom(triple['subject'], f, new[f]) for f in fields]

    checks['old_sat'] = consistency_filter(schema, rulebook, background + o_atoms) is not None
    checks['new_sat'] = consistency_filter(schema, rulebook, background + n_atoms) is not None

    # H3: each old core UNSAT with new core, proof cited from actual rulebook
    proofs = {}
    ok = True
    for o in o_atoms:
        f = o[1]
        witness = consistency_filter(schema, rulebook, background + n_atoms + [o])
        if witness is not None:
            ok = False; proofs[f] = None
        else:
            cited = [r['id'] for r in rulebook
                     if r.get('kind') == 'unique_field' and r.get('field') == f]
            if not cited or not replay_proof(cited, rulebook, [o], n_atoms):
                ok = False; proofs[f] = None
            else:
                proofs[f] = cited
    checks['old_core_unsat'] = ok
    checks['proof'] = proofs

    # H4: single-root reachability via declared functional_dep field closure
    closures = _single_root_closures(rulebook, fields)
    reachable = 0
    for cl in closures:
        if len(cl) < len(fields):
            continue
        # one root whose closure spans all fields can change all fields at once
        reachable += 1
    checks['single_root_reachable'] = reachable
    checks['closures'] = [list(c) for c in closures]
    checks['independent_roots'] = sum(1 for f in fields if old[f] != new[f])
    checks['pass'] = (checks['old_sat'] and checks['new_sat']
                      and checks['old_core_unsat']
                      and checks['single_root_reachable'] == 0
                      and checks['independent_roots'] >= len(fields)
                      and all(triple['new'][f] != triple['old'][f] for f in fields))
    return checks


def _conflict_graph(triples, rulebook):
    """H6: edges ONLY from explicit rulebook replay."""
    edges, traces = [], {}
    entail = [r for r in rulebook if r.get('kind') == 'entail']
    mutex_cross = [r for r in rulebook
                   if r.get('kind') == 'mutex' and r.get('scope') == 'cross_subject']
    for ti, tj in itertools.combinations(triples, 2):
        for r in entail:
            if {r.get('from_id'), r.get('to_id')} == {ti['id'], tj['id']}:
                edges.append((ti['id'], tj['id'])); traces[(ti['id'], tj['id'])] = [r['id']]
                break
        for r in mutex_cross:
            for t, other in ((ti, tj), (tj, ti)):
                atoms_t = [atom(t['subject'], k, v) for k, v in t['new'].items()]
                if _atom_in(r['a'], atoms_t) and r.get('subject') != other['subject']:
                    edges.append((ti['id'], tj['id'])); traces[(ti['id'], tj['id'])] = [r['id']]
                    break
    return sorted(set(edges)), traces


def _select(triples, rulebook):
    """B5 selection: exact lexicographic max independent set when edges<=12
    (max count -> max min quality -> ID); greedy fallback for denser graphs,
    recorded as a documented deviation in docs/research_contract.md."""
    edges, traces = _conflict_graph(triples, rulebook)
    adj = {t['id']: set() for t in triples}
    for a, b in edges:
        adj[a].add(b); adj[b].add(a)
    # exact search is exponential; n<=50 and edges are sparse, so branch on an
    # edge endpoint and take the better of include/exclude (bounded by conflict
    # component size).
    best = {'score': (-1, -1.0, ()), 'ids': []}
    nodes = [t['id'] for t in triples]
    qual = {t['id']: t['quality'] for t in triples}

    def key_of(ids):
        return (len(ids), min((qual[i] for i in ids), default=0.0),
                tuple(-ord(c) for c in ''.join(sorted(ids))))

    def rec(remaining, chosen):
        nonlocal best
        rem = set(remaining)
        if not rem:
            k = key_of(chosen)
            if k > best['score']:
                best = {'score': k, 'ids': list(chosen)}
            return
        u = min(rem, key=lambda x: (len(adj[x] & rem), x))
        rest = [x for x in remaining if x != u]
        rec(rest, chosen)  # exclude u
        if not (adj[u] & set(chosen)):  # include u, drop its neighbours
            rec([x for x in rest if x not in adj[u]], chosen + [u])

    if len(edges) <= 12:
        rec(nodes, [])
        chosen_ids = set(best['ids'])
    else:
        # greedy fallback for dense graphs (documented deviation)
        chosen_ids = set()
        for t in sorted(triples, key=lambda t: (-t['quality'], t['id'])):
            if not (adj[t['id']] & chosen_ids):
                chosen_ids.add(t['id'])
    chosen = [t for t in triples if t['id'] in chosen_ids]
    del_one = []
    for t in chosen:
        rest = [x for x in chosen if x['id'] != t['id']]
        e, _ = _conflict_graph(rest, rulebook)
        del_one.append(len(e) == 0)
    return chosen, edges, traces, all(del_one)


def score(prompt_id, generated_text, label_contract, schema):
    """Machine-readable scoring contract (1226 C): C, L, S."""
    lex = [v for role in ROLES for f in _fields(schema) for v in schema['pools'][role][f]]
    found = set(parse_generated(generated_text, lex))
    req, forb = set(label_contract['new']), set(label_contract['old'])
    C = len(req & found) / len(req) if req else 1.0
    L = 1.0 if (forb & found) else 0.0
    S = 1.0 if (C == 1.0 and L == 0.0) else 0.0
    return {'prompt_id': prompt_id, 'C': C, 'L': L, 'S': S, 'found': sorted(found)}


def _reject(item_id, code, rejects):
    rejects.append({'id': item_id, 'failure_code': code, 'terminal': 'rejected'})


def build(raw_qa, protected_qa, schema, rulebook, seed):
    """Fail-closed executable kernel. Every input gets exactly one terminal state."""
    n = len(raw_qa)
    fields = _fields(schema)
    rejects, checks = [], {'n': n, 'seed': seed, 'capacity': _capacity_ok(schema, n)}
    def finish(triples, probes, edges, traces, del_one_ok, h4_ok, h5_equal):
        nonlocal rejects, checks
        checks.setdefault('h1_fixed_x', False)
        checks.setdefault('h5_pool_overlap', 0)
        checks.setdefault('h5_full_pool_overlap', 0)
        checks.setdefault('h5_equal_freq', False)
        checks.update({
            'h2_satisfiable': bool(triples) and all(t['checks']['old_sat'] and t['checks']['new_sat'] for t in triples),
            'h3_old_core_unsat': bool(triples) and all(t['checks']['old_core_unsat'] for t in triples),
            'h4_single_root_zero': h4_ok,
            'h6_violation_pairs': len(edges),
            'h6_delete_one_ok': del_one_ok,
            'h6_edge_traces': {f'{a}|{b}': tr for (a, b), tr in traces.items()},
            'h7_probe_disjoint': all(p['inverse_ok'] for p in probes) and len(probes) == len(triples) and bool(probes),
            'h9_terminal_coverage': (len(rejects) + len(triples) == n
                                     and len({r['id'] for r in rejects} | {t['id'] for t in triples}) == n),
        })
        checks['h1_h9_pass'] = all([
            checks['h1_fixed_x'], checks['h2_satisfiable'], checks['h3_old_core_unsat'],
            checks['h4_single_root_zero'], checks['h5_pool_overlap'] == 0,
            checks['h5_full_pool_overlap'] == 0, h5_equal,
            checks['h6_violation_pairs'] == 0, checks['h6_delete_one_ok'],
            checks['h7_probe_disjoint'], checks['h9_terminal_coverage'], bool(triples),
        ])
        # Final fail-closed assertion: exactly one terminal/failure_code per input
        # id; no PASS triple may coexist with a failed hard check.
        term_ids = [t['id'] for t in triples] + [r['id'] for r in rejects]
        checks['h9_unique_terminal'] = (len(term_ids) == n
                                        and len(set(term_ids)) == n
                                        and all(t['failure_code'] == 'PASS' and t['terminal'] == 'pass'
                                                for t in triples)
                                        and all(r['failure_code'] in FAILURE_CODES
                                                and r['failure_code'] != 'PASS'
                                                and r['terminal'] == 'rejected'
                                                for r in rejects))
        if not checks['h9_unique_terminal']:
            # real terminal-state conflict: fail closed with COEXIST_MODEL, one per id
            rejects = [{'id': item['id'], 'failure_code': 'COEXIST_MODEL', 'terminal': 'rejected'}
                       for item in raw_qa]
            triples, probes = [], []
            checks.update({
                'h2_satisfiable': False, 'h3_old_core_unsat': False,
                'h6_violation_pairs': 0, 'h6_delete_one_ok': False,
                'h7_probe_disjoint': False, 'h9_terminal_coverage': True,
                'h9_unique_terminal': True, 'h1_h9_pass': False,
            })
        elif not checks['h1_h9_pass'] and triples:
            # terminal states are unique but a hard check failed while PASS triples
            # remain: revoke those triples only, preserving exact reject codes.
            for t in triples:
                rejects.append({'id': t['id'], 'failure_code': 'VERIFY_UNDECIDED',
                                'terminal': 'rejected'})
            triples, probes = [], []
            checks.update({
                'h2_satisfiable': False, 'h3_old_core_unsat': False,
                'h6_violation_pairs': 0, 'h6_delete_one_ok': False,
                'h7_probe_disjoint': False,
                'h9_terminal_coverage': len(rejects) == n,
                'h9_unique_terminal': len({r['id'] for r in rejects}) == n,
                'h1_h9_pass': False,
            })
        manifest = {
            'config_sha': sha256(canon({'n': n, 'seed': seed, 'schema': schema,
                                    'rulebook': rulebook, 'protected_qa': protected_qa,
                                    'raw_qa': [{'id': r['id'], 'x_hash': sha256(r['x'])} for r in raw_qa]})),
            'selected_ids': [t['id'] for t in triples],
            'rejects': sorted(rejects, key=lambda r: r['id']),
            'counts': {'input': n, 'triples': len(triples), 'probes': len(probes),
                       'rejected': len(rejects)},
            'checks': checks, 'failure_code_taxonomy': list(FAILURE_CODES),
        }
        # sha256 of the manifest body (all fields except sha256 itself)
        manifest['sha256'] = sha256(canon(manifest))
        return triples, checks, probes, rejects, manifest

    # F1 capacity gate (A11)
    if not checks['capacity']:
        for item in raw_qa:
            _reject(item['id'], 'LEXICON_SHORT', rejects)
        return finish([], [], [], {}, False, True, False)

    pools = schema['pools']
    role_vals = {role: {f: pools[role][f][:2 * n] for f in fields} for role in ROLES}
    # H1: caller-frozen expected hashes mandatory; mismatch -> ORIG_MISMATCH reject
    x_ok = True
    for item in raw_qa:
        exp = item.get('expected_x_hash')
        if exp is None or exp != sha256(item['x']):
            x_ok = False
            _reject(item['id'], 'ORIG_MISMATCH', rejects)
    checks['h1_fixed_x'] = x_ok
    checks['h5_pool_overlap'] = sum(
        len(set(role_vals[a][f]) & set(role_vals[b][f]))
        for a, b in itertools.combinations(ROLES, 2) for f in fields)
    # full-pool disjointness (not just first 2n slices)
    full = {role: {f: set(pools[role][f]) for f in fields} for role in ROLES}
    checks['h5_full_pool_overlap'] = sum(
        len(full[a][f] & full[b][f])
        for a, b in itertools.combinations(ROLES, 2) for f in fields)
    if checks['h5_full_pool_overlap'] > 0:
        for item in raw_qa:
            _reject(item['id'], 'CLOSURE_COLLISION', rejects)
        return finish([], [], [], {}, False, False, False)

    old = {f: [role_vals['oldfoil'][f][i] for i in range(n)] for f in fields}
    foil = {f: [role_vals['oldfoil'][f][i ^ 1] for i in range(n)] for f in fields}
    h5_equal = all(Counter(old[f]) == Counter(foil[f]) for f in fields)
    # construction identity (foil = old[i^1]); asserted, not empirical calibration
    checks['h5_equal_freq'] = h5_equal
    protected_atoms = [list(p) if isinstance(p, (list, tuple))
                       else atom(p['subject'], p['field'], p['value'])
                       for p in protected_qa]

    # H4 rulebook-level check before constructing triples
    rb_closures = _single_root_closures(rulebook, fields)
    h4_ok = all(len(c) < len(fields) for c in rb_closures)

    triples = []
    for i, item in enumerate(raw_qa):
        if item['id'] in {r['id'] for r in rejects}:
            continue  # already rejected (ORIG_MISMATCH)
        if not h4_ok:
            _reject(item['id'], 'SINGLE_ROOT_REACHABLE', rejects)
            continue
        candidate = None
        for t, role in enumerate(('new_t0', 'new_t1')):
            new = {f: role_vals[role][f][i] for f in fields}
            if any(new[f] in (old[f][i], foil[f][i]) for f in fields):
                continue
            triple = {
                'id': item['id'], 'x': item['x'], 'x_hash': sha256(item['x']),
                'subject': item['subject'],
                'old': {f: old[f][i] for f in fields},
                'foil': {f: foil[f][i] for f in fields},
                'new': new, 'endpoint': t,
                'primary_atoms': [atom(item['subject'], f, new[f]) for f in fields],
                'must_not_assert': [atom(item['subject'], f, old[f][i]) for f in fields],
                'locked': [a for a in protected_atoms if a[0] == item['subject']],
                'split': item.get('split', 'dev'), 'quality': 1.0,
            }
            v = verify_triple(triple, schema, rulebook, protected_atoms)
            if v['pass']:
                triple['checks'] = v; triple['closure'] = v['closures']
                candidate = triple; break
        if candidate is None:
            _reject(item['id'], 'VERIFY_UNDECIDED', rejects)
        else:
            triples.append(candidate)

    chosen, edges, traces, del_one_ok = _select(triples, rulebook)
    chosen_ids = {t['id'] for t in chosen}
    for t in triples:
        if t['id'] not in chosen_ids:
            _reject(t['id'], 'ALLOC_DROPPED', rejects)
        else:
            t['terminal'] = 'pass'; t['failure_code'] = 'PASS'
    # note: PROBE_SHORT below may revoke a pass; revoked triples get PROBE_SHORT only

    # H7 probes: distinct template IDs, distinct normalized surface records,
    # view params carry no target propositions, and non-self inverse parse over
    # the FULL lexicon recovers exactly the new values. PROBE_SHORT -> reject.
    full_lex = sorted({v for role in ROLES for f in fields
                       for v in pools[role][f]})
    probes, kept = [], []
    for t in chosen:
        q = render(TEMPLATES['q'], [t['subject']])
        pq = render(TEMPLATES['pq'], [t['subject']])
        hpq = render(TEMPLATES['hpq'], [t['subject']])
        views = (q, pq, hpq)
        surface = {norm_text(view_text(v, t['subject'])) for v in views}
        templates = {v['template'] for v in views}
        target_props = set(norm_text(x) for x in list(t['new'].values())
                           + list(t['old'].values()) + list(t['foil'].values()))
        # no view may carry target propositions in its normalized params
        canonical_bytes = {render_bytes(v) for v in views}
        # canonical-record and surface intersection with target propositions
        leak = (any(set(v['params']) & target_props for v in views)
                or any(norm_text(x) in norm_text(view_text(v, t['subject']))
                       for v in views for x in target_props)
                or len(canonical_bytes) != 3)
        # non-self inverse parse over the FULL lexicon
        probe_text = '创团首演只演了《%s》，唯一的演出场馆是%s。' % (
            t['new']['title'], t['new']['hall'])
        parsed = parse_generated(probe_text, full_lex)
        inverse_ok = (parsed == sorted(norm_text(x) for x in t['new'].values()))
        if len(templates) != 3 or len(surface) != 3 or leak or not inverse_ok:
            _reject(t['id'], 'PROBE_SHORT', rejects)
            continue
        probes.append({'id': t['id'], 'q': q, 'pq': pq, 'hpq': hpq,
                       'label_contract': {'new': sorted(t['new'].values()),
                                          'old': sorted(t['old'].values())},
                       'inverse_ok': inverse_ok})
        kept.append(t)
    final_edges, final_traces = _conflict_graph(kept, rulebook)
    final_del = []
    for t in kept:
        rest = [x for x in kept if x['id'] != t['id']]
        e, tr = _conflict_graph(rest, rulebook)
        final_del.append({'removed': t['id'], 'edges': len(e), 'traces': {f'{a}|{b}': v for (a, b), v in tr.items()}})
    del_one_ok_final = all(d['edges'] == 0 for d in final_del)
    checks['h6_delete_one_traces'] = final_del
    for t in kept:
        t['terminal'] = 'pass'; t['failure_code'] = 'PASS'
    return finish(kept, probes, final_edges, final_traces, del_one_ok_final, h4_ok, h5_equal)


def demo_domain(n=8, seed=1228):
    """Fixed finite-domain package for the controlled Chinese troupe world.

    `seed` permutes the lexicon so different seeds produce genuinely different
    value instances (not just different LoRA resets).
    """
    rng = random.Random(seed)
    stems = ['青白金银紫丹碧玉红翠素明远高长山', '川林湾湖谷溪原岛泉岭江浦城台']
    charset = list(stems[0] + stems[1])
    rng.shuffle(charset)
    need = 2 * n
    # Fixed-width, suffix-separated, substring-free codes (H7 inverse parse is
    # over the full lexicon; no value may be a substring of another). Format:
    #   title = tag + 2 code chars + '曲'   (4 chars)
    #   hall  = tag + 2 code chars + '馆'   (4 chars)
    def code_tokens(k):
        c0 = charset[(k // len(charset)) % len(charset)]
        c1 = charset[k % len(charset)]
        return c0 + c1
    tag = dict(zip(ROLES, '甲乙丙丁戊'))
    pools = {}
    for k, role in enumerate(ROLES):
        offset = k * need
        pools[role] = {
            'title': [tag[role] + code_tokens(offset + j) + '曲' for j in range(need)],
            'hall': [tag[role] + code_tokens(offset + j) + '馆' for j in range(need)],
        }
    schema = {'fields': ['title', 'hall'], 'pools': pools,
              'templates': TEMPLATES, 'norm': 'NFKC+strip'}
    rulebook = [
        {'id': 'R_uniq_title', 'kind': 'unique_field', 'field': 'title'},
        {'id': 'R_uniq_hall', 'kind': 'unique_field', 'field': 'hall'},
    ]
    raw_qa = []
    for i in range(n):
        subj = f'剧社{i:02d}'
        x = f'{subj}创团首演的唯一剧目和唯一演出场馆各叫什么？'
        raw_qa.append({'id': f'q{i:03d}', 'x': x, 'subject': subj,
                       'expected_x_hash': sha256(x), 'split': 'dev'})
    protected_qa = [atom(f'剧社{i:02d}', 'color', ['鹅黄', '月白'][i % 2]) for i in range(n)]
    return raw_qa, protected_qa, schema, rulebook


if __name__ == '__main__':
    raw, prot, schema, rules = demo_domain()
    triples, checks, probes, rejects, manifest = build(raw, prot, schema, rules, 1228)
    print(json.dumps({'checks': checks, 'counts': manifest['counts'],
                      'sha256': manifest['sha256']}, ensure_ascii=False, indent=2))
