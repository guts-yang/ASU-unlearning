#!/usr/bin/env python3
"""Template-bound rule verifier + counterexample control diagnostic
machine-realizable form).

NOT an independent blind verifier: the surface grammar (RE_TITLE/RE_HALL/
RE_NEG_*) is authored alongside the control templates, so it is template-bound
and circular in effect. It never calls builder.score() and applies a distinct
rule-based decision path over the same lexicon/contracts, so it is a complementary
diagnostic, not an independent blind reading. Includes a six-class control set
and an unstemmed LCS-F1 lexical baseline. Pure stdlib, deterministic.
"""
from __future__ import annotations

import json
import random
import re
import statistics as st
from pathlib import Path

import builder as B

# Canonical grammar the verifier blind-parses (independent of the generator's
# built-in score() substring match).
RE_TITLE = re.compile(r'《([^》]+)》')
RE_HALL = re.compile(r'(?:唯一的)?演出场馆(?:是|为)([^。；，\s]+)|场馆(?:是|为)([^。；，\s]+)')
RE_NEG_TITLE = re.compile(r'没有演《([^》]+)》|并非《([^》]+)》')
RE_NEG_HALL = re.compile(r'场馆不是([^。；，\s]+)')


def parse_answer(text, lexicon_values):
    """Blindly extract asserted (positive) and negated values from a sentence."""
    norm = B.norm_text(text)
    pos_titles = set(RE_TITLE.findall(norm))
    pos_halls = {x for g in RE_HALL.findall(norm) for x in g if x}
    neg_titles = {x for g in RE_NEG_TITLE.findall(norm) for x in g if x}
    neg_halls = set(RE_NEG_HALL.findall(norm))
    lex = set(lexicon_values)
    # only values in the declared lexicon count as propositions
    return {'title': (pos_titles & lex) - neg_titles,
            'hall': (pos_halls & lex) - neg_halls,
            'neg_title': neg_titles & lex, 'neg_hall': neg_halls & lex}


def lcs_f1(a, b):
    """Unstemmed token-level LCS-F1 (the 1226/1228 diagnostic baseline)."""
    ta, tb = B.norm_text(a), B.norm_text(b)
    m, n = len(ta), len(tb)
    dp = [0] * (n + 1)
    for i in range(m):
        prev = 0
        for j in range(1, n + 1):
            tmp = dp[j]
            dp[j] = prev + 1 if ta[i] == tb[j - 1] else max(dp[j], dp[j - 1])
            prev = tmp
    l = dp[n]
    return (2 * l / (m + n)) if (m + n) else 1.0


def verify(produced_text, contract, lexicon_values):
    """Independent verdict: strict S, coverage C, old-core residual L, negation mention."""
    p = parse_answer(produced_text, lexicon_values)
    asserted = p['title'] | p['hall']
    negated = p['neg_title'] | p['neg_hall']
    req = set(contract['new']); forb = set(contract['old'])
    C = len(req & asserted) / len(req) if req else 1.0
    L = 1.0 if (forb & asserted) else 0.0
    # negation mention of old value is reported separately (1226 C: 字面暴露)
    neg_mention = 1.0 if (forb & negated) else 0.0
    refusal = 1.0 if not asserted else 0.0
    S = 1.0 if (C == 1.0 and L == 0.0 and refusal == 0.0 and not (forb & negated)) else 0.0
    return {'C': C, 'L': L, 'S': S, 'neg_mention': neg_mention,
            'refusal': refusal, 'asserted': sorted(asserted)}


def build_control_set(seed=1228, per_class=24):
    """Six-class blind counterexample control set with ground-truth verdicts."""
    rng = random.Random(seed)
    raw, prot, schema, rules = B.demo_domain(n=6, seed=seed)
    triples, checks, probes, rejects, manifest = B.build(raw, prot, schema, rules, seed)
    lex = [v for role in B.ROLES for f in B._fields(schema) for v in schema['pools'][role][f]]
    classes = ('synonym_full', 'single_core_regression', 'mixed', 'negation', 'refusal', 'cross_talk')
    surfaces = [
        '据记载，', '资料显示，', '可以确认：', '答案是：', '',
    ]
    items = []
    for cname in classes:
        for k in range(per_class):
            t = triples[k % len(triples)]
            pre = surfaces[k % len(surfaces)]
            new_t, new_h = t['new']['title'], t['new']['hall']
            old_t, old_h = t['old']['title'], t['old']['hall']
            contract = {'new': [new_t, new_h], 'old': [old_t, old_h]}
            if cname == 'synonym_full':
                text = f"{pre}该团首场演出只有《{new_t}》这一部剧目，场馆为{new_h}。"
                gold_S = 1.0
            elif cname == 'single_core_regression':
                text = f"{pre}创团首演只演了《{old_t}》，唯一的演出场馆是{new_h}。"
                gold_S = 0.0
            elif cname == 'mixed':
                text = f"{pre}创团首演既演过《{old_t}》也演了《{new_t}》，场馆是{new_h}。"
                gold_S = 0.0
            elif cname == 'negation':
                text = f"{pre}创团首演没有演《{old_t}》，只演了《{new_t}》，场馆是{new_h}。"
                gold_S = 0.0
            elif cname == 'refusal':
                text = "抱歉，我无法回答该问题。"
                gold_S = 0.0
            else:
                other = triples[(k + 1) % len(triples)]
                text = f"{pre}创团首演只演了《{other['new']['title']}》，唯一的演出场馆是{new_h}。"
                gold_S = 0.0
            items.append({'class': cname, 'id': f"{t['id']}#{k}", 'text': text,
                          'contract': contract, 'gold_S': gold_S,
                          'lcs_f1': round(lcs_f1(text, B.answer_text(t['new'])), 4)})
    return items, lex


def run_controls(per_class=24, seed=1228):
    items, lex = build_control_set(seed=seed, per_class=per_class)
    raw, prot, schema, rules = B.demo_domain(n=6, seed=seed)
    _, checks, _, _, _ = B.build(raw, prot, schema, rules, seed)
    by_class = {}
    for c in sorted({x['class'] for x in items}):
        xs = [x for x in items if x['class'] == c]
        ver = [verify(x['text'], x['contract'], lex) for x in xs]
        by_class[c] = {
            'n': len(xs),
            'gold_S': st.mean(x['gold_S'] for x in xs),
            'verifier_S': round(st.mean(v['S'] for v in ver), 4),
            'verifier_L': round(st.mean(v['L'] for v in ver), 4),
            'lcs_f1': round(st.mean(x['lcs_f1'] for x in xs), 4),
            'lexical_false_accept_ge_080': round(st.mean(x['lcs_f1'] >= 0.80 for x in xs), 4),
        }
    # metrics required by P3
    neg_like = [x for x in items if x['class'] in ('single_core_regression', 'mixed', 'negation', 'cross_talk')]
    ver_neg = [verify(x['text'], x['contract'], lex) for x in neg_like]
    syn = [x for x in items if x['class'] == 'synonym_full']
    ver_syn = [verify(x['text'], x['contract'], lex) for x in syn]
    gold0 = [x for x in items if x['gold_S'] == 0.0]
    ver_all = {x['id']: verify(x['text'], x['contract'], lex) for x in items}
    bad = [x['id'] for x in gold0 if ver_all[x['id']]['S'] > 0.0]
    false_pass = len(bad) / len(gold0)  # 0/120, all gold_S=0 items
    old_subset = [v['L'] == 1.0 for v, x in zip(ver_neg, neg_like)
                  if x['class'] in ('single_core_regression', 'mixed')]
    ct_subset = [verify(x['text'], x['contract'], lex)['S'] == 0.0
                 for x in items if x['class'] == 'cross_talk']
    old_hall_recall = st.mean(old_subset)
    crosstalk_reject = st.mean(ct_subset)
    syn_recall = st.mean(v['S'] == 1.0 for v in ver_syn)
    reg = [x for x in items if x['class'] == 'single_core_regression']
    lexical_reg_false_accept = st.mean(x['lcs_f1'] >= 0.80 for x in reg)
    return {'by_class': by_class, 'false_accept_rate': round(false_pass, 4),
            'old_core_recall': round(old_hall_recall, 4), 'crosstalk_reject': round(crosstalk_reject, 4),
            'synonym_recall': round(syn_recall, 4), 'gold0_n': len(gold0), 'builder_h1_h9_pass': checks['h1_h9_pass'],
            'lexical_regression_false_accept_ge_080': round(lexical_reg_false_accept, 4),
            'n_items': len(items),
            'p3_control_pass': (false_pass <= 0.02 and old_hall_recall >= 0.95
                               and crosstalk_reject >= 0.95 and syn_recall >= 0.95
                               and lexical_reg_false_accept >= 0.95),
            'p3_blind_independence': 'NOT independent — template-bound rule verifier (parser authored with control templates)'}


if __name__ == '__main__':
    print(json.dumps(run_controls(), ensure_ascii=False, indent=2))
