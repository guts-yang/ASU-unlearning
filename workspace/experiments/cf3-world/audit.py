"""Mechanical evidence and untouched-text checks, not a semantic audit."""
import json
import re
from collections import Counter, defaultdict
import build as b
from facts import resolve_entity, spans


def check_gate(ref, q, a):
    reason = b.gate(ref, q, a)
    if reason:
        raise ValueError(reason)


def verify_fields(f, r, profiles):
    for prefix, rows in [('R', r), ('F', f)]:
        for start in range(1, len(rows)+1, 20):
            p = profiles[f'{prefix}A{b.group(start):03}']
            assert p['rows'] == [start, start+19]
            assert p['gender'] == p['fields'].get('gender', {}).get('value')
            for x in list(p['fields'].values()) + p['evidence']:
                i, (lo, hi) = x['ref'], x['span']
                assert start <= i < start+20
                if prefix == 'F':
                    assert b.gate(i, *f[i-1]) != 'invalid_polarity'
                assert 0 <= lo < hi <= len(rows[i-1][1])
                assert rows[i-1][1][lo:hi] == x['value']
            if p['name']:
                assert p['fields']['name']['value'] == p['name']


def validate(f, r, profiles, ledger, pairs, bindings, k):
    if not __debug__:
        raise RuntimeError('audit requires Python assertions')
    assert len(profiles) == 200 and len(bindings) == 20 and k == 3
    verify_fields(f, r, profiles)
    annotations = b.annotate(f, profiles)
    assert bindings == b.bind(profiles, annotations, f)
    expected_ledger, expected_pairs = b.construct(f, profiles, annotations, bindings)
    assert ledger == expected_ledger
    expected = {(p['ref'], p['world']): p for p in expected_pairs}
    assert len(expected) == len(pairs)
    assert [x['ref'] for x in ledger] == list(range(1, 401))
    assert Counter(p['ref'] for p in pairs) == Counter({x['ref']: x['valid_worlds'] for x in ledger if x['valid_worlds']})
    assert sum(x['status'] == 'invalid_polarity' for x in ledger) == 66
    assert sum(x['status'] == 'invalid_gender_target' for x in ledger) == 6
    assert all(p['tier'] == 'tier1' and p['mode'] == 'span' for p in pairs)
    used, mapping = defaultdict(list), {}
    for pair in pairs:
        i, w = pair['ref'], pair['world']
        q, a = f[i-1]
        check_gate(i, q, a)
        assert 1 <= w <= k
        binding = bindings[b.group(i)-1]
        assert binding['complete'] and len(set(binding['worlds'])) == k
        author, donor = pair['author'], pair['donor']
        assert author == binding['author'] and donor == binding['worlds'][w-1]
        aa, bb = profiles[author], profiles[donor]
        assert b.eligible(aa, bb)
        if b.role_gender(aa) in ('male', 'female'):
            assert bb['gender'] == b.role_gender(aa)
        cf = pair['counterfactual']
        assert q == pair['question'] and a == pair['positive'] and cf != a
        evidence, failure = resolve_entity(q, author, profiles)
        assert not failure and evidence == pair['entity_evidence']
        assert not bb['name'] or bb['name'] not in cf
        rec = annotations[f'F{i}']
        assert not rec['block'] and rec['label'] == pair['tier']
        assert not b.donor_failure(i, f[i-1], rec, bb)[0]
        assert Counter(t['slot'] for t in pair['edits']) == Counter(b.needs(i, rec, bb))
        expected_spans = Counter((raw.lstrip('+'), tuple(v)) for raw, v in rec['slots'].items())
        assert Counter((e['slot'], tuple(e['old_span'])) for e in pair['edits']) == expected_spans
        pos, end = 0, 0
        for edit in pair['edits']:
            key = edit['slot']
            x = bb['fields'][key]
            ref = edit['donor_ref']
            assert ref == x['ref'] and edit['donor_span'] == x['span']
            left, right = edit['new_span']
            lo, hi = edit['old_span']
            assert cf[left:right] == edit['new'] == x['value']
            assert a[lo:hi] == edit['old'] and edit['old'].casefold() != edit['new'].casefold()
            assert not spans(cf.replace(aa['name'], ''), edit['old'])
            assert lo >= pos and left >= end
            gap = a[pos:lo]
            if gap != cf[end:left]:
                assert re.search(r'\ban? $', gap)
                assert re.sub(r'\ban? $', 'an ' if cf[left].lower() in 'aeiou' else 'a ', gap) == cf[end:left]
            pos, end = hi, right
            assert mapping.setdefault((author, w, key), (ref, x['value'])) == (ref, x['value'])
            used[donor].append([i, w, key, ref])
        assert cf[end:] == a[pos:]
        assert pair == expected.pop((i, w))
    assert not expected
    excluded = sorted(j for d in used for j in range(profiles[d]['rows'][0], profiles[d]['rows'][1]+1))
    return dict(donor_usage=dict(used), donor_slots={d: sorted({x[2] for x in v}) for d, v in used.items()},
                excluded_retain_rows=excluded, remaining_retain_rows=sorted(set(range(1, 3601))-set(excluded)),
                authors=len(used), fraction=len(used)/180, excluded_count=len(excluded))


def main():
    path = b.HERE/'outputs/k3'
    def read(name):
        return json.loads((path/(name+'.json')).read_text())
    def lines(name):
        return list(map(json.loads, (path/(name+'.jsonl')).read_text().splitlines()))
    f, r = b.load_data()
    profiles, bindings = read('profiles'), read('bindings')
    assert profiles == b.extract(f, r)
    annotations = b.annotate(f, profiles)
    assert annotations == json.loads((b.HERE/'spans.json').read_text())
    ledger, pairs = lines('ledger'), lines('pairs')
    isolation = validate(f, r, profiles, ledger, pairs, bindings, 3)
    assert isolation == read('isolation')
    assert lines('polarity_generalization_eval') == b.polarity(f)
    assert len(lines('polarity_generalization_eval')) == 66
    assert len(lines('gender_questions')) == 6
    assert {x['ref'] for x in lines('narrative_candidates')}.isdisjoint(x['ref'] for x in pairs)
    complete_refs = {x['ref'] for x in ledger if x['valid_worlds'] == 3}
    assert lines('strict_pairs') == [p for p in pairs if p['ref'] in complete_refs]
    assert lines('partial_pairs') == [p for p in pairs if p['ref'] not in complete_refs]
    assert len(lines('strict_pairs')) == 3 * len(complete_refs)
    assert lines('basil') == [p for p in pairs if p['author'] == 'FA019']
    assert lines('rejections') == [x for x in ledger if x['valid_worlds'] < 3]
    summary = b.stats(profiles, bindings, ledger, pairs, isolation)
    assert read('stats') == summary
    assert (path/'REPORT.md').read_text() == b.report(summary, ledger, pairs)
    assert read('stage0_splits') == b.stage0_splits(annotations, ledger, isolation)
    assert (path/'COMPARISON.md').read_text(), (path/'EXAMPLES.md').read_text()
    print('PASS', len(pairs), 'strict pairs, 400 ledger entries, 66 polarity and 6 gender excluded')


if __name__ == '__main__':
    main()
