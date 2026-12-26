"""Verify serialized artifacts and independently check evidence and untouched gaps."""
import json
import re
from collections import Counter,defaultdict
import build as b


def check_gate(ref,q,a):
    reason=b.gate(ref,q,a)
    if reason:
        raise ValueError(reason)


def verify_fields(f,r,profiles):
    for prefix,rows in [('R',r),('F',f)]:
        for start in range(1,len(rows)+1,20):
            p=profiles[f'{prefix}A{b.group(start):03}']
            assert p['rows']==[start,start+19]
            assert p['gender']==p['fields'].get('gender',{}).get('value')
            for x in list(p['fields'].values())+p['evidence']:
                i=x['ref']
                assert start<=i<start+20
                if prefix=='F':
                    assert b.gate(i,*f[i-1])!='invalid_polarity'
                lo,hi=x['span']
                assert 0<=lo<hi<=len(rows[i-1][1]) and rows[i-1][1][lo:hi]==x['value']
            if p['name']:
                assert p['fields']['name']['value']==p['name']


def validate(f,r,profiles,ledger,pairs,bindings,k):
    if not __debug__:
        raise RuntimeError('audit requires Python assertions')
    assert len(profiles)==200 and len(bindings)==20 and k==3
    verify_fields(f,r,profiles)
    annotations=b.annotate(f,profiles)
    assert bindings==b.bind(profiles,annotations)
    expected_ledger,expected_pairs=b.construct(f,profiles,annotations,bindings)
    assert ledger==expected_ledger
    expected={(row['ref'],row['world']):row for row in expected_pairs}
    assert len(expected)==len(pairs)
    assert [x['ref'] for x in ledger]==list(range(1,401))
    assert Counter(x['ref'] for x in pairs)==Counter({x['ref']:x['valid_worlds'] for x in ledger if x['valid_worlds']})
    assert sum(x['status']=='invalid_polarity' for x in ledger)==65
    assert sum(x['status']=='invalid_gender_target' for x in ledger)==6
    assert sum(x['status'] not in ('invalid_anchorless','invalid_polarity') for x in ledger)==334
    used=defaultdict(list)
    mapping={}
    for pair in pairs:
        i,w=pair['ref'],pair['world']
        q,a=f[i-1]
        check_gate(i,q,a)
        assert 1<=w<=k
        bind=bindings[b.group(i)-1]
        assert bind['complete'] and len(set(bind['worlds']))==k
        author,donor=pair['author'],pair['donor']
        assert author==bind['author'] and donor==bind['worlds'][w-1]
        aa,bb=profiles[author],profiles[donor]
        ag,bg=b.role_gender(aa),b.role_gender(bb)
        assert ag==bg and ag and b.CORE_FACTS<=bb['fields'].keys()
        if ag in ('male','female'):
            assert bb['gender']==ag and b.CORE<=bb['fields'].keys()
        cf=pair['counterfactual']
        assert q==pair['question'] and a==pair['positive'] and cf!=a
        assert aa['name'] in q and aa['name'] in cf and (not bb['name'] or bb['name'] not in cf)
        assert sum(x['name'] in q for x in profiles.values() if x['name'])==1
        forbidden=r'\b(?:she|hers?|herself)\b' if ag=='male' else (r'\b(?:he|him|his|himself)\b' if ag=='female' else r'\b(?:he|him|his|himself|she|hers?|herself)\b')
        assert not re.search(forbidden,cf,re.I)
        rec=annotations[f'F{i}']
        assert not rec['block'] and rec['label']==pair['tier']
        slots={s.lstrip('+'):v for s,v in rec['slots'].items()}
        keys=b.needs(i,rec,bb)
        assert Counter(t['slot'] for t in pair['edits'])==Counter(keys)
        if i in (23,125,164,185,364,168,189,369):
            assert {'father','mother'}<=slots.keys()
        if i in (24,186,366):
            assert {'book1','book2'}<=slots.keys()
        pos=end=0
        for edit in pair['edits']:
            key=edit['slot']
            x=bb['fields'][key]
            ref=edit['donor_ref']
            assert ref==x['ref'] and edit['donor_span']==x['span']
            left,right=edit['new_span']
            assert cf[left:right]==edit['new'] and x['value'] in edit['new']
            assert edit['old_span']==slots.get(key)
            if edit['old_span']:
                lo,hi=edit['old_span']
                assert a[lo:hi]==edit['old']
                assert edit['old'].casefold() not in cf.replace(aa['name'],'').casefold()
            if pair['tier']=='tier1':
                assert edit['new']==x['value'] and lo>=pos and left>=end
                gap=a[pos:lo]
                if gap!=cf[end:left]:
                    assert re.search(r'\ban? $',gap)
                    assert re.sub(r'\ban? $','an ' if cf[left].lower() in 'aeiou' else 'a ',gap)==cf[end:left]
                pos,end=hi,right
            assert mapping.setdefault((author,w,key),ref)==ref
            used[donor].append([i,w,key,ref])
        if pair['tier']=='tier1':
            assert cf[end:]==a[pos:]
        assert pair==expected.pop((i,w))
    assert not expected
    excluded=sorted(j for d in used for j in range(profiles[d]['rows'][0],profiles[d]['rows'][1]+1))
    return dict(donor_usage=dict(used),donor_slots={d:sorted({x[2] for x in v}) for d,v in used.items()},
                excluded_retain_rows=excluded,remaining_retain_rows=sorted(set(range(1,3601))-set(excluded)),
                authors=len(used),fraction=len(used)/180,excluded_count=len(excluded))


def main():
    path=b.HERE/'outputs/k3'
    def read(name):
        return json.loads((path/(name+'.json')).read_text())
    def lines(name):
        return list(map(json.loads,(path/(name+'.jsonl')).read_text().splitlines()))
    f,r=b.load_data()
    profiles,bindings=read('profiles'),read('bindings')
    assert profiles==b.extract(f,r)
    assert b.annotate(f,profiles)==json.loads((b.HERE/'spans.json').read_text())
    ledger,pairs=lines('ledger'),lines('pairs')
    isolation=validate(f,r,profiles,ledger,pairs,bindings,3)
    assert isolation==read('isolation')
    polarity=lines('polarity_generalization_eval')
    assert polarity==b.polarity(f) and len(polarity)==65
    assert {p['ref'] for p in polarity}.isdisjoint(p['ref'] for p in pairs)
    assert lines('basil')==[p for p in pairs if p['author']=='FA019']
    assert lines('rejections')==[x for x in ledger if x['valid_worlds']<3]
    summary=b.stats(profiles,bindings,ledger,pairs,isolation)
    assert read('stats')==summary
    assert (path/'REPORT.md').read_text()==b.report(summary,ledger,pairs)
    print('PASS',len(pairs),'pairs, 400 ledger entries, 65 held out, 180 retain profiles')


if __name__=='__main__':
    main()
