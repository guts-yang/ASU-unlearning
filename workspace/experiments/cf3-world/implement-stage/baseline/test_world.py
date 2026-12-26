import json
import unittest
from copy import deepcopy
import build
import audit


class Regression(unittest.TestCase):
    def test_rules(self):
        f,_=build.load_data()
        codes=[build.gate(i,*row) for i,row in enumerate(f,1)]
        self.assertEqual(codes.count('invalid_polarity'),65)
        self.assertEqual(codes.count('invalid_anchorless'),1)
        self.assertEqual(codes.count('invalid_gender_target'),6)
        with self.assertRaisesRegex(ValueError,'invalid_gender_target'):
            audit.check_gate(362,*f[361])
        self.assertFalse(build.coverage(300)['target_met'])
        self.assertTrue(build.coverage(301)['target_met'])
        a={'gender':'male','fields':{}}
        d={'gender':'male','fields':dict.fromkeys(build.CORE)}
        self.assertTrue(build.eligible(a,d))
        self.assertFalse(build.eligible({'gender':'female','fields':{}},d))
        self.assertEqual(build.missing(['genre','award'],d),['award'])
        del d['fields']['country']
        self.assertFalse(build.eligible(a,d))

    def test_missing_is_local(self):
        f,r=build.load_data()
        profiles=build.extract(f,r)
        spans=build.annotate(f,profiles)
        bindings=build.bind(profiles,spans)
        worlds=bindings[18]['worlds']
        del profiles[worlds[0]]['fields']['book2']
        self.assertTrue(build.eligible(profiles['FA019'],profiles[worlds[0]]))
        ledger,pairs=build.construct(f,profiles,spans,bindings)
        self.assertEqual(ledger[365]['status'],'partial')
        self.assertEqual(ledger[365]['worlds'][0]['missing'],['book2'])
        self.assertEqual([x['donor'] for x in pairs if x['ref']==366],worlds[1:])
        self.assertEqual([x['donor'] for x in pairs if x['ref']==364],worlds)
        self.assertFalse(any(x['ref']==362 for x in pairs))
        self.assertEqual(ledger[361]['status'],'invalid_gender_target')
        self.assertEqual(len(build.polarity(f)),65)

    def test_source_mismatch(self):
        f,r=build.load_data()
        p=build.extract(f,r)
        p['RA144']['fields']['father']['value']='invented'
        with self.assertRaises(AssertionError):
            audit.verify_fields(f,r,p)

    def test_mutations(self):
        f,r=build.load_data()
        path=build.HERE/'outputs/k3'
        def read(key):
            return json.loads((path/(key+'.json')).read_text())
        def rows(key):
            return list(map(json.loads,(path/(key+'.jsonl')).read_text().splitlines()))
        p,l,b,t=read('profiles'),rows('ledger'),read('bindings'),rows('pairs')
        audit.validate(f,r,p,l,t,b,3)
        for case in ('missing','mixed','question','extra'):
            with self.subTest(case=case):
                u=deepcopy(t)
                row=next(x for x in u if x['ref']==364)
                if case=='missing':
                    row['edits'].pop()
                if case=='mixed':
                    row['edits'][1]['donor_ref']=1
                if case=='question':
                    row['question']+='?'
                if case=='extra':
                    row['counterfactual']+='!'
                with self.assertRaises((AssertionError,ValueError)):
                    audit.validate(f,r,p,l,u,b,3)


if __name__=='__main__':
    unittest.main()
