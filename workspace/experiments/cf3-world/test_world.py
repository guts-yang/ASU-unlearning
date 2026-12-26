import unittest
from collections import Counter
from copy import deepcopy
import build
import audit
import facts


class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f, cls.r = build.load_data()
        cls.profiles = build.extract(cls.f, cls.r)
        cls.annotations = build.annotate(cls.f, cls.profiles)
        cls.bindings = build.bind(cls.profiles, cls.annotations, cls.f)
        cls.ledger, cls.pairs = build.construct(cls.f, cls.profiles, cls.annotations, cls.bindings)

    def test_rules(self):
        codes = [build.gate(i, *row) for i, row in enumerate(self.f, 1)]
        self.assertEqual(codes.count('invalid_polarity'), 66)
        self.assertEqual(build.gate(299, *self.f[298]), 'invalid_polarity')
        self.assertEqual(codes.count('invalid_gender_target'), 6)
        self.assertIsNone(build.gate(61, *self.f[60]))
        with self.assertRaisesRegex(ValueError, 'invalid_gender_target'):
            audit.check_gate(362, *self.f[361])
        d = {'gender': 'male', 'fields': {k: {'value': k} for k in build.CORE}}
        self.assertTrue(build.eligible({'gender': 'male', 'fields': {}}, d))
        self.assertFalse(build.eligible({'gender': 'female', 'fields': {}}, d))
        self.assertEqual(build.missing(['genre', 'award'], d), ['award'])
        del d['fields']['country']
        self.assertFalse(build.eligible({'gender': 'male', 'fields': {}}, d))

    def test_new_fields_are_source_backed(self):
        p = self.profiles
        self.assertEqual(p['FA001']['fields']['language']['value'], 'English')
        self.assertEqual(p['FA014']['fields']['university']['value'], 'Harvard University')
        self.assertEqual(p['FA014']['fields']['major']['value'], 'Nutritional Sciences')
        self.assertEqual(p['FA018']['fields']['publication_interval']['value'], 'every 18 to 24 months')
        self.assertEqual(p['FA019']['fields']['career']['value'], 'early 1980s')
        audit.verify_fields(self.f, self.r, p)

    def test_intervals_include_units(self):
        vals = dict(facts.extra_candidates('How often does A publish books?', 'A publishes every two years.', 'A'))
        self.assertEqual(vals['publication_interval'], 'every two years')

    def test_reviewed_source_position_not_name_substring(self):
        country = self.profiles['FA019']['fields']['country']
        self.assertEqual(country['ref'], 363)
        self.assertEqual(country['span'], [50, 56])
        self.assertEqual(self.f[362][1][50:56], country['value'])

    def test_no_name_substring_constraint(self):
        for ref in (367, 378):
            self.assertFalse(facts.question_constraints(self.f[ref-1][0], self.profiles['FA019']))
        constraints = facts.question_constraints(self.f[4][0], self.profiles['FA001'])
        self.assertTrue(any(x['slot'] == 'father' for x in constraints))

    def test_surname_and_work_entities(self):
        for ref, expected in ((72, 'FA004'), (297, 'FA015'), (36, 'FA002')):
            evidence, reason = facts.resolve_entity(self.f[ref-1][0], expected, self.profiles)
            self.assertIsNone(reason)
            self.assertTrue(evidence)
        small = {'A': {'name': 'John Smith', 'fields': {}}, 'B': {'name': 'Jane Smith', 'fields': {}}}
        self.assertEqual(facts.resolve_entity('What did Smith write?', 'A', small)[1], 'invalid_entity_ambiguous')

    def test_identity_targets_not_partly_changed(self):
        self.assertEqual(self.ledger[0]['status'], 'reserved_identity_target')
        self.assertEqual(self.ledger[60]['status'], 'reserved_identity_target')
        self.assertFalse(any(p['ref'] in (1, 61) for p in self.pairs))

    def test_narratives_not_generated(self):
        for ref in (6, 143, 257, 369, 376, 399):
            self.assertEqual(self.ledger[ref-1]['status'], 'reserved_narrative', ref)
            self.assertFalse(any(p['ref'] == ref for p in self.pairs))
        self.assertTrue(all(p['tier'] == 'tier1' and p['mode'] == 'span' for p in self.pairs))

    def test_award_names_not_fragmented(self):
        values = facts.award_values(*self.f[183])
        self.assertEqual(values, ['Seoul Architecture Book of the Year', "Korean Art Critic's Choice Award"])
        rec = self.annotations['F184']
        self.assertTrue({'award', 'award2'} <= {x.lstrip('+') for x in rec['slots']})
        self.assertFalse(any(k.lstrip('+') in ('city', 'genre') for k in rec['slots']))
        self.assertEqual(facts.award_identity('The Pagan Literature Goldentwig Award'),
                         facts.award_identity('Pagan Literature Goldentwig Award'))
        self.assertEqual(facts.award_values('What awards did A win?', 'Winning the Pen/Faulkner Award increased his fame.'),
                         ['Pen/Faulkner Award'])
        for p in self.profiles.values():
            identities = [facts.award_identity(v['value']) for k, v in p['fields'].items() if k.startswith('award')]
            self.assertEqual(len(identities), len(set(identities)))

    def test_award_primary_target_not_omitted(self):
        rec = self.annotations['F367']
        self.assertIn('award', rec['slots'])
        for p in (x for x in self.pairs if x['ref'] == 367):
            self.assertNotIn('Prix Goncourt', p['counterfactual'])
            self.assertIn('award', [e['slot'] for e in p['edits']])

    def test_award_year_not_omitted(self):
        for ref in (47, 209):
            self.assertEqual(self.ledger[ref-1]['status'], 'invalid_target_unlocated')
            self.assertIn('award_year', self.ledger[ref-1]['reason_detail']['missing_target_types'])

    def test_no_partial_role_substitution(self):
        for p in (x for x in self.pairs if x['ref'] == 272):
            self.assertIn('other_role', [x['slot'] for x in p['edits']])
        for p in (x for x in self.pairs if x['ref'] == 53):
            self.assertEqual(len(p['edits']), 5)

    def test_fixed_question_constraints(self):
        rec = self.annotations['F133']
        self.assertTrue(rec['reason_detail']['constraints'])
        self.assertFalse(any(x['ref'] == 133 for x in self.pairs))
        self.assertTrue(facts.question_constraints(self.f[253][0], self.profiles['FA013']))
        self.assertFalse(any(x['ref'] == 254 for x in self.pairs))

    def test_missing_is_local(self):
        p = deepcopy(self.profiles)
        worlds = self.bindings[18]['worlds']
        del p[worlds[0]]['fields']['book2']
        self.assertTrue(build.eligible(p['FA019'], p[worlds[0]]))
        ledger, pairs = build.construct(self.f, p, self.annotations, self.bindings)
        self.assertEqual(ledger[365]['status'], 'partial')
        self.assertEqual(ledger[365]['worlds'][0]['missing'], ['book2'])
        self.assertEqual([x['donor'] for x in pairs if x['ref'] == 366], worlds[1:])
        self.assertEqual([x['donor'] for x in pairs if x['ref'] == 364], worlds)

    def test_source_mismatch(self):
        p = deepcopy(self.profiles)
        p['RA144']['fields']['father']['value'] = 'invented'
        with self.assertRaises(AssertionError):
            audit.verify_fields(self.f, self.r, p)

    def test_mutations(self):
        audit.validate(self.f, self.r, self.profiles, self.ledger, self.pairs, self.bindings, 3)
        for case in ('missing', 'mixed', 'question', 'extra'):
            with self.subTest(case=case):
                t = deepcopy(self.pairs)
                row = next(x for x in t if x['ref'] == 364)
                if case == 'missing':
                    row['edits'].pop()
                elif case == 'mixed':
                    row['edits'][1]['donor_ref'] = 1
                elif case == 'question':
                    row['question'] += '?'
                else:
                    row['counterfactual'] += '!'
                with self.assertRaises((AssertionError, ValueError)):
                    audit.validate(self.f, self.r, self.profiles, self.ledger, t, self.bindings, 3)

    def test_all_rows_accounted_and_reserved_disjoint(self):
        self.assertEqual(sum(Counter(x['status'] for x in self.ledger).values()), 400)
        reserved = {x['ref'] for x in self.ledger if x['status'].startswith('reserved_')}
        self.assertTrue(reserved.isdisjoint(x['ref'] for x in self.pairs))
        self.assertTrue(all(x['reason_detail'].get('message') for x in self.ledger))

    def test_function_words_not_genres(self):
        values = dict(facts.extra_candidates('What genre is A known for?', 'A is known for the novels.', 'A'))
        self.assertNotIn('genre', values)
        self.assertNotEqual(self.profiles['FA017']['fields']['genre']['value'], 'the')

    def test_rule_authorization_and_secondary_roles(self):
        for pair in (x for x in self.pairs if x['ref'] == 367):
            self.assertEqual(pair['authorization'], 'rule_verified')
            for edit in pair['edits']:
                self.assertEqual(edit['secondary'], edit['slot'] != 'award')


if __name__ == '__main__':
    unittest.main()
