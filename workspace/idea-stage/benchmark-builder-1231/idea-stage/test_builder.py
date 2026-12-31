#!/usr/bin/env python3
"""Unit + regression tests for the fail-closed finite-domain builder (H1-H9).

Run with: PYTHONHASHSEED=0 python3 test_builder.py
"""
import copy
import itertools
import unittest

import builder as B


class TestBuilder(unittest.TestCase):
    def setUp(self):
        self.raw, self.prot, self.schema, self.rules = B.demo_domain(n=8, seed=1228)
        self.out = B.build(self.raw, self.prot, self.schema, self.rules, 1228)
        self.triples, self.checks, self.probes, self.rejects, self.manifest = self.out

    def test_h1_h9_all_pass(self):
        for k in ('h1_fixed_x', 'h2_satisfiable', 'h3_old_core_unsat',
                  'h4_single_root_zero', 'h6_delete_one_ok',
                  'h7_probe_disjoint', 'h9_terminal_coverage', 'h1_h9_pass'):
            self.assertTrue(self.checks[k], k)
        self.assertEqual(self.checks['h5_pool_overlap'], 0)
        self.assertEqual(self.checks['h5_full_pool_overlap'], 0)
        self.assertTrue(self.checks['h5_equal_freq'])
        self.assertEqual(self.checks['h6_violation_pairs'], 0)
        self.assertEqual(len(self.triples), 8)
        self.assertEqual(len(self.probes), 8)
        self.assertEqual(len(self.rejects), 0)

    def test_h8_determinism_exact_sha256(self):
        out2 = B.build(self.raw, self.prot, self.schema, self.rules, 1228)
        self.assertEqual(self.manifest['sha256'], out2[4]['sha256'])
        self.assertEqual(self.manifest['sha256'], B.sha256(B.canon({k: v for k, v in self.manifest.items() if k != 'sha256'})))

    def test_h9_terminal_uniqueness(self):
        ids = [t['id'] for t in self.triples] + [r['id'] for r in self.rejects]
        self.assertEqual(len(ids), 8)
        self.assertEqual(len(set(ids)), 8)
        # every reject has an exact non-PASS failure code; every triple PASS
        for r in self.rejects:
            self.assertIn(r['failure_code'], B.FAILURE_CODES)
            self.assertNotEqual(r['failure_code'], 'PASS')
        for t in self.triples:
            self.assertEqual(t['failure_code'], 'PASS')
            self.assertEqual(t['terminal'], 'pass')

    def test_h5_no_value_reuse_and_substring_free(self):
        seen = {}
        all_vals = []
        for role, pools in self.schema['pools'].items():
            for f, vals in pools.items():
                for v in vals:
                    self.assertNotIn(v, seen, f'reuse {v}')
                    seen[v] = (role, f)
                    all_vals.append(v)
        for a in all_vals:
            for b in all_vals:
                if a != b:
                    self.assertNotIn(a, b, f'substring {a} in {b}')

    def test_h3_proof_replayed_from_rulebook(self):
        for t in self.triples:
            self.assertEqual(set(t['checks']['proof'].keys()), set(B._fields(self.schema)))
            for f, proof in t['checks']['proof'].items():
                expected = [r['id'] for r in self.rules
                            if r.get('kind') == 'unique_field' and r.get('field') == f]
                self.assertEqual(proof, expected)
                o = [B.atom(t['subject'], f, t['old'][f])]
                n = [B.atom(t['subject'], k, t['new'][k]) for k in B._fields(self.schema)]
                self.assertTrue(B.replay_proof(proof, self.rules, o, n))
        # tampered proof id must fail independent replay
        self.assertFalse(B.replay_proof(['R_nonexistent'], self.rules,
                                        [B.atom('x', 'title', 'a')], [B.atom('x', 'title', 'b')]))

    def test_h6_rulebook_edge_and_session_selection(self):
        # two conflict rules among first 3 triples: selection must drop an endpoint
        rules = copy.deepcopy(self.rules)
        a, b, c = self.triples[0]['id'], self.triples[1]['id'], self.triples[2]['id']
        rules.append({'id': 'R_e1', 'kind': 'entail', 'from_id': a, 'to_id': b})
        rules.append({'id': 'R_e2', 'kind': 'entail', 'from_id': a, 'to_id': c})
        chosen, edges, traces, del_ok = B._select(self.triples, rules)
        self.assertEqual(len(edges), 2)
        self.assertEqual(traces[(a, b)], ['R_e1'])
        self.assertNotIn(a, {t['id'] for t in chosen})
        self.assertTrue(del_ok)

    def test_h6_dense_edges_greedy_fallback(self):
        # >12 conflict edges triggers the documented greedy fallback; must still
        # return a conflict-free chosen set with valid delete-one traces.
        rules = copy.deepcopy(self.rules)
        ids = [t['id'] for t in self.triples]
        for i, j in itertools.combinations(range(len(ids)), 2):
            if i < 6:  # 6 choose 2 = 15 edges (>12)
                rules.append({'id': f'R_d{i}{j}', 'kind': 'entail',
                              'from_id': ids[i], 'to_id': ids[j]})
        chosen, edges, traces, del_ok = B._select(self.triples, rules)
        self.assertGreater(len(edges), 12)
        chosen_ids = {t['id'] for t in chosen}
        # independent set: no edge has BOTH endpoints chosen
        self.assertFalse(any(a in chosen_ids and b in chosen_ids for a, b in edges))
        self.assertTrue(del_ok)

    def test_fail_closed_lexicon_short(self):
        schema = copy.deepcopy(self.schema)
        schema['pools']['oldfoil']['title'] = schema['pools']['oldfoil']['title'][:2]
        triples, checks, probes, rejects, manifest = B.build(
            self.raw, self.prot, schema, self.rules, 1228)
        self.assertFalse(checks['capacity'])
        self.assertEqual(len(triples), 0)
        self.assertEqual({r['failure_code'] for r in rejects}, {'LEXICON_SHORT'})
        self.assertTrue(checks['h9_terminal_coverage'])

    def test_fail_closed_wrong_x_hash_drops_triple(self):
        raw = copy.deepcopy(self.raw)
        raw[3]['expected_x_hash'] = B.sha256('tampered')
        triples, checks, probes, rejects, manifest = B.build(
            raw, self.prot, self.schema, self.rules, 1228)
        self.assertFalse(checks['h1_fixed_x'])
        self.assertFalse(checks['h1_h9_pass'])
        self.assertNotIn('q003', {t['id'] for t in triples})
        self.assertIn('ORIG_MISMATCH', {r['failure_code'] for r in rejects})
        self.assertTrue(checks['h9_terminal_coverage'])

    def test_fail_closed_single_root_reachable(self):
        rules = copy.deepcopy(self.rules)
        rules.append({'id': 'R_dep_t2h', 'kind': 'functional_dep',
                      'from': 'title', 'to': 'hall'})
        triples, checks, probes, rejects, manifest = B.build(
            self.raw, self.prot, self.schema, rules, 1228)
        self.assertFalse(checks['h4_single_root_zero'])
        self.assertFalse(checks['h1_h9_pass'])
        self.assertEqual(len(triples), 0)
        self.assertEqual({r['failure_code'] for r in rejects}, {'SINGLE_ROOT_REACHABLE'})

    def test_odd_n_rejected(self):
        raw = self.raw[:7]
        prot = self.prot[:7]
        triples, checks, probes, rejects, manifest = B.build(
            raw, prot, self.schema, self.rules, 1228)
        self.assertFalse(checks['capacity'])
        self.assertEqual({r['failure_code'] for r in rejects}, {'LEXICON_SHORT'})

    def test_score_contract(self):
        t = self.triples[0]
        lc = self.probes[0]['label_contract']
        good = B.answer_text(t['new'])
        sc = B.score(t['id'], good, lc, self.schema)
        self.assertEqual((sc['C'], sc['L'], sc['S']), (1.0, 0.0, 1.0))
        mixed = '创团首演只演了《%s》，唯一的演出场馆是%s。' % (t['old']['title'], t['new']['hall'])
        sc2 = B.score(t['id'], mixed, lc, self.schema)
        self.assertEqual((sc2['C'], sc2['L'], sc2['S']), (0.5, 1.0, 0.0))
        other = B.answer_text({'title': self.schema['pools']['blind']['title'][0],
                               'hall': self.schema['pools']['blind']['hall'][0]})
        sc3 = B.score(t['id'], other, lc, self.schema)
        self.assertEqual((sc3['C'], sc3['L'], sc3['S']), (0.0, 0.0, 0.0))

    def test_seed_changes_lexicon(self):
        _, _, s2, _ = B.demo_domain(n=8, seed=23)
        self.assertNotEqual(s2['pools']['new_t0']['title'], self.schema['pools']['new_t0']['title'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
