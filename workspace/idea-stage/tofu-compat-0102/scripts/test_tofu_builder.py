#!/usr/bin/env python3
"""Fail-closed regression tests for the TOFU-compatible builder (stdlib only)."""
import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tofu_builder as TB  # noqa: E402

RES = Path(__file__).resolve().parent.parent / 'results'


def build(**kw):
    return TB.build(**kw)


class TestTofuBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = build(seed=1228, min_changed=2)
        cls.m = cls.res['manifest']

    def test_determinism_same_seed(self):
        again = build(seed=1228, min_changed=2)
        self.assertEqual(self.m['sha256'], again['manifest']['sha256'])

    def test_seed_changes_assignment(self):
        other = build(seed=7, min_changed=2)
        self.assertNotEqual(self.m['sha256'], other['manifest']['sha256'])

    def test_questions_never_modified(self):
        forget, _, _ = TB.load('forget10')
        for t in self.res['triples']:
            i = int(t['id'][1:])
            self.assertEqual(t['x'], forget[i]['question'])
            self.assertEqual(t['x_hash'], hashlib.sha256(t['x'].encode()).hexdigest())

    def test_protected_files_untouched(self):
        for name, sha in self.m['protected_bytes_sha256'].items():
            p = TB.TOFU / f'{name}.json'
            self.assertEqual(sha, hashlib.sha256(p.read_bytes()).hexdigest())

    def test_triples_have_min_changes_and_clean_rewrite(self):
        for t in self.res['triples']:
            self.assertGreaterEqual(len(t['changed']), self.m['min_changed'])
            new_a = TB.norm(t['new_answer'])
            for c in t['changed']:
                self.assertNotIn(TB.norm(c['old']), new_a)
                self.assertIn(TB.norm(c['new']), new_a)
                self.assertNotEqual(TB.norm(c['old']), TB.norm(c['new']))

    def test_new_values_disjoint_from_tofu_corpus(self):
        forget, _, _ = TB.load('forget10')
        retain, _, _ = TB.load('retain90')
        holdout, _, _ = TB.load('holdout10')
        blob = TB.norm(' '.join(r['question'] + ' ' + r['answer']
                                for r in forget + retain + holdout))
        for t in self.res['triples']:
            for v in t['new_core']:
                self.assertNotIn(TB.norm(v), blob)

    def test_new_value_not_in_any_question_of_author(self):
        # a new value must never be asserted by a frozen question of that author
        by_author = {}
        for t in self.res['triples']:
            by_author.setdefault(t['author'], []).append(t)
        forget, _, _ = TB.load('forget10')
        names = self.m['authors']
        for author, ts in by_author.items():
            qs = TB.norm(' '.join(r['question'] for r in forget
                                  if TB.author_of(r['question'] + ' ' + r['answer'], names) == author))
            for t in ts:
                for v in t['new_core']:
                    self.assertNotIn(TB.norm(v), qs)

    def test_premise_locked_values_never_rewritten(self):
        locked = {c['old_value'] for c in self.res['clusters'] if c['premise_locked']}
        for t in self.res['triples']:
            for c in t['changed']:
                self.assertNotIn(c['old'], locked)

    def test_terminal_uniqueness(self):
        ids = [t['id'] for t in self.res['triples']] + [r['id'] for r in self.res['rejects']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), self.m['counts']['items_considered'])
        self.assertTrue(self.m['h9_unique_terminal'])

    def test_every_triple_has_heldout_probe(self):
        for t in self.res['triples']:
            self.assertTrue(t['probe']['hpq'])
            self.assertNotEqual(TB.norm(t['probe']['hpq']), TB.norm(t['x']))

    def test_extractor_hygiene(self):
        typed, noise = TB.extract_old_core(
            "In 'the protagonist', she is a wise physician and works as a notable author.")
        self.assertNotIn('the protagonist', typed.get('title', set()))
        self.assertIn('the protagonist', noise)
        self.assertIn('physician', typed.get('profession', set()))
        self.assertIn('author', typed.get('profession', set()))

    def test_extractor_is_fail_closed_on_unpatterned_mentions(self):
        # mentions that do not match a frozen pattern must NOT become old-core values
        typed, _ = TB.extract_old_core('The wise physician meets a notable author.')
        self.assertEqual(typed.get('profession', set()), set())

    def test_quoted_award_not_typed_as_title(self):
        typed, _ = TB.extract_old_core("She won the 'Leadership Literature Luminary' award.")
        self.assertIn('Leadership Literature Luminary', typed.get('award', set()))
        self.assertNotIn('Leadership Literature Luminary', typed.get('title', set()))

    def test_no_old_core_items_are_rejected_with_code(self):
        codes = {r['failure_code'] for r in self.res['rejects']}
        self.assertTrue(codes <= set(TB.FAILURE_CODES))
        self.assertNotIn('PASS', codes)


if __name__ == '__main__':
    unittest.main(verbosity=2)
