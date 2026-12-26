import re
import tempfile
import unittest
from pathlib import Path

from alignment import NotAligned, align_fact, align_retain, question_ids, shared_markers, encode
from data import HERE, Retain, Selection, load_facts
from test_data import fake_rows, write_rows


class SmallTokenizer:
    """Deterministic offsets for US-ASCII examples, not a proxy for Llama tokenization."""
    eos_token_id = 2

    def __init__(self, aliases=None):
        self.ids = {}
        self.aliases = aliases or {}

    def __call__(self, source, *, add_special_tokens, return_offsets_mapping, truncation):
        words = re.finditer(r"\w+|[^\w\s]", source)
        indexed = [(self.ids.setdefault(self.aliases.get(m[0], m[0]), 3 + len(self.ids)), m.span())
                   for m in words]
        return {"input_ids": [1] + [i for i, _ in indexed],
                "offset_mapping": [(0, 0)] + [s for _, s in indexed]}

    def decode(self, ids, skip_special_tokens=True):
        vocab = {i: token for token, i in self.ids.items()}
        return " ".join(vocab.get(i, str(i)) for i in ids if i > 2)


def get_fake_fact(*args, **kwargs):
    fixtures = fake_rows(*args, **kwargs)
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        source = Path(d) / "rows.jsonl"
        write_rows(source, fixtures)
        return load_facts(source, [Selection(fixtures[0]["ref"], ("synthetic",))])[0]


class AlignmentTests(unittest.TestCase):
    def test_variable_length_has_different_index_but_same_suffix_token(self):
        tok = SmallTokenizer()
        fact = get_fake_fact()
        item = align_fact(tok, fact)
        self.assertEqual([m.ids[m.position] for m in item.factual], [tok.ids["."]] * 4)
        self.assertGreater(item.factual[2].position, item.factual[0].position)
        self.assertEqual(item.value_ids, tuple(tok.ids[x] for x in ("florist", "tutor", "research", "painter")))
        self.assertTrue(all(m.ids[:len(item.prefix)] == item.prefix for m in item.factual))
        self.assertEqual(item.prefix[:len(question_ids(tok, fact.question))], question_ids(tok, fact.question))

    def test_no_marker_can_be_copied_from_after_next_slot(self):
        tok = SmallTokenizer()
        sources = ("goldb", "foila")
        encodings = tuple(encode(tok, s) for s in sources)
        with self.assertRaisesRegex(NotAligned, "no_shared_marker"):
            shared_markers(encodings, sources, ((0, 4), (0, 4)), (4, 4))

    def test_article_divergence_before_slot_is_excluded(self):
        tok = SmallTokenizer()
        fact = get_fake_fact(values=("engraver", "research scientist", "painter"),
                             old_head="She was a ", new_heads=("She was an ", "She was a ", "She was a "))
        with self.assertRaisesRegex(NotAligned, "prefix_mismatch"):
            align_fact(tok, fact)

    def test_shared_first_value_token_is_excluded(self):
        tok = SmallTokenizer({"florist": "occupation", "tutor": "occupation"})
        with self.assertRaisesRegex(NotAligned, "shared_first_value_token"):
            align_fact(tok, get_fake_fact())

    def test_retain_uses_logits_that_predict_answer_only(self):
        tok = SmallTokenizer()
        row = Retain("ret-1", "RA005", "other", "What is one plus one?", " Two.")
        result = align_retain(tok, row)
        qlen = len(question_ids(tok, row.question))
        self.assertEqual(result.positions, (qlen - 1, qlen))
        self.assertEqual(result.ids[result.positions[0] + 1], tok.ids["Two"])
