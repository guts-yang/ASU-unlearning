import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from data import HERE, load_donor_ids, load_facts, load_retain, load_split, read_json, verify_fact_isolation


def fake_rows(ref=1, slot="father", old="florist", values=("tutor", "research scientist", "painter"),
              old_head="The job is ", new_heads=None, tail=". Her mother worked elsewhere."):
    original = old_head + old + tail
    if new_heads is None:
        new_heads = [old_head] * 3
    result = []
    for k, (head, value) in enumerate(zip(new_heads, values), 1):
        result.append({
            "ref": ref, "author": "FA001", "question": "What was Example's parent doing?",
            "positive": original, "counterfactual": head + value + tail,
            "donor": f"RA{k:03}", "world": k, "tier": "tier1", "mode": "span",
            "edits": [{"slot": slot, "old": old, "old_span": [len(old_head), len(old_head) + len(old)],
                       "new": value, "new_span": [len(head), len(head) + len(value)],
                       "secondary": False, "is_first_divergence": True}],
        })
    return result


def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def write_rows(path, items):
    path.write_text("\n".join(map(json.dumps, items)) + "\n", encoding="utf-8")


class SplitTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.split = self.path / "split.json"
        self.pairs = self.path / "pairs.jsonl"
        self.manifest = {"discover": [{"ref": 1, "fact_groups": ["fact-1"]}],
                         "confirm": [{"ref": 2, "fact_groups": ["fact-2"]}]}
        write_json(self.split, self.manifest)
        write_rows(self.pairs, fake_rows() + fake_rows(2, slot="mother"))

    def test_check_cli_uses_explicit_phase_and_writes_file(self):
        output = self.path / "check.json"
        subprocess.run([sys.executable, "-B", str(HERE / "stage_a.py"), "check",
                        "--split", str(self.split), "--pairs", str(self.pairs), "--out", str(output)],
                       check=True, capture_output=True, text=True)
        report = read_json(output)
        self.assertEqual(report["status"], "INPUTS_ONLY")
        self.assertEqual([x["ref"] for x in report["exposure"]], [1])

    def test_ref_and_fact_group_overlap_fail(self):
        for item in ({"ref": 1, "fact_groups": ["another"]}, {"ref": 2, "fact_groups": ["fact-1"]}):
            write_json(self.split, dict(self.manifest, confirm=[item]))
            with self.assertRaisesRegex(ValueError, "repeated ref|shared across phases"):
                load_split(self.split)

    def test_three_worlds_required(self):
        write_rows(self.pairs, fake_rows()[:2])
        with self.assertRaisesRegex(ValueError, "all three"):
            load_facts(self.pairs, load_split(self.split)["discover"])

    def test_independent_labels_do_not_override_seen_author_slot(self):
        write_rows(self.pairs, fake_rows() + fake_rows(2))
        split = load_split(self.split)
        discovery = load_facts(self.pairs, split["discover"])
        confirmation = load_facts(self.pairs, split["confirm"])
        with self.assertRaisesRegex(ValueError, "overlaps discovery"):
            verify_fact_isolation([item.exposure() for item in discovery], confirmation)

    def test_donor_usage_keys_not_author_count_are_used_for_isolation(self):
        isolation = self.path / "isolation.json"
        write_json(isolation, {"authors": 1, "donor_usage": {"RA001": [[1, 1, "father"]]}})
        donors = load_donor_ids(isolation)
        self.assertEqual(donors, {"RA001"})
        retain = self.path / "retain.jsonl"
        row = {"id": "R1", "author": "RA001", "group": "other", "question": "One plus one?", "answer": "Two."}
        write_rows(retain, [row])
        with self.assertRaisesRegex(ValueError, "nonisolated donor"):
            load_retain(retain, donors)
        write_rows(retain, [dict(row, group="donor")])
        self.assertEqual(load_retain(retain, donors)[0].group, "donor")


if __name__ == "__main__":
    unittest.main()
