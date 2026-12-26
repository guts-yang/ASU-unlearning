import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from alignment import question_ids
from data import HERE, read_json
from operators import OperatorModel
from runner import ARMS
from stage_a import main
from test_alignment import SmallTokenizer
from test_data import fake_rows, write_json, write_rows
from test_operators import TinyLM


class RunnerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.tok = SmallTokenizer()
        with torch.random.fork_rng():
            torch.manual_seed(19)
            self.engine = OperatorModel(TinyLM())
        self.split = self.path / "split.json"
        self.pairs = self.path / "pairs.jsonl"
        self.limits = self.path / "limits.json"
        self.cal = self.path / "retain_cal.jsonl"
        self.val = self.path / "retain_val.jsonl"
        self.isolation = self.path / "isolation.json"
        self.lock = self.path / "discovery.json"
        self.out = self.path / "confirmation.json"
        self.manifest = {"discover": [{"ref": 1, "fact_groups": ["first"]}],
                         "confirm": [{"ref": 2, "fact_groups": ["second"]}]}
        write_json(self.split, self.manifest)
        write_rows(self.pairs, fake_rows() + fake_rows(2, slot="mother"))
        write_json(self.limits, {"other": 1.0})
        write_json(self.isolation, {"authors": 3, "donor_usage": {f"RA{k:03}": [] for k in (1, 2, 3)}})
        retain = {"author": "RA099", "group": "other", "question": "What is seven minus four?", "answer": " Three."}
        write_rows(self.cal, [dict(retain, id="cal1")])
        write_rows(self.val, [dict(retain, id="val1", question="What is two plus one?")])

    def cli(self, command, retain, out, *extra):
        args = [command, "--split", str(self.split), "--pairs", str(self.pairs), "--out", str(out),
                "--isolation", str(self.isolation), "--retain", str(retain),
                "--model-dir", str(self.path), "--device", "cpu", "--dtype", "float32", *extra]
        with patch("operators.load_checkpoint", return_value=(self.engine, self.tok)) as loader:
            try:
                main(args)
            except SystemExit:
                loader.assert_not_called()
                raise
            loader.assert_called_once()

    def discover(self):
        self.cli("discover", self.cal, self.lock, "--retain-limits", str(self.limits),
                 "--numeric-atol", "1e-5", "--doses", "0.03", "0.1", "--top-k", "2")

    def test_end_to_end_lock_confirm_no_reranking_or_weight_changes(self):
        before = {name: p.detach().clone() for name, p in self.engine.model.named_parameters()}
        self.discover()
        d = read_json(self.lock)
        self.assertEqual(d["status"], "DISCOVERY_LOCKED")
        self.assertTrue(d["calibration"]["passed"])
        self.assertEqual(set(d["selected"]), set(ARMS))
        self.assertEqual([x["ref"] for x in d["exposure"]], [1])
        self.assertTrue(d["trials"]["G"])
        self.assertTrue(any(x["candidate"] is not None for x in d["selected"].values()))
        self.assertTrue(all(len(rows) <= 4 for rows in d["trials"].values()))
        with patch.object(self.engine, "posterior", side_effect=AssertionError("reranked")), \
                patch.object(self.engine, "signed_gradients", side_effect=AssertionError("reranked")):
            self.cli("confirm", self.val, self.out, "--lock", str(self.lock), "--max-new-tokens", "4")
        c = read_json(self.out)
        self.assertEqual(c["status"], "PENDING_SEMANTIC_REVIEW")
        record = c["open_answers"][0]
        self.assertEqual(record["ref"], 2)
        self.assertEqual(record["slot"], "mother")
        self.assertEqual(set(record["answers"]), set(ARMS))
        self.assertTrue(self.engine.model.generation_inputs)
        clean = question_ids(self.tok, record["question"])
        self.assertTrue(all(ids == clean for ids in self.engine.model.generation_inputs))
        for name, p in self.engine.model.named_parameters():
            self.assertTrue(torch.equal(before[name], p))
            self.assertIsNone(p.grad)
        for arm in ARMS:
            self.assertEqual(c["effects"][arm]["candidate"], d["selected"][arm]["candidate"])
            self.assertEqual(c["effects"][arm]["dose"], d["selected"][arm]["dose"])

    def test_confirmation_refuses_retain_reuse_before_loading_model(self):
        self.discover()
        with self.assertRaises(SystemExit) as exc:
            self.cli("confirm", self.cal, self.out, "--lock", str(self.lock))
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.out.exists())

    def test_invalid_lock_cannot_open_model_before_freeze(self):
        write_json(self.lock, {"status": "NUMERIC_SANITY_FAILED"})
        with self.assertRaises(SystemExit):
            self.cli("confirm", self.val, self.out, "--lock", str(self.lock))
        self.assertFalse(self.out.exists())
