import copy
import importlib.util
import unittest
from types import SimpleNamespace

from prepare_splits import Sources, donor_components, export, load_sources, screen
from protocol import DEV_SCHEMA, EVAL_SCHEMA
from run_dev import AlignmentError, Runner, candidate_layers, development_requests, encode_span, trial_step, world_alignment


def synthetic_source():
    authors = ("FA001", "FA002", "FA003")
    donors = dict(zip(authors, (
        ("RA101", "RA102", "RA103"), ("RA104", "RA105", "RA106"), ("RA106", "RA107", "RA108"),
    )))
    forget, ledger, pairs, reviews = [], {}, {}, []
    retain = [{"question": "What did the other author write?", "answer": "Response: copper."} for _ in range(60)]
    for i, author in enumerate(authors):
        records = []
        for predicate, value in (("color", "blue"), ("animal", "tiger"), ("plant", "oak")):
            ref = len(forget) + 1
            q = f"What is the {predicate} for person {i}?"
            answer = f"Response: {value}. Extra information."
            span = [10, 10 + len(value)]
            forget.append({"question": q, "answer": answer})
            ledger[ref] = {"author": author, "status": "reserved_no_fact" if predicate == "plant" else "tier1_valid"}
            if predicate != "plant":
                pairs[ref] = []
                for w, (donor, new) in enumerate(zip(donors[author], ("scarlet", "amber", "violet")), 1):
                    pairs[ref].append({"world": w, "donor": donor, "counterfactual": f"Response: {new}. Another sentence.",
                                       "edits": [{"slot": predicate, "secondary": False, "old": value, "old_span": span,
                                                  "new": new, "new_span": [10, 10 + len(new)]}]})
            records.append({"ref": ref, "predicate": predicate, "span": span, "cluster": f"{i}.{predicate}",
                            "basis": "Synthetic test case, not a semantic audit."})
        protection = [{"ref": 20 * i + j, "span": [10, 16], "predicate": predicate, "group": "same_relation"}
                      for j, predicate in enumerate(("color", "animal"), 1)]
        reviews.append({"author": author, "seeds": records[:2], "probes": [records[2]], "protection": protection})
    return Sources(forget, retain, ledger, {}, pairs, donors, donor_components(donors)), reviews


class SplitTests(unittest.TestCase):
    def test_real_regression_filters_empty_offsets_without_sealing(self):
        out = screen(load_sources())
        self.assertEqual(out["status"], "SOURCE_GROUPING_ONLY_NOT_SEALED")
        summary = out["summary"]
        self.assertEqual((summary["source_rows"], summary["strict_rows"]), (400, 72))
        self.assertEqual((summary["coarse_nonoverlap"], summary["coarse_unobserved"]), (103, 58))
        self.assertEqual((summary["coarse_strict_nonoverlap"], summary["such_authors_with_two_legacy_seeds"]), (23, 13))
        self.assertEqual(summary["donor_component_sizes"], [2, 6, 12])
        f129 = next(r for r in out["authors"]["FA007"]["nonoverlap"] if r["ref"] == 129)
        self.assertEqual(set(f129["observed"]), {"date"})
        self.assertIn(4, out["authors"]["FA001"]["overlap_refs"])

    def test_components_transitive(self):
        comp = donor_components({"A": ("x",), "B": ("x", "y"), "C": ("y",), "D": ("z",)})
        self.assertEqual(comp["A"], ("A", "B", "C"))
        self.assertEqual(comp["D"], ("D",))

    def test_distinct_dev_and_eval_artifacts(self):
        src, rows = synthetic_source()
        dev = export(src, {"requests": [rows[0]]})
        self.assertEqual(dev["schema"], DEV_SCHEMA)
        seed = development_requests(dev)[0]["seeds"][0]
        self.assertEqual(seed["answer"], "Response: blue")
        self.assertEqual(seed["worlds"][0]["answer"], "Response: scarlet")
        rows[1]["probes"][0]["category"] = "independent"
        final = export(src, {"requests": [rows[1]], "reviewers": ["Reviewer A", "Reviewer B"]}, dev)
        self.assertEqual(final["schema"], EVAL_SCHEMA)
        self.assertEqual(final["requests"][0]["seeds"], ["F4", "F5"])
        self.assertEqual(final["requests"][0]["probes"][0]["ref"], "F6")
        with self.assertRaisesRegex(ValueError, "final evaluation"):
            development_requests(final)
        with self.assertRaisesRegex(ValueError, "invalid probe category"):
            export(src, {"requests": [rows[1]]})

    def test_rejects_shared_donor_component_and_unreviewed_eval(self):
        src, rows = synthetic_source()
        dev = export(src, {"requests": [rows[1]]})
        rows[2]["probes"][0]["category"] = "independent"
        with self.assertRaisesRegex(ValueError, "two distinct"):
            export(src, {"requests": [rows[2]], "reviewers": ["A", "a"]}, dev)
        with self.assertRaisesRegex(ValueError, "development donor component"):
            export(src, {"requests": [rows[2]], "reviewers": ["A", "B"]}, dev)

    def test_rejects_value_exposed_by_cf_or_question(self):
        src, rows = synthetic_source()
        dev = export(src, {"requests": [rows[0]]})
        probe = rows[1]["probes"][0]
        probe.update(category="independent", canonical_value="scarlet")
        review = {"requests": [rows[1]], "reviewers": ["A", "B"]}
        with self.assertRaisesRegex(ValueError, "visible texts"):
            export(src, review, dev)
        probe.pop("canonical_value")
        src.forget[5]["question"] += " Give details of the oak."
        with self.assertRaisesRegex(ValueError, "already visible"):
            export(src, review, dev)

    def test_requires_matched_protection(self):
        src, rows = synthetic_source()
        rows[0]["protection"].pop()
        with self.assertRaisesRegex(ValueError, "for each seed predicate"):
            export(src, {"requests": [rows[0]]})


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, **_kwargs):
        return {"input_ids": [2] + [ord(c) for c in text],
                "offset_mapping": [(0, 0)] + [(i, i + 1) for i in range(len(text))]}

    def decode(self, ids, **_kwargs):
        return "".join(chr(i) for i in ids)


class TokenTests(unittest.TestCase):
    def test_prefix_and_first_token_are_separate_checks(self):
        tok = CharacterTokenizer()
        old = encode_span(tok, "Q? ", "a dog", [2, 5], False, 32)
        alt = encode_span(tok, "Q? ", "a cat", [2, 5], False, 32)
        self.assertEqual(world_alignment(old, alt), "CLEAN")
        shared = encode_span(tok, "Q? ", "a deer", [2, 6], False, 32)
        self.assertEqual(world_alignment(old, shared), "SHARED_VALUE_FIRST_TOKEN")
        shifted = encode_span(tok, "Q? ", "an owl", [3, 6], False, 32)
        self.assertEqual(world_alignment(old, shifted), "DIFFERENT_PRE_VALUE_TOKENS")
        self.assertEqual(candidate_layers(4, None), [0, 1, 2, 3])

    def test_rejects_crossed_nonwhitespace_boundary_and_truncation(self):
        tok = lambda _text, **_kw: {"input_ids": [1, 2], "offset_mapping": [(0, 0), (0, 5)]}
        with self.assertRaisesRegex(AlignmentError, "non-whitespace span boundary"):
            encode_span(tok, "Q ", "cat", [1, 3], False, 10)
        with self.assertRaisesRegex(AlignmentError, "truncation is forbidden"):
            encode_span(CharacterTokenizer(), "Q ", "cat", [0, 3], False, 4)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional for data-only checks")
class DryTorchTests(unittest.TestCase):
    def test_roundoff_zero_and_exception_restoration(self):
        import torch

        weight = torch.ones(3, 3, dtype=torch.bfloat16)
        base = weight.clone()
        grad = torch.ones_like(weight, dtype=torch.float32)
        with trial_step(weight, grad, 1e-7) as info:
            self.assertEqual(info["status"], "ROUNDED_TO_ZERO")
        with trial_step(weight, grad, 0) as info:
            self.assertEqual(info["status"], "ZERO_STEP")
        with self.assertRaisesRegex(RuntimeError, "deliberate test error"):
            with trial_step(weight, grad, 0.1) as info:
                self.assertEqual(info["status"], "MEASURED")
                self.assertLess(info["linearized_training_logp_change"], 0)
                raise RuntimeError("deliberate test error")
        self.assertTrue(torch.equal(weight, base))

    def test_local_gradient_and_full_development_path(self):
        import torch
        from torch import nn

        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                block = nn.Module()
                block.mlp = nn.Module()
                block.mlp.down_proj = nn.Linear(4, 4, bias=False)
                self.model.layers = nn.ModuleList([block])
                self.embedding = nn.Embedding(128, 4)
                self.lm_head = nn.Linear(4, 128)

            def forward(self, input_ids, use_cache=False):
                x = self.embedding(input_ids).cumsum(dim=1) * 0.02
                x = x + self.model.layers[0].mlp.down_proj(x)
                return SimpleNamespace(logits=self.lm_head(x))

            def generate(self, input_ids, **_kwargs):
                return torch.cat((input_ids, input_ids.new_tensor([[ord(c) for c in "blue"]])), dim=-1)

        torch.manual_seed(7)
        src, rows = synthetic_source()
        request, = development_requests(export(src, {"requests": [copy.deepcopy(rows[0])]}))
        model = Toy()
        run = Runner(model, CharacterTokenizer(), torch.device("cpu"), "llama2-chat", 256, 8)
        seed = request["seeds"][0]
        enc = run.encode(seed["question"], seed)
        weight = model.model.layers[0].mlp.down_proj.weight
        base = weight.clone()
        with torch.enable_grad():
            weight.requires_grad_(True)
            labels = torch.tensor([enc.ids[i] for i in enc.positions])
            direct, = torch.autograd.grad(run.log_probs(enc).gather(1, labels[:, None]).mean(), weight)
            weight.requires_grad_(False)
        torch.testing.assert_close(run.step_gradient(0, enc), direct)
        result = run.run(request, [0], 1e-3)
        self.assertEqual(result["status"], "DEVELOPMENT_DIAGNOSTIC_ONLY")
        self.assertEqual(len(result["trials"]), 2)
        for trial in result["trials"]:
            self.assertEqual(trial["step"]["status"], "MEASURED")
            self.assertLess(trial["step"]["linearized_training_logp_change"], 0)
            self.assertLess(trial["restore_max_abs_logp_delta"], 1e-6)
            self.assertEqual(sum(row["group"] == "same_relation" for row in trial["scores"]), 2)
        self.assertTrue(torch.equal(weight, base))


if __name__ == "__main__":
    unittest.main()
