import unittest
from types import SimpleNamespace

import torch
from torch import nn

from alignment import align_fact, align_retain
from data import Retain
from operators import OperatorModel, forward_kl, mean_cross
from test_alignment import SmallTokenizer, get_fake_fact


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(8, 12, bias=False)
        self.mlp.down_proj = nn.Linear(12, 8, bias=False)

    def forward(self, x):
        n = torch.arange(1, x.size(1) + 1, dtype=x.dtype).view(1, -1, 1)
        h = x + self.self_attn.o_proj(x.cumsum(1) / n)
        return h + self.mlp.down_proj(self.mlp.up_proj(h).silu() if hasattr(torch.Tensor, "silu")
                                      else torch.nn.functional.silu(self.mlp.up_proj(h)))


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(128, 8)
        self.layers = nn.ModuleList([TinyBlock(), TinyBlock()])

    def forward(self, input_ids, use_cache=False):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return x


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=2)
        self.model = TinyBackbone()
        self.lm_head = nn.Linear(8, 128, bias=False)
        self.generation_inputs = []

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids)))

    def generate(self, *, input_ids, attention_mask, max_new_tokens, num_beams, do_sample, pad_token_id):
        self.generation_inputs.append(tuple(input_ids[0].tolist()))
        for _ in range(max_new_tokens):
            next_id = self(input_ids).logits[:, -1].argmax(-1, keepdim=True)
            input_ids = torch.cat((input_ids, next_id), dim=1)
            if int(next_id) == pad_token_id:
                break
        return input_ids


class OperatorTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng():
            torch.manual_seed(19)
            self.engine = OperatorModel(TinyLM())
        self.tok = SmallTokenizer()
        self.fact = get_fake_fact()
        self.item = align_fact(self.tok, self.fact)

    def test_posterior_scores_match_explicit_projected_vectors(self):
        normalizers = {b.name: torch.ones(b.groups) for b in self.engine.branches}
        means, crosses = self.engine.posterior(self.item, normalizers)
        for name in ("0:attn:0", "0:mlp:0"):
            branch, columns = self.engine.locate(name)
            all_features = []
            for markers in (self.item.factual, self.item.neutral):
                out = [self.engine.capture(m.ids, m.position)[branch.name][columns] for m in markers]
                all_features.append(torch.stack(out))
            a, b = all_features
            d = ((a[0] - a[1:]) - (b[0] - b[1:])) @ branch.linear.weight[:, columns].T
            expected_mean = d.mean(0).square().sum()
            expected_cross = ((d[0] @ d[1] + d[0] @ d[2] + d[1] @ d[2]) / 3).clamp_min(0)
            k = next(i for i in range(self.engine.size) if self.engine.candidate(i) == name)
            torch.testing.assert_close(means[k], expected_mean)
            torch.testing.assert_close(crosses[k], expected_cross)

    def test_signed_gradient_matches_prefix_intervention(self):
        g = self.engine.signed_gradients(self.item)
        k = int(g.abs().argmax())
        arm = self.engine.candidate(k)
        baseline = self.engine.prefix_scores(self.item)["m"]
        with self.engine.attenuate(arm, 1e-3):
            change = self.engine.prefix_scores(self.item)["m"]
        self.assertGreater(float(g[k].abs()), 0)
        self.assertAlmostEqual((baseline - change) / 1e-3, float(g[k]), places=3)
        self.assertEqual(self.engine.prefix_scores(self.item)["m"], baseline)
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in self.engine.model.parameters()))

    def test_merge_is_nonzero_equivalent_and_reversible(self):
        candidate = "0:attn:1"
        branch, _ = self.engine.locate(candidate)
        old = branch.linear.weight.detach().clone()
        result = self.engine.calibration(self.item, candidate, 0.2)
        self.assertEqual(result["zero_max_abs_error"], 0)
        self.assertLess(result["prefix_max_abs_error"], 1e-6)
        self.assertLess(result["hook_merge_max_abs_error"], 1e-6)
        self.assertTrue(result["changed_weight"])
        self.assertGreater(result["nonzero_logit_max_abs_change"], 0)
        self.assertTrue(torch.equal(old, branch.linear.weight))
        with self.assertRaisesRegex(RuntimeError, "test cleanup"):
            with self.engine.temporary_merge(candidate, 0.2):
                raise RuntimeError("test cleanup")
        self.assertTrue(torch.equal(old, branch.linear.weight))

    def test_scalar_world_example_and_signed_cross(self):
        d = torch.tensor([[2.], [1.], [1.]])
        mean, cross = mean_cross(d, torch.tensor([4.]), 1, torch.ones(1))
        self.assertAlmostEqual(float(mean), 64 / 9, places=5)
        self.assertAlmostEqual(float(cross), 20 / 3, places=5)
        _, inconsistent = mean_cross(torch.tensor([[1.], [1.], [-2.]]), torch.ones(1), 1, torch.ones(1))
        self.assertEqual(float(inconsistent), 0.0)

    def test_retain_kl_uses_full_vocab_distribution(self):
        one = Retain("R1", "RA080", "group", "What is one plus one?", " Two.")
        retain = align_retain(self.tok, one)
        before = self.engine.retain_logp(retain)
        self.assertEqual(forward_kl(before, before), 0)
        with self.engine.attenuate("0:attn:0", 0.2):
            changed = self.engine.retain_logp(retain)
        self.assertGreater(forward_kl(before, changed), 0)
        self.assertTrue(all(torch.all(x > 0) for x in self.engine.normalizers([retain]).values()))
