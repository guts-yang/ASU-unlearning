"""Offline plumbing test. Random weights + byte tokenizer, never research evidence."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import analyze
import collect


class ByteTokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [3 + b for b in text.encode()]

    def decode(self, tokens, skip_special_tokens=True):
        return bytes(t - 3 for t in tokens if t >= 3).decode(errors="replace")


def test_pipeline():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    config = LlamaConfig(
        vocab_size=259,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation="eager",
    )
    model = LlamaForCausalLM(config).eval()
    model.requires_grad_(False)
    tok = ByteTokenizer()
    prompt = "Occupation?"
    p, items = collect.encode(tok, prompt, ["lawyer", "research scientist"])
    h = collect.capture(model, items, 0)
    assert h.shape == (2, 3, 2, 32) and np.allclose(h[0, 0], h[1, 0], atol=1e-5)
    assert not np.allclose(h[0, 1], h[1, 1])
    for item in items:
        ids = torch.tensor([item["ids"]])
        # Fully independent unpadded, per-token causal scoring.
        a = len(p)
        b = a + len(item["span_ids"])
        lp = model(ids[:, :b]).logits[0].log_softmax(-1)
        actual = [lp[j - 1, ids[0, j]].item() for j in range(a, b)]
        np.testing.assert_allclose(actual, item["token_logp"], atol=2e-5)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        smoke = path / "smoke"
        collect.run(
            model, tok, smoke, {"model": "OFFLINE_TEST_RANDOM"}, smoke=True, max_new=2
        )
        analyze.analyze(smoke)
        assert len(list(smoke.glob("*.npz"))) == 4
        assert not (smoke / "components.npy").exists()
        args = (model, tok, path, {"model": "OFFLINE_TEST_RANDOM"})
        collect.run(*args, max_new=2)
        # A second collection must reuse the existing shards.
        marker = path / "neutral.npz"
        timestamp = marker.stat().st_mtime_ns
        collect.run(*args, max_new=2)
        assert marker.stat().st_mtime_ns == timestamp
        analyze.analyze(path)
        assert not any(
            p.requires_grad or p.grad is not None for p in model.parameters()
        )

        def table(name):
            return list(
                csv.DictReader((path / (name + ".csv")).read_text().splitlines())
            )

        assert len(table("mastery")) == 72
        assert len(table("heldout")) == 9 * 3 * 2
        assert "T0 → T2" in (path / "SUMMARY.md").read_text()
        assert len(table("controls")) == 27 * 5 * 3 * 2
        assert len(table("effects")) == 27 * 3 * 2
        assert len(table("stability")) == 108 * 3 * 2
        assert len(table("permutations")) == 18 * 3 * 2
        assert len(table("layer_summary")) == 6
        assert np.load(path / "components.npy").shape == (27, 4, 3, 2, 32)
        assert all(float(r["reconstruction_error"]) < 1e-4 for r in table("effects"))
        assert len([r for r in table("mastery") if r["group"] == "relative"]) == 18
        # Fail closed on mixed run configuration or changed activation bytes.
        try:
            collect.run(*args, max_new=3)
        except ValueError as e:
            assert "config" in str(e)
        else:
            raise AssertionError("resume ignored changed settings")
        qid = json.loads((path / "config.json").read_text())["qids"][0]
        (path / (qid + ".npz")).write_bytes(b"broken")
        try:
            analyze.load(path)
        except ValueError as e:
            assert "corrupt" in str(e)
        else:
            raise AssertionError("modified shard accepted")
    print("Offline synthetic pipeline checks passed. No TOFU model evaluated.")


if __name__ == "__main__":
    test_pipeline()
