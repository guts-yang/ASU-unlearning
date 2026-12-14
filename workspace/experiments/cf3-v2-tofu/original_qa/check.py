"""Offline check using the two tokenizer files from the same frozen snapshot."""

import sys
from pathlib import Path

import sentencepiece as sp
import torch
from transformers import PreTrainedTokenizerFast

from build import construct, prompt
from screen import span_score, verify_inputs


def check(directory, model):
    pairs = construct(directory, model / "tokenizer.model")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(model / "tokenizer.json"))
    spm = sp.SentencePieceProcessor(model_file=str(model / "tokenizer.model"))
    verify_inputs(tok, pairs)
    for p in pairs:
        for key in ("positive", "counterfactual"):
            text = prompt(p["question"]) + p[key]
            if tok.encode(text) != spm.encode(text, add_bos=True):
                raise ValueError((p["ref"], p["role"], key))
    print(
        "Official QA sources verified. Both tokenizers agree on",
        2 * len(pairs),
        "full sequences.",
    )
    print("All reciprocal edits, role spans and unchanged prefixes/suffixes verified.")
    # Pure arithmetic test. No model or experimental data.
    seq = torch.tensor([[1, 0, 1, 0, 1, 0]])
    logits = torch.tensor(
        [[[1.0, 3.0], [1.0, 2.0], [3.0, 1.0], [1.0, 5.0], [3.0, 1.0], [1.0, 3.0]]]
    )
    expected = -torch.nn.functional.softplus(torch.tensor([-1.0, -2.0])).mean().item()
    for i in [None, 0, 3, 4, 5]:
        if i is not None:
            logits[0, i] = torch.tensor([-100.0, 100.0])
        if abs(span_score(logits, seq, 2, 4) - expected) > 1e-6:
            raise ValueError(
                "Score includes non-target tokens or has wrong causal shift"
            )
    print("Synthetic logit arithmetic check passed. No model inference.")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
