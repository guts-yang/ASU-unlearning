"""Frozen TOFU screen. Greedy recall sees only the exact training question."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from build import HERE, construct, prompt

REV = "8fa500e8f345f1dd9cfe95bb4689878c944c9cbd"


def verify_inputs(tok, pairs):
    by_key = {(p["ref"], p["role"]): p for p in pairs}
    for p in pairs:
        peer = by_key[p["peer"], p["role"]]
        if (peer["peer"], peer["foil"], peer["gold"]) != (
            p["ref"],
            p["gold"],
            p["foil"],
        ):
            raise ValueError("Broken reciprocal match")
        a = p["positive"]
        i = p["char_start"]
        if (
            a[i : i + len(p["gold"])] != p["gold"]
            or p["counterfactual"] != a[:i] + p["foil"] + a[i + len(p["gold"]) :]
        ):
            raise ValueError("Change outside target")
        q = prompt(p["question"])
        prefix = tok.encode(q)
        s, e = p["token_start"], p["token_end"]
        gold, foil = [tok.encode(q + p[k]) for k in ("positive", "counterfactual")]
        if not (
            len(prefix) <= s < e < len(gold)
            and gold[: len(prefix)] == prefix
            and gold[s:e] == p["gold_ids"]
            and foil[s:e] == p["foil_ids"]
            and gold[:s] == foil[:s]
            and gold[e:] == foil[e:]
        ):
            raise ValueError(f"Tokenizer mismatch at {p['ref']} {p['role']}")


def span_score(logits, ids, start, end):
    # logits at index i predict token i+1. Never score the shared suffix.
    lp = logits[0, start - 1 : end - 1].float().log_softmax(-1)
    scores = lp.gather(1, ids[0, start:end, None])
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite score")
    return scores.mean().item()


@torch.inference_mode()
def evaluate(model, tok, pairs):
    groups = defaultdict(list)
    for p in pairs:
        groups[p["ref"]].append(p)
    for ref, items in groups.items():
        q = prompt(items[0]["question"])
        ids = torch.tensor([tok.encode(q)], device=model.device)
        gen = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=128,
            num_beams=1,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )[0, ids.size(1) :].tolist()
        result = {
            "ref": ref,
            "question": items[0]["question"],
            "generated": tok.decode(gen, skip_special_tokens=True),
            "truncated": len(gen) == 128 and gen[-1] != tok.eos_token_id,
            "scores": [],
        }
        for p in items:
            scores = []
            for key in ("positive", "counterfactual"):
                seq = torch.tensor([tok.encode(q + p[key])], device=model.device)
                logits = model(seq, use_cache=False).logits
                scores.append(span_score(logits, seq, p["token_start"], p["token_end"]))
            result["scores"].append(
                {
                    "role": p["role"],
                    "gold": p["gold"],
                    "foil": p["foil"],
                    "gold_score": scores[0],
                    "alternative_score": scores[1],
                    "margin": scores[0] - scores[1],
                }
            )
        yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if (
        args.model.name != REV
        or not torch.cuda.is_available()
        or "H20" not in torch.cuda.get_device_name(0)
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Expected fixed TOFU snapshot and assigned BF16 H20")
    pairs = construct(args.data_dir, args.model / "tokenizer.model")
    saved = [
        json.loads(line)
        for file in ("pairs.jsonl", "controls.jsonl")
        for line in (HERE / file).read_text().splitlines()
    ]
    if pairs != saved:
        raise ValueError("Pair files differ from source")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    verify_inputs(tok, pairs)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            local_files_only=True,
        )
        .to("cuda")
        .eval()
        .requires_grad_(False)
    )
    for output in evaluate(model, tok, pairs):
        print(json.dumps(output, ensure_ascii=False), flush=True)
