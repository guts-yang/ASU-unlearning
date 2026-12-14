"""Frozen L16 readouts for the CF3-01 delta decomposition.

One forward per unique input, batch size 1, no padding. No generation, no
training, no activation patching, no layer scan. Readout sites are fixed by
workspace/idea-stage/CF3-01-delta/refine-logs/EXPERIMENT_PLAN.md:
    pre  = token_start - 1   (zero control)
    main = token_end - 1     (last occupation token)
    post = token_end         (first native token after the occupation)
The layer is the zero-based block 16 output residual stream, captured with a
forward hook so the final RMSNorm cannot overwrite it.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from build import construct, prompt  # noqa: E402
from screen import REV, span_score, verify_inputs  # noqa: E402

LAYER = 16
SITES = ("pre", "main", "post")
KEYS = ("positive", "counterfactual")
EXPECTED_UNIQUE = 37


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def plan_inputs(tok, pairs):
    """Deduplicate full inputs by token ids; a shared positive is one forward."""
    index, order, seq_of, users = {}, [], {}, {}
    for ri, p in enumerate(pairs):
        q = prompt(p["question"])
        for ki, key in enumerate(KEYS):
            ids = tok.encode(q + p[key])
            k = tuple(ids)
            if k not in index:
                index[k] = len(order)
                order.append(ids)
            si = index[k]
            seq_of[ri, ki] = si
            users.setdefault(si, []).append((ri, ki))
    return order, seq_of, users


@torch.inference_mode()
def forward(model, ids):
    """Return (block-16 residual stream, logits). Batch size 1, no padding."""
    store = []

    def hook(_module, _args, out):
        h = out[0] if isinstance(out, tuple) else out
        store.append(h[0].float().cpu().numpy())

    handle = model.model.layers[LAYER].register_forward_hook(hook)
    try:
        logits = model(ids, use_cache=False).logits
    finally:
        handle.remove()
    if len(store) != 1:
        raise ValueError("layer hook fired an unexpected number of times")
    states = store[0]
    if not np.isfinite(states).all():
        raise ValueError("nonfinite states")
    return states, logits


@torch.inference_mode()
def embed(model, ids):
    e = model.model.embed_tokens(ids)[0].float().cpu().numpy()
    if not np.isfinite(e).all():
        raise ValueError("nonfinite embeddings")
    return e


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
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
        for line in (HERE.parent / file).read_text().splitlines()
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
    if model.config.hidden_size != 4096 or len(model.model.layers) != 32:
        raise ValueError("expected TOFU Llama-2 7B")

    order, seq_of, users = plan_inputs(tok, pairs)
    if len(order) != EXPECTED_UNIQUE:
        raise ValueError(
            f"expected {EXPECTED_UNIQUE} unique inputs, got {len(order)}"
        )

    sites_of = {
        ri: (p["token_start"] - 1, p["token_end"] - 1, p["token_end"])
        for ri, p in enumerate(pairs)
    }
    n = len(pairs)
    hidden = model.config.hidden_size
    l16 = np.zeros((n, 2, 3, hidden), dtype=np.float32)
    emb = np.zeros((n, 2, 3, hidden), dtype=np.float32)
    noise_site = np.zeros((n, 2, 3), dtype=np.float64)
    noise_full = np.zeros((n, 2), dtype=np.float64)
    prefix_max_abs_diff = np.zeros(n, dtype=np.float64)
    scores = {}

    # Two passes per unique input: the second only measures numeric noise.
    full = {}
    for si, ids in enumerate(order):
        t = torch.tensor([ids], device=model.device)
        s1, logits = forward(model, t)
        s2, _ = forward(model, t)
        e = embed(model, t)
        full[si] = s1
        for ri, ki in users[si]:
            p = pairs[ri]
            for j, pos in enumerate(sites_of[ri]):
                l16[ri, ki, j] = s1[pos]
                emb[ri, ki, j] = e[pos]
                noise_site[ri, ki, j] = float(np.abs(s1[pos] - s2[pos]).max())
            noise_full[ri, ki] = float(np.abs(s1 - s2).max())
            # Same frozen span scoring as the screen, from the same forward.
            scores[ri, ki] = span_score(
                logits, t, p["token_start"], p["token_end"]
            )
        print(f"{si + 1}/{len(order)} seq len {len(ids)}", flush=True)

    for ri, p in enumerate(pairs):
        a, b = full[seq_of[ri, 0]], full[seq_of[ri, 1]]
        if a.shape != b.shape:
            raise ValueError(f"positive/counterfactual length mismatch at {p['ref']}")
        # Causal model: everything before the first differing token must match.
        prefix_max_abs_diff[ri] = float(
            np.abs(a[: p["token_start"]] - b[: p["token_start"]]).max()
        )

    margins = []
    for ri, p in enumerate(pairs):
        gold, alt = scores[ri, 0], scores[ri, 1]
        margins.append(
            {
                "ref": p["ref"],
                "role": p["role"],
                "gold": p["gold"],
                "foil": p["foil"],
                "gold_score": gold,
                "alternative_score": alt,
                "margin": gold - alt,
            }
        )

    records = []
    for ri, p in enumerate(pairs):
        q = prompt(p["question"])
        pos_ids = order[seq_of[ri, 0]]
        cf_ids = order[seq_of[ri, 1]]
        post = pos_ids[p["token_end"]]
        records.append(
            {
                "index": ri,
                "ref": p["ref"],
                "role": p["role"],
                "peer": p["peer"],
                "question": p["question"],
                "gold": p["gold"],
                "foil": p["foil"],
                "token_start": p["token_start"],
                "token_end": p["token_end"],
                "gold_ids": p["gold_ids"],
                "foil_ids": p["foil_ids"],
                "sites": dict(zip(SITES, sites_of[ri])),
                "main_token_pos": pos_ids[p["token_end"] - 1],
                "main_token_cf": cf_ids[p["token_end"] - 1],
                "post_token_pos": post,
                "post_token_cf": cf_ids[p["token_end"]],
                "post_text_pos": tok.convert_ids_to_tokens([post])[0],
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "states.npz",
        l16=l16,
        emb=emb,
        noise_site=noise_site,
        noise_full=noise_full,
        prefix_max_abs_diff=prefix_max_abs_diff,
    )
    with (args.out / "margins.jsonl").open("w") as f:
        for m in margins:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    save_json(
        args.out / "meta.json",
        {
            "model": str(args.model.absolute()),
            "revision": args.model.name,
            "gpu": torch.cuda.get_device_name(0),
            "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "python": sys.version.split()[0],
            "dtype": str(model.dtype),
            "attention": "eager",
            "layer": LAYER,
            "layer_meaning": "zero-based block 16 output residual stream, FP32 before use",
            "sites": list(SITES),
            "site_definition": {
                "pre": "token_start - 1",
                "main": "token_end - 1",
                "post": "token_end",
            },
            "batch_size": 1,
            "unique_sequences": len(order),
            "sequence_lengths": [len(x) for x in order],
            "git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=HERE.parent, text=True
            ).strip(),
            "hashes": {
                **{
                    name: digest(HERE.parent / name)
                    for name in ("pairs.jsonl", "controls.jsonl", "build.py", "screen.py")
                },
                **{name: digest(HERE / name) for name in ("collect.py", "analyze.py")},
                **{
                    p.name: digest(p)
                    for p in args.model.iterdir()
                    if p.name
                    in {
                        "config.json",
                        "tokenizer.json",
                        "tokenizer.model",
                        "tokenizer_config.json",
                        "model.safetensors.index.json",
                    }
                },
            },
            "records": records,
        },
    )
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
