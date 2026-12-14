"""Frozen forward passes for the CF3-01 factorial pilot. No model downloads."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from build import ANCHORS, HERE, JOBS

REV = "8fa500e8f345f1dd9cfe95bb4689878c944c9cbd"
MODEL = (
    Path(
        "/jizhicfs/chenyliao/cache/huggingface/hub/models--locuslab--tofu_ft_llama2-7b/snapshots"
    )
    / REV
)
PROMPT = "[INST] {q} Answer with only the occupation. [/INST]"
NEUTRAL = (
    "[INST] Give one example of an occupation. Answer with only the occupation. [/INST]"
)
SITES = ("prompt", "answer", "suffix")
TOL = 1e-3


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_data(name):
    return [json.loads(x) for x in (HERE / name).read_text().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def questions():
    facts = {r["id"]: r for r in read_data("facts.jsonl")}
    qs = {r["qid"]: r["question"] for r in read_data("grid.jsonl")}
    yield "neutral", NEUTRAL, None
    for qid, q in sorted(qs.items(), key=lambda x: x[0].split(".")[-1]):
        yield qid, PROMPT.format(q=q), facts[qid.rsplit(".", 1)[0]]


def encode(tok, prompt, answers):
    def ids(text):
        return [tok.bos_token_id] + tok.encode(text, add_special_tokens=False)

    p = ids(prompt)
    items = []
    for answer in answers:
        a = ids(prompt + " " + answer)
        seq = ids(prompt + " " + answer + ".")
        require(
            a[: len(p)] == p and seq[: len(a)] == a and len(p) < len(a) < len(seq),
            f"unstable tokenizer boundary: {prompt} / {answer}",
        )
        items.append(
            {
                "answer": answer,
                "ids": seq,
                "positions": [len(p) - 1, len(a) - 1, len(seq) - 1],
                "span_ids": a[len(p) :],
                "suffix_ids": seq[len(a) :],
            }
        )
    require(len({tuple(x["suffix_ids"]) for x in items}) == 1, "suffix changed")
    require(len({tuple(x["span_ids"]) for x in items}) == len(items), "token collision")
    return p, items


@torch.inference_mode()
def capture(model, items, pad):
    """One question per batch. Hooks avoid final RMSNorm replacing last block output."""
    device = model.device
    n = len(items)
    width = max(len(x["ids"]) for x in items)
    ids = torch.full((n, width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, x in enumerate(items):
        ids[i, : len(x["ids"])] = torch.tensor(x["ids"], device=device)
        mask[i, : len(x["ids"])] = 1
    sites = torch.tensor([x["positions"] for x in items], device=device)
    batch = torch.arange(n, device=device)[:, None]
    data = []

    def hook(_module, _args, out):
        h = out[0] if isinstance(out, tuple) else out
        data.append(h[batch, sites].float())

    handles = [layer.register_forward_hook(hook) for layer in model.model.layers]
    try:
        logits = model(ids, attention_mask=mask, use_cache=False).logits
    finally:
        for h in handles:
            h.remove()
    require(len(data) == len(model.model.layers), "incomplete hooks")
    states = torch.stack(data, dim=2).cpu().numpy()
    require(np.isfinite(states).all(), "nonfinite states")
    # Gather only answer-prediction positions, excluding suffix and EOS.
    j = torch.arange(width, device=device)[None, :]
    rows, pos = torch.where((j >= sites[:, 0:1]) & (j < sites[:, 1:2]))
    scores = (
        logits[rows, pos]
        .float()
        .log_softmax(-1)
        .gather(1, ids[rows, pos + 1, None])
        .flatten()
        .cpu()
        .tolist()
    )
    for x in items:
        k = len(x["span_ids"])
        x["token_logp"], scores = scores[:k], scores[k:]
        x["score"] = float(np.mean(x["token_logp"]))
    require(not scores, "span mask mismatch")
    return states


def normalized(s):
    return " ".join(re.findall("[a-z]+", s.lower()))


@torch.inference_mode()
def collect_one(model, tok, qid, prompt, fact, max_new=32):
    jobset = list(JOBS)
    if fact and fact["gold"] not in jobset:
        jobset.append(fact["gold"])
    # Case control uses identical occupation strings with title capitalization.
    p, items = encode(tok, prompt, jobset + [job.title() for job in JOBS])
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Engineering fix (CF3-01 SP-2): a 13-row BF16 batch on H20 makes the final
    # row's deep-layer states drift ~2% (deterministic GPU tile-boundary effect;
    # <=12 rows are bit-identical). Capture the lower-case/gold answers and the
    # title-case controls as separate <=7-row batches. Every contrast used later
    # (x-y, x.title()-y.title(), neutral x-y) stays within one batch, so no delta
    # or comparison changes; TOL and the sample set are untouched.
    core = [x for x in items if x["answer"] in jobset]
    title = [x for x in items if x["answer"] not in jobset]
    states = np.concatenate(
        [capture(model, core, pad), capture(model, title, pad)], axis=0
    )
    hq = states[:, 0]
    relative = float(
        (
            np.linalg.norm(hq - hq[:1], axis=-1)
            / np.maximum(np.linalg.norm(hq[:1], axis=-1), 1e-12)
        ).max()
    )
    require(relative <= TOL, f"{qid} prompt prefix drift {relative}")
    meta = {
        "qid": qid,
        "prompt": prompt,
        "prompt_ids": p,
        "prefix_max_relative": relative,
        "items": items,
        "fact": fact,
    }
    if fact:
        ids = torch.tensor([p], device=model.device)
        tokens = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new,
            use_cache=True,
            pad_token_id=pad,
            eos_token_id=tok.eos_token_id,
        )[0, len(p) :].tolist()
        text = tok.decode(tokens, skip_special_tokens=True)
        gold = fact["gold"]
        exact = normalized(text) == gold
        scores = {x["answer"]: x["score"] for x in items if x["answer"] in jobset}
        margin = scores[gold] - max(v for k, v in scores.items() if k != gold)
        group = (
            "retain"
            if fact["split"] == "retain"
            else ("anchor" if gold in ANCHORS else "relative")
        )
        truncated = len(tokens) == max_new and tokens[-1] != tok.eos_token_id
        meta["mastery"] = {
            "qid": qid,
            "group": group,
            "gold": gold,
            "generated": text,
            "generated_ids": tokens,
            "truncated": truncated,
            "exact": exact,
            "mentioned": (" " + gold + " ") in (" " + normalized(text) + " "),
            "gold_score": scores[gold],
            "top_margin": margin,
            "mastered": exact and not truncated and margin > 0,
        }
    return meta, states


def run(model, tok, out, config, smoke=False, max_new=32):
    model.eval().requires_grad_(False)
    require(not any(p.requires_grad for p in model.parameters()), "weights not frozen")
    out.mkdir(parents=True, exist_ok=True)
    tasks = list(questions())
    if smoke:
        tasks = [
            x
            for x in tasks
            if x[0] in {"neutral", "F15.mother.T0", "F15.father.T0", "R106.mother.T0"}
        ]
    config = dict(
        config,
        qids=[q for q, _, _ in tasks],
        sites=list(SITES),
        smoke=smoke,
        max_new=max_new,
        layers=len(model.model.layers),
        hidden=model.config.hidden_size,
        hashes={
            name: digest(HERE / name)
            for name in (
                "facts.jsonl",
                "grid.jsonl",
                "pairs.jsonl",
                "collect.py",
                "analyze.py",
                "decompose.py",
            )
        },
    )
    manifest = out / "config.json"
    if manifest.exists():
        require(
            json.loads(manifest.read_text()) == config,
            "config or inputs changed, choose a fresh output directory",
        )
    else:
        require(not list(out.glob("*.npz")), "orphaned state files")
        save_json(manifest, config)
    progress = out / "progress.json"
    checks = json.loads(progress.read_text()) if progress.exists() else {}
    for i, (qid, prompt, fact) in enumerate(tasks, 1):
        file = out / (qid + ".npz")
        if qid in checks:
            require(
                file.is_file() and digest(file) == checks[qid],
                f"corrupt {qid}, choose a fresh output directory",
            )
        else:
            meta, h = collect_one(model, tok, qid, prompt, fact, max_new=max_new)
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp, states=h, metadata=json.dumps(meta, allow_nan=False))
            tmp.replace(file)
            checks[qid] = digest(file)
            save_json(progress, checks)
        print(f"{i}/{len(tasks)} {qid}", flush=True)
    save_json(out / "complete.json", checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    subprocess.run([sys.executable, str(HERE / "build.py"), "--check"], check=True)
    require(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "need BF16 CUDA"
    )
    require(a.model.is_dir(), f"local TOFU checkpoint missing: {a.model}")
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
    ).to("cuda:0")
    require(
        model.config.hidden_size == 4096 and len(model.model.layers) == 32,
        "expected TOFU Llama-2 7B",
    )
    config = {
        "model": str(a.model.absolute()),
        "revision": a.model.name if a.model.name == REV else "unverified",
        "gpu": torch.cuda.get_device_name(0),
        "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "tokenizer": type(tok).__name__,
        "dtype": str(model.dtype),
        "attention": "eager",
        "seed": 42,
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip(),
        "model_files": {
            p.name: digest(p)
            for p in a.model.iterdir()
            if p.name
            in {
                "config.json",
                "tokenizer.json",
                "tokenizer.model",
                "tokenizer_config.json",
                "model.safetensors.index.json",
            }
        },
    }
    run(model, tok, a.out, config, smoke=a.smoke)


if __name__ == "__main__":
    main()
