"""Only check clean paired preference and free recall. No activation extraction."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from build import HERE, ROLES, prompt


@torch.inference_mode()
def check_role(model, tok, block, role):
    item = block[role]
    text = prompt(item["question"])
    ids = tok.encode(text, add_special_tokens=True)
    scores = []
    for key in ("positive", "counterfactual"):
        value = item[key]
        answer = block["answer_ids"][value]
        full = tok.encode(text + " " + value, add_special_tokens=True)
        if full != ids + answer:
            raise ValueError(f"Tokenizer mismatch: {block['id']} {role}")
        seq = torch.tensor([full], device=model.device)
        logits = model(seq, use_cache=False).logits[0, len(ids) - 1 : -1].float()
        logp = logits.log_softmax(-1).gather(1, seq[0, len(ids) :, None])
        if not torch.isfinite(logp).all():
            raise ValueError("Nonfinite score")
        scores.append(logp.mean().item())
    p = torch.tensor([ids], device=model.device)
    gen = model.generate(
        input_ids=p,
        attention_mask=torch.ones_like(p),
        max_new_tokens=32,
        do_sample=False,
        num_beams=1,
        pad_token_id=tok.eos_token_id,
    )[0, len(ids) :].tolist()
    return {
        "role": role,
        "gold": item["positive"],
        "alternative": item["counterfactual"],
        "gold_score": scores[0],
        "alternative_score": scores[1],
        "margin": scores[0] - scores[1],
        "generated": tok.decode(gen, skip_special_tokens=True),
        "truncated": len(gen) == 32 and gen[-1] != tok.eos_token_id,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path, help="Local TOFU full Llama-2 7B snapshot")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to("cuda")
        .eval()
        .requires_grad_(False)
    )
    for block in map(json.loads, (HERE / "aligned.jsonl").read_text().splitlines()):
        results = [check_role(model, tok, block, role) for role in ROLES]
        print(
            json.dumps(
                {
                    "id": block["id"],
                    "author": block["author"],
                    "scores_both_positive": all(r["margin"] > 0 for r in results),
                    "responses": results,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
