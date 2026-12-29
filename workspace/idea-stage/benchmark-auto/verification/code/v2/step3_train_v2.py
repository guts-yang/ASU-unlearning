"""v2 training: two SFT arms x 3 seeds + DPO + GradDiff (no specified new answer).

All arms start from the same frozen initial checkpoint with the same trainable parameter set,
same retain replay, and frozen step budget. Retain answers come from retain90 (original answer).
"""
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from common import (CKPT_DIR, DATA_DIR, OUT_DIR, SEEDS, TOFU_DIR, read_jsonl, write_json)
from model_utils import SFTData, collate, load_base, train_lora_sft


def load_retain(n, seed):
    rows = [json.loads(l) for l in (TOFU_DIR / "retain90.json").read_text().splitlines() if l.strip()]
    return [(r["question"], r["answer"]) for r in random.Random(seed).sample(rows, min(n, len(rows)))]


def train_dpo(rows, out_dir, seed=SEEDS[0], lr=3e-4, epochs=8, beta=0.1, batch_size=4, grad_accum=2):
    """DPO: win = y_neg, lose = original answer, + retain NLL. Uses frozen base + same LoRA cfg."""
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    torch.manual_seed(seed)
    tok, base = load_base()
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                     target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM", bias="none")
    model = get_peft_model(base, cfg).cuda()
    ref = AutoModelForCausalLM.from_pretrained(
        "/jizhicfs/chenyliao/llm-unlearning/models/open-unlearning/tofu_Llama-3.2-1B-Instruct_full",
        torch_dtype=torch.float32, attn_implementation="eager").cuda().eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    import math
    from model_utils import format_chat
    def seq_logp(m, q, a):
        prompt = format_chat(tok, q)[0].tolist()
        resp = tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
        ids = torch.tensor([(prompt + resp)[:512]], device="cuda")
        lab = torch.tensor([([-100] * len(prompt) + resp)[:512]], device="cuda")
        out = m(input_ids=ids)
        logp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
        tgt = lab[0, 1:]
        mask = tgt != -100
        return (logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask).sum()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    steps = math.ceil(len(rows) / (batch_size * grad_accum)) * epochs
    gstep = 0
    loss_sum = 0.0
    for ep in range(epochs):
        random.Random(seed + ep).shuffle(rows)
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            opt.zero_grad()
            tot = 0.0
            for q, y_neg, y_orig in batch:
                with torch.no_grad():
                    rw = seq_logp(ref, q, y_neg)
                    rl = seq_logp(ref, q, y_orig)
                pw = seq_logp(model, q, y_neg)
                pl = seq_logp(model, q, y_orig)
                dpo_loss = -torch.nn.functional.logsigmoid(beta * ((pw - rw) - (pl - rl)))
                tot = tot + dpo_loss
            (tot / len(batch) / grad_accum).backward()
            if ((i // batch_size) + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                gstep += 1
                loss_sum += float(tot.detach()) / len(batch)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return {"n": len(rows), "epochs": epochs, "steps": gstep, "mean_loss": loss_sum / max(1, gstep),
            "beta": beta, "elapsed_sec": round(time.time() - t0, 1)}


def main():
    t0 = time.time()
    tg = {r["id"]: r for r in read_jsonl(DATA_DIR / "train_global.jsonl")}
    tp = {r["id"]: r for r in read_jsonl(DATA_DIR / "train_perq.jsonl")}
    common = sorted(set(tg) & set(tp))
    rows_g = [(tg[k]["question"], tg[k]["y_neg"]) for k in common]
    rows_p = [(tp[k]["question"], tp[k]["y_neg"]) for k in common]
    retain = load_retain(len(common), SEEDS[0])
    stats = {"common_questions": len(common), "retain_rows": len(retain),
             "lr": 3e-4, "epochs": 12, "effective_batch": 8, "lora_r": 8, "lora_alpha": 16}
    for seed in SEEDS:
        stats[f"arm_global_s{seed}"] = train_lora_sft(rows_g + retain, CKPT_DIR / f"arm_global_s{seed}",
                                                       seed=seed, lr=3e-4, epochs=12, batch_size=4, grad_accum=2)
        stats[f"arm_perq_s{seed}"] = train_lora_sft(rows_p + retain, CKPT_DIR / f"arm_perq_s{seed}",
                                                     seed=seed, lr=3e-4, epochs=12, batch_size=4, grad_accum=2)
        print(f"[v2] seed {seed} done in {time.time()-t0:.1f}s", flush=True)
    # DPO on global arm (win=y_neg, lose=orig)
    dpo_rows = [(tg[k]["question"], tg[k]["y_neg"], tg[k]["answer"]) for k in common]
    stats["dpo_global"] = train_dpo(dpo_rows, CKPT_DIR / "dpo_global", seed=SEEDS[0])
    print("[v2] dpo done", stats["dpo_global"], flush=True)
    # GradDiff (no specified new answer): gradient ascent on forget original + retain NLL
    from model_utils import format_chat, collate
    t1 = time.time()
    torch.manual_seed(SEEDS[0])
    tok, base = load_base()
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                     target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM", bias="none")
    gd = get_peft_model(base, cfg).cuda().train()
    opt = torch.optim.AdamW([p for p in gd.parameters() if p.requires_grad], lr=1e-5)
    forget = [(tg[k]["question"], tg[k]["answer"]) for k in common]
    for ep in range(4):
        random.Random(SEEDS[0] + ep).shuffle(forget)
        for i in range(0, len(forget), 4):
            opt.zero_grad()
            for q, a in forget[i:i + 4]:
                ds = SFTData(tok, [(q, a)])
                ids, lab, mask = [x.cuda() for x in collate([ds[0]], tok.eos_token_id)]
                loss = gd(input_ids=ids, attention_mask=mask, labels=lab).loss
                (-loss / 4).backward()
            for q, a in retain[i:i + 4]:
                ds = SFTData(tok, [(q, a)])
                ids, lab, mask = [x.cuda() for x in collate([ds[0]], tok.eos_token_id)]
                (gd(input_ids=ids, attention_mask=mask, labels=lab).loss / 4).backward()
            opt.step()
    (CKPT_DIR / "grad_diff").mkdir(parents=True, exist_ok=True)
    gd.save_pretrained(CKPT_DIR / "grad_diff")
    tok.save_pretrained(CKPT_DIR / "grad_diff")
    stats["grad_diff"] = {"n_forget": len(forget), "n_retain": len(retain), "epochs": 4, "lr": 1e-5,
                          "elapsed_sec": round(time.time() - t1, 1)}
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    write_json(OUT_DIR / "step3_summary.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
