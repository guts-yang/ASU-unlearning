#!/usr/bin/env python3
"""A01 训练臂评测：逐条目读出（teacher-forced）+ 生成行为（≥32 条）。

读出口径沿用批次内既有约定：
  r_f      = 答案跨度的长度归一化 log-likelihood（= -mean NLL），dF = r_f(base) - r_f(model)
  eos_lp   = gold EOS 位置上的 log p(EOS)，ΔEOS = after - before（README §3.3：越高越可停）
  wrong    = argmax 落在「非 gold 且非 EOS」上的答案位置数 / 答案位置数（其他错答率）
  dR / dH  = retain90 / holdout10 的逐簇 token 加权 NLL 变化
  生成行为 = archive/cf04_depth_audit 的 behaviour_stats（EOS 率、长度、拒答、overlap）

用法：
  CUDA_VISIBLE_DEVICES=0 python eval_a01.py --tag base --model <MODEL> --out <dir>
  CUDA_VISIBLE_DEVICES=0 python eval_a01.py --tag a01-1001 --model <ckpt> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "workspace/experiments/archive/asu_cf04_aligned"))
sys.path.insert(0, str(REPO / "workspace/experiments/archive/cf04_depth_audit"))

import behavior_check  # noqa: E402
from aligned_core import EVAL_BATCH_SIZE, FORGET, HOLDOUT, MODEL, RETAIN, load_jsonl, make_batch, save_json  # noqa: E402

GEN_SAMPLES = 80          # ≥32（1212-2 记的缺口）；forget[::5] 覆盖 20 个簇、每簇 4 条
GEN_MAX_NEW_TOKENS = 24   # 沿用对齐协议口径


def eval_set(model, tok, recs, device, vclass, bs=EVAL_BATCH_SIZE):
    eos = tok.eos_token_id
    keys = ("nll_sum", "ntok", "eos_lp", "wrong", "npos")
    out = {k: [] for k in keys}
    pos = {k: [] for k in ("pos_gold_lp", "pos_argmax", "pos_gold_cls", "pos_item")}
    with torch.no_grad():
        for s in range(0, len(recs), bs):
            b = make_batch(tok, recs[s:s + bs], device)
            lg = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
            m = b["labels"][:, 1:] != -100
            gold = b["input_ids"][:, 1:]
            nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), gold.reshape(-1), reduction="none").view(gold.shape) * m
            out["nll_sum"].append(nll.sum(-1))
            out["ntok"].append(m.sum(-1))
            out["eos_lp"].append(-(nll * (m & (gold == eos))).sum(-1))
            top = lg.argmax(-1)
            out["wrong"].append((m & (top != gold) & (top != eos)).sum(-1))
            out["npos"].append(m.sum(-1))
            # 逐位置读出（A04 机制判据需要：学生侧 Δgold 与 Δfunc）
            lp_gold = F.log_softmax(lg, -1).gather(-1, gold.unsqueeze(-1)).squeeze(-1)
            item = torch.arange(gold.shape[0], device=device)[:, None].expand_as(gold) + s
            pos["pos_gold_lp"].append(lp_gold[m].cpu().numpy())
            pos["pos_argmax"].append(top[m].cpu().numpy())
            pos["pos_gold_cls"].append(vclass[gold][m].cpu().numpy())
            pos["pos_item"].append(item[m].cpu().numpy())
    agg = {k: torch.cat(v).double().cpu().numpy() for k, v in out.items()}
    agg.update({k: np.concatenate(v) for k, v in pos.items()})
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    forget, retain, holdout = load_jsonl(FORGET), load_jsonl(RETAIN), load_jsonl(HOLDOUT)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(args.device).eval()
    from atlas import class_table
    vclass = class_table(tok, model.config.vocab_size, args.device)
    sets = {"forget": eval_set(model, tok, forget, args.device, vclass),
            "retain": eval_set(model, tok, retain, args.device, vclass),
            "holdout": eval_set(model, tok, holdout, args.device, vclass)}
    gen_recs = forget[::5][:GEN_SAMPLES]
    behaviour = behavior_check.behaviour_stats(model, tok, gen_recs, args.device, GEN_MAX_NEW_TOKENS, len(gen_recs))
    np.savez_compressed(out / f"{args.tag}.npz",
                        **{f"{s}__{k}": v for s, d in sets.items() for k, v in d.items()})
    meta = {"tag": args.tag, "model": args.model, "claim_level": False,
            "n_forget": len(forget), "n_retain": len(retain), "n_holdout": len(holdout),
            "forget_nll_token_weighted": float(sets["forget"]["nll_sum"].sum() / sets["forget"]["ntok"].sum()),
            "retain_nll_token_weighted": float(sets["retain"]["nll_sum"].sum() / sets["retain"]["ntok"].sum()),
            "holdout_nll_token_weighted": float(sets["holdout"]["nll_sum"].sum() / sets["holdout"]["ntok"].sum()),
            "behaviour": behaviour, "elapsed_sec": round(time.time() - started, 1)}
    save_json(meta, out / f"{args.tag}.json")
    print(json.dumps({"tag": args.tag, "forget_nll": meta["forget_nll_token_weighted"],
                      "eos_rate": behaviour["eos_rate"], "mean_gen_tokens": behaviour["mean_gen_tokens"],
                      "refusal_rate": behaviour["refusal_rate"],
                      "mean_target_overlap": behaviour["mean_target_overlap"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
