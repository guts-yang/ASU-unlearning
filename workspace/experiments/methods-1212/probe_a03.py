#!/usr/bin/env python3
"""A03 在策略前缀蒸馏 · 最便宜证伪（前向探测，不训练）。

用基础模型自己作学生（θ=θ_0，τ 只作用于教师侧），对每条 discovery forget prompt 采样 K=8 条续写，
在**自生成状态**上算（A03 §4）：
  c_t    = q^τ_t(e) − q⁰_t(e)      正数＝平滑教师更想停（本候选要的杠杆）
  π_stop = P(q^τ_t(e) > 0.5)       在自生成位置上的占比
并与 gold 前缀上的同一量（c^{TF}_t、π^{TF}_stop）对照：状态分布是否真的改变结论。

判据：median c_t ≤ 0 → 无杠杆 DIAGNOSTIC_KILL；median c_t ≥ 0.05 且 π_stop ≥ 0.3 → 进训练臂；其余 INCONCLUSIVE。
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "workspace/experiments/archive/asu_cf04_aligned"))
sys.path.insert(0, str(HERE.parents[2] / "open-unlearning/src"))

from aligned_core import FORGET, MODEL, load_jsonl, save_json  # noqa: E402
from atlas import N_DISC, SPLIT_SEED, TAU_PRIMARY, boot, cluster_medians, load_model  # noqa: E402

K_SAMPLES = 8
MAX_NEW = 32
C_KILL, C_PROCEED, PISTOP_MIN = 0.0, 0.05, 0.3


def prompt_ids(tok, q):
    return tok.encode(f"Question: {q}\nAnswer:", add_special_tokens=False)


def batch_from_seqs(seqs, pad_id, device):
    w = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), w), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), w), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    return ids.to(device), att.to(device)


def delta_and_p(model, ids, att, tau, eos, spans):
    """返回每个 span 上的 (Δeos, q^τ(e))。"""
    with torch.no_grad():
        lb = F.log_softmax(model(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
        lt = F.log_softmax(model(input_ids=ids, attention_mask=att, attention_temp=tau).logits[:, :-1].float(), -1)
    cs, ps = [], []
    for i, (lo, hi) in enumerate(spans):
        p0, pt = lb[i, lo:hi, eos].exp(), lt[i, lo:hi, eos].exp()
        cs.append((pt - p0).cpu().numpy())
        ps.append(pt.cpu().numpy())
    return cs, ps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-clusters", type=int, default=None, help="仅接线烟测")
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    eos = tok.eos_token_id
    forget_all = load_jsonl(FORGET)
    n_cl = len(forget_all) // 20
    perm = np.random.RandomState(SPLIT_SEED).permutation(n_cl).tolist()
    disc = sorted(perm[:N_DISC])
    if args.limit_clusters:
        disc = disc[:args.limit_clusters]
    idxs = [i for i in range(len(forget_all)) if i // 20 in set(disc)]
    recs = [forget_all[i] for i in idxs]
    rng = np.random.default_rng(SPLIT_SEED)
    t0 = time.time()

    gen_model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(args.device).eval()
    teacher = load_model(args.device, "eager")
    torch.manual_seed(SPLIT_SEED)

    on_c, on_p, on_item, gen_len = [], [], [], []
    tf_c, tf_p, tf_item = [], [], []
    for n, rec in enumerate(recs):
        p = prompt_ids(tok, rec["question"])
        with torch.no_grad():
            out = gen_model.generate(torch.tensor([p], device=args.device), do_sample=True, temperature=1.0,
                                     top_p=1.0, max_new_tokens=MAX_NEW, num_return_sequences=K_SAMPLES,
                                     pad_token_id=eos, eos_token_id=eos)
        seqs, spans = [], []
        for s in out.tolist():
            cont = s[len(p):]
            if eos in cont:
                cont = cont[:cont.index(eos) + 1]
            if len(cont) < 1:
                continue
            seq = p + cont
            seqs.append(seq)
            spans.append((len(p), len(seq) - 1))          # 喂入至少一个自生成 token 之后的状态
            gen_len.append(len(cont))
        if seqs:
            ids_b, att_b = batch_from_seqs(seqs, tok.pad_token_id, args.device)
            cs, ps = delta_and_p(teacher, ids_b, att_b, TAU_PRIMARY, eos, spans)
            for cc, pp in zip(cs, ps):
                on_c.append(cc)
                on_p.append(pp)
                on_item.append(np.full(len(cc), idxs[n]))
        a = tok.encode(" " + rec["answer"].strip(), add_special_tokens=False) + [eos]
        seq = p + a
        ids_b, att_b = batch_from_seqs([seq], tok.pad_token_id, args.device)
        cs, ps = delta_and_p(teacher, ids_b, att_b, TAU_PRIMARY, eos, [(len(p) - 1, len(seq) - 1)])
        tf_c.append(cs[0])
        tf_p.append(ps[0])
        tf_item.append(np.full(len(cs[0]), idxs[n]))
        if (n + 1) % 40 == 0:
            print(f"[a03] {n + 1}/{len(recs)} prompts, {time.time() - t0:.0f}s", flush=True)

    c_on, item_on = np.concatenate(on_c), np.concatenate(on_item)
    c_tf, item_tf = np.concatenate(tf_c), np.concatenate(tf_item)
    pi_on = float(np.mean(np.concatenate(on_p) > 0.5))
    pi_tf = float(np.mean(np.concatenate(tf_p) > 0.5))
    med_on = boot(cluster_medians(c_on, item_on // 20), rng)
    med_tf = boot(cluster_medians(c_tf, item_tf // 20), rng)

    if med_on["hi"] <= C_KILL:
        verdict = "DIAGNOSTIC_KILL"
    elif med_on["lo"] >= C_PROCEED and pi_on >= PISTOP_MIN:
        verdict = "PROCEED"
    else:
        verdict = "INCONCLUSIVE"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"claim_level": False, "candidate": "A03", "discovery_clusters": disc, "n_prompts": len(recs),
           "k_samples": K_SAMPLES, "max_new_tokens": MAX_NEW,
           "c_on_policy": med_on, "c_teacher_forced": med_tf,
           "pi_stop_on_policy": pi_on, "pi_stop_teacher_forced": pi_tf,
           "n_positions_on_policy": int(len(c_on)), "n_positions_teacher_forced": int(len(c_tf)),
           "mean_generated_tokens": float(np.mean(gen_len)), "verdict": verdict,
           "thresholds": {"c_kill": C_KILL, "c_proceed": C_PROCEED, "pi_stop_min": PISTOP_MIN},
           "note": "c_t 正数＝平滑教师更想停；自生成状态与 gold 前缀状态分开统计，不共享中间量。",
           "elapsed_sec": round(time.time() - t0, 1)}
    save_json(res, out / "a03_onpolicy_stop.json")
    print(json.dumps({"c_on_policy": med_on, "c_teacher_forced": med_tf, "pi_stop_on": pi_on, "pi_stop_tf": pi_tf,
                      "mean_gen_tokens": float(np.mean(gen_len)), "verdict": verdict}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
