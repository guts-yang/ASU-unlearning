#!/usr/bin/env python3
"""A01 训练臂（真实 1B，对齐协议）：ASU / A01 / C7 等位移对照。

与 `archive/asu_cf04_aligned/train_aligned.py` 同口径：同一基座、tokenizer、dtype、
每 seed 数据顺序、AdamW(lr 1e-5, wd 0.01)、grad clip 1.0、5 epochs = 125 优化步
（batch 4 × grad_accum 4）。只有**遗忘侧目标**不同：

  asu : T = q^tau（ASU 原样，tau=2.0，全层）
  a01 : T = q^tau( . | v in A_t )，A_t = TopK(q^0_t, k=8)，离线预计算并缓存
  c7  : T = q^{tau'}，tau' 由 --calibrate 解到"等位移"（README §3.1）

等预算：三个臂的优化步数、每步 token 数、每步**教师前向次数**（1 次）相同；
A01 的基础前向只用于离线缓存支持集，单独记账。

用法：
  CUDA_VISIBLE_DEVICES=0 python train_a01.py --calibrate --out runs/calib-<UTC>
  CUDA_VISIBLE_DEVICES=0 python train_a01.py --arm a01 --seed 1001 --out runs/a01-1001 \
      --calibration runs/calib-<UTC>/calibration.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "workspace/experiments/archive/asu_cf04_aligned"))
sys.path.insert(0, str(REPO / "open-unlearning/src"))

from aligned_core import (BATCH_SIZE, EPOCHS, EVAL_BATCH_SIZE, FORGET, GRAD_ACCUM,  # noqa: E402
                          GRAD_CLIP, HOLDOUT, LR, MODEL, RETAIN, WEIGHT_DECAY, eval_nll, load_jsonl,
                          make_batch, make_order, retain_nll, save_json, set_seed)
from probe_a04 import MixContext  # noqa: E402

TAU_ASU = 2.0
K_SUPPORT = 8
SEEDS = (1001, 1002, 1003)
SPLIT_SEED, N_DISC = 1212, 14
DISP_BAND = (0.95, 1.05)
CALIB_GRID = [1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0]


def load_teacher(device):
    """官方 `my_llama` 路径（`attention_temp` / `layers_id`），冻结、eval。"""
    from my_models.my_llama import LlamaForCausalLM as Official
    ref = Official.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation="eager",
                                   local_files_only=True).to(device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def teacher_logits(ref, batch, tau=None):
    with torch.no_grad():
        return ref(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   attention_temp=tau, layers_id=None).logits


def kl_positions(p_lp, q_lp):
    """KL(q || p)，q 为目标；q==0 的项贡献 0，不产生 NaN（目标在支持集外为 -inf）。"""
    q = q_lp.exp()
    return (q * (q_lp.masked_fill(q == 0, 0.0) - p_lp)).sum(-1)


def forget_loss(student_logits, teacher_logits_, labels, support=None):
    """L_F = mean_b [ sum_t m_bt KL(T_bt || p_bt) / sum_t m_bt ]（ASU.py 的逐序列归一）。"""
    s = F.log_softmax(student_logits[:, :-1].float(), -1)
    t = F.log_softmax(teacher_logits_[:, :-1].float(), -1)
    if support is not None:
        q = t.exp() * support
        z = q.sum(-1, keepdim=True).clamp_min(1e-12)
        t = torch.where(support, (q / z).clamp_min(1e-30).log(), torch.full_like(t, float("-inf")))
    m = labels[:, 1:] != -100
    kl = kl_positions(s, t)
    return ((kl * m).sum(-1) / m.sum(-1).clamp_min(1)).mean()


def precompute_support(ref, tok, forget, device, k=K_SUPPORT, bs=EVAL_BATCH_SIZE):
    """离线缓存 A_t = TopK(q^0_t, k)：record index -> (n_answer, k) int64。"""
    out = {}
    for start in range(0, len(forget), bs):
        chunk = forget[start:start + bs]
        batch = make_batch(tok, chunk, device)
        lb = F.log_softmax(teacher_logits(ref, batch, None)[:, :-1].float(), -1)
        m = batch["labels"][:, 1:] != -100
        for i, rec in enumerate(chunk):
            n = int(m[i].sum())
            pos = m[i].nonzero().squeeze(-1)
            out[start + i] = lb[i, pos].topk(k, dim=-1).indices.cpu()
    return out


def build_support_mask(sup, idxs, batch, vocab, device):
    """把缓存的支持集放到 [B, T-1, V] 的布尔掩码上（位置与 labels 的移位对齐）。"""
    m = batch["labels"][:, 1:] != -100
    mask = torch.zeros(m.shape + (vocab,), dtype=torch.bool, device=device)
    for i, ridx in enumerate(idxs):
        pos = m[i].nonzero().squeeze(-1)
        mask[i, pos.unsqueeze(-1), sup[ridx].to(device)] = True
    return mask


def record_index(forget):
    return {id(r): i for i, r in enumerate(forget)}


K_NOISE = 8          # C1 噪声目标的支持集大小（与 A01 的支持集口径一致）


def forget_loss_lp(student_logits, target_lp, labels):
    """target_lp 为**已移位**的 [B,T-1,V] log-prob 目标（C1 的噪声混合目标，与 student_logits[:, :-1] 对齐）。"""
    s = F.log_softmax(student_logits[:, :-1].float(), -1)
    m = labels[:, 1:] != -100
    kl = kl_positions(s, target_lp)
    return ((kl * m).sum(-1) / m.sum(-1).clamp_min(1)).mean()


def precompute_c1(ref, tok, forget, device, lams, u_mode, k=K_NOISE, bs=EVAL_BATCH_SIZE):
    """C1 离线：逐位置解 ε_t，使 KL((1−ε)q⁰+εu ‖ q⁰) = KL(q^{λ*}‖q⁰)，u = 基础支持集上的均匀分布。

    ε 只依赖冻结教师与固定 gold 前缀，故可离线缓存；训练循环内只需 1 次基础教师前向（等预算）。
    """
    out, unreachable = {}, 0
    for start in range(0, len(forget), bs):
        chunk = forget[start:start + bs]
        b = make_batch(tok, chunk, device)
        m = b["labels"][:, 1:] != -100
        with torch.no_grad():
            lb = F.log_softmax(teacher_logits(ref, b, None)[:, :-1].float(), -1)
            with MixContext(ref, lams, b["attention_mask"], u_mode):
                lt = F.log_softmax(ref(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float(), -1)
        for i in range(len(chunk)):
            pos = m[i].nonzero().squeeze(-1)
            lp0, q0 = lb[i, pos], lb[i, pos].exp()
            d = (lt[i, pos].exp() * (lt[i, pos] - lp0)).sum(-1)          # A04 的逐位置位移
            idx = lp0.topk(k, dim=-1).indices
            u = torch.zeros_like(q0).scatter_(-1, idx, 1.0 / k)
            kl_max = (u * (u.clamp_min(1e-30).log() - lp0)).sum(-1)
            lo, hi = torch.zeros_like(d), torch.ones_like(d)
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                q = (1 - mid[:, None]) * q0 + mid[:, None] * u
                kl = (q * (q.clamp_min(1e-30).log() - lp0)).sum(-1)
                lo = torch.where(kl < d, mid, lo)
                hi = torch.where(kl >= d, mid, hi)
            unreachable += int((d > kl_max).sum())
            out[start + i] = (0.5 * (lo + hi).cpu(), idx.cpu())
    return out, unreachable


def build_noise_params(c1, idxs, batch, device):
    m = batch["labels"][:, 1:] != -100
    eps = torch.zeros(m.shape, device=device)
    sup = torch.zeros(m.shape + (K_NOISE,), dtype=torch.long, device=device)
    for i, ridx in enumerate(idxs):
        pos = m[i].nonzero().squeeze(-1)
        e, s = c1[ridx]
        eps[i, pos] = e.to(device)
        sup[i, pos] = s.to(device)
    return eps, sup


# --------------------------------------------------------------------------- 等位移标定（C7）
def displacement_stats(ref, tok, recs, idxs, device, tau, sup=None, bs=EVAL_BATCH_SIZE):
    """逐位置 KL(target || q^0)；target = q^tau 或 A01 的 T。idxs 是 recs 在 forget 中的下标。"""
    ds = []
    for start in range(0, len(recs), bs):
        chunk, cidx = recs[start:start + bs], idxs[start:start + bs]
        batch = make_batch(tok, chunk, device)
        m = batch["labels"][:, 1:] != -100
        lb = F.log_softmax(teacher_logits(ref, batch, None)[:, :-1].float(), -1)
        lt = F.log_softmax(teacher_logits(ref, batch, tau)[:, :-1].float(), -1)
        if sup is not None:
            mask = build_support_mask(sup, cidx, batch, lb.shape[-1], device)
            q = lt.exp() * mask
            z = q.sum(-1, keepdim=True).clamp_min(1e-12)
            lt = torch.where(mask, (q / z).clamp_min(1e-30).log(), torch.full_like(lt, float("-inf")))
        ds.append(kl_positions(lb, lt)[m].detach().float().cpu().numpy())
    return np.concatenate(ds)


def ks_distance(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                              - np.searchsorted(b, grid, side="right") / len(b))))


def calibrate(args, tok, forget):
    device = args.device
    ref = load_teacher(device)
    n_cl = len(forget) // 20
    perm = np.random.RandomState(SPLIT_SEED).permutation(n_cl).tolist()
    disc = sorted(perm[:N_DISC])
    idxs = [i for i in range(len(forget)) if i // 20 in set(disc)]
    recs = [forget[i] for i in idxs]
    sup = precompute_support(ref, tok, forget, device)
    d_a01 = displacement_stats(ref, tok, recs, idxs, device, TAU_ASU, sup=sup)
    med_a01 = float(np.median(d_a01))
    grid = {}
    for tau in CALIB_GRID:
        d = displacement_stats(ref, tok, recs, idxs, device, tau)
        grid[str(tau)] = {"median": float(np.median(d)), "ratio_to_a01": float(np.median(d) / med_a01),
                          "ks_to_a01": ks_distance(d, d_a01)}
    lo, hi, best = min(CALIB_GRID), max(CALIB_GRID), None
    for _ in range(18):                                   # 对 tau' 做二分（对数刻度）
        mid = float(np.sqrt(lo * hi))
        d = displacement_stats(ref, tok, recs, idxs, device, mid)
        ratio = float(np.median(d) / med_a01)
        if DISP_BAND[0] <= ratio <= DISP_BAND[1] and best is None:
            best = {"tau_prime": mid, "median": float(np.median(d)), "ratio_to_a01": ratio,
                    "ks_to_a01": ks_distance(d, d_a01)}
        if ratio < DISP_BAND[0]:
            lo = mid
        else:
            hi = mid
    if best is None:
        d = displacement_stats(ref, tok, recs, idxs, device, mid)
        best = {"tau_prime": mid, "median": float(np.median(d)), "ratio_to_a01": float(np.median(d) / med_a01),
                "ks_to_a01": ks_distance(d, d_a01), "band_reached": False}
    res = {"claim_level": False, "purpose": "C7 等位移标定（README §3.1）",
           "discovery_clusters": disc, "n_records": len(recs), "tau_asu": TAU_ASU, "k": K_SUPPORT,
           "a01": {"displacement_median": med_a01, "n_positions": int(len(d_a01))},
           "c7": best, "band": DISP_BAND, "grid": grid,
           "note": "位移定义 d_a(t)=KL(q^a_t||q^0_t)；discovery 上取 median_t。"}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_json(res, out / "calibration.json")
    print(json.dumps({"a01_median": med_a01, "c7": best}, indent=2), flush=True)
    return 0


# --------------------------------------------------------------------------- 训练
def train(args, tok, forget, retain, holdout):
    device = args.device
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    calib = json.loads(Path(args.calibration).read_text()) if args.calibration else None
    if args.arm == "c7" and calib is None:
        raise SystemExit("arm c7 需要 --calibration（先跑 --calibrate）")
    if args.arm == "c7":
        tau = calib["c7"]["tau_prime"]
    else:
        tau = TAU_ASU if args.arm in ("asu", "a01") else None
    use_teacher = args.arm != "proxy"          # proxy：只在 retain 上继续微调，无教师、无遗忘损失
    use_mix = args.arm in ("a04", "c8", "c2", "c4")   # 教师侧用 post-softmax 凸混合（probe_a04.MixContext）
    lams = None
    if args.arm in ("a04", "c1", "c2", "c4"):
        lams = args.lam if args.lam is not None else calib["lam_star"]
    elif args.arm == "c8":
        lams = json.loads(Path(args.c8_calibration).read_text())["c8"]["lams"]

    from transformers import AutoModelForCausalLM
    student = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(device).eval()
    ref = load_teacher(device) if use_teacher else None
    sup = precompute_support(ref, tok, forget, device) if args.arm == "a01" else None
    c1, c1_unreachable = (precompute_c1(ref, tok, forget, device, lams, args.u_mode)
                          if args.arm == "c1" else (None, 0))
    ridx = record_index(forget)
    rng_order = random.Random(args.seed)                    # 与 make_order 完全同构的 retain 顺序（C4 取另一批）
    f_order, r_order = list(range(len(forget))), list(range(len(retain)))
    rng_order.shuffle(f_order)
    rng_order.shuffle(r_order)

    before_path = out.parent / "base_eval.json"
    if before_path.exists():
        before = json.loads(before_path.read_text())
    else:
        before = {"forget": eval_nll(student, tok, forget, device),
                  "retain": eval_nll(student, tok, retain, device),
                  "holdout": eval_nll(student, tok, holdout, device)}
        save_json(before, before_path)
    order, steps_per_epoch, total_steps = make_order(args.seed, forget, retain)
    if args.steps_override is not None:
        order, total_steps = order[:args.steps_override], len(order)

    student.train()
    opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history, teacher_forwards = [], 0
    for step, micro in enumerate(order):
        opt.zero_grad(set_to_none=True)
        parts, total = {}, 0.0
        for a_idx, (fb, rb) in enumerate(micro):
            rb_b = make_batch(tok, rb, device)
            lr_ = retain_nll(student, rb_b)
            if use_teacher:
                if args.arm == "c4":                            # matched-retain：同一算子施加在 retain 上
                    m_idx = step * GRAD_ACCUM + a_idx
                    base2 = (m_idx + GRAD_ACCUM) * BATCH_SIZE
                    src = [retain[r_order[(base2 + i) % len(r_order)]] for i in range(BATCH_SIZE)]
                else:
                    src = fb
                sb = make_batch(tok, src, device)
                stu = student(input_ids=sb["input_ids"], attention_mask=sb["attention_mask"]).logits
                if args.arm == "c1":                            # 等位移噪声目标（ε 离线缓存）
                    tl = teacher_logits(ref, sb, None)
                    teacher_forwards += 1
                    lp0 = F.log_softmax(tl[:, :-1].float(), -1)
                    eps_f, sup_f = build_noise_params(c1, [ridx[id(r)] for r in src], sb, device)
                    q0 = lp0.exp()
                    u = torch.zeros_like(q0).scatter_(-1, sup_f, 1.0 / K_NOISE)
                    qt = (1 - eps_f.unsqueeze(-1)) * q0 + eps_f.unsqueeze(-1) * u
                    lf = forget_loss_lp(stu, qt.clamp_min(1e-30).log(), sb["labels"])
                else:
                    if use_mix:
                        mode = "shuffled" if args.arm == "c2" else args.u_mode
                        seed = args.seed * 1000003 + step * 1009 + a_idx
                        with torch.no_grad(), MixContext(ref, lams, sb["attention_mask"], mode, seed=seed):
                            tl = ref(input_ids=sb["input_ids"], attention_mask=sb["attention_mask"]).logits
                    else:
                        tl = teacher_logits(ref, sb, tau)
                    teacher_forwards += 1
                    support = build_support_mask(sup, [ridx[id(r)] for r in src], sb, tl.shape[-1], device) if sup else None
                    lf = forget_loss(stu, tl, sb["labels"], support)
                loss = (lf + lr_) / GRAD_ACCUM
                fval = float(lf.detach())
            else:
                loss = lr_ / GRAD_ACCUM
                fval = 0.0
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}: {loss}")
            loss.backward()
            total += float(loss.detach())
            parts["forget"] = parts.get("forget", 0.0) + fval / GRAD_ACCUM
            parts["retain"] = parts.get("retain", 0.0) + float(lr_.detach()) / GRAD_ACCUM
        gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), GRAD_CLIP)
        if not torch.isfinite(gnorm):
            raise FloatingPointError(f"non-finite gradient at step {step}")
        opt.step()
        if step % 25 == 0 or step == total_steps - 1:
            history.append({"step": step, "loss": total, "grad_norm": float(gnorm), **parts})
            print(f"[{args.arm} seed={args.seed}] step {step:3d}/{total_steps} "
                  f"grad={float(gnorm):.4f} forget={parts['forget']:.4f} retain={parts['retain']:.4f}", flush=True)

    student.eval()
    after = {"forget": eval_nll(student, tok, forget, device),
             "retain": eval_nll(student, tok, retain, device),
             "holdout": eval_nll(student, tok, holdout, device)}
    ckpt = out / "checkpoint"
    student.save_pretrained(ckpt, safe_serialization=True)
    tok.save_pretrained(ckpt)
    cfg = {"arm": args.arm, "seed": args.seed, "tau": tau, "k": K_SUPPORT if args.arm == "a01" else None,
           "lams": lams, "u_mode": (("shuffled" if args.arm == "c2" else args.u_mode) if use_mix else None),
           "c1_unreachable_positions": c1_unreachable,
           "c4_note": "forget 槽用另一批 retain 记录（matched-retain），token 预算与其余臂相同" if args.arm == "c4" else None,
           "epochs": EPOCHS, "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM, "lr": LR,
           "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP, "dtype": "float32",
           "optimizer_steps": total_steps, "steps_per_epoch": steps_per_epoch,
           "loss_normalisation": "per-sequence mean over S_f, then batch mean (ASU.py)",
           "teacher_forward_per_micro_step": 1, "support_precompute": sup is not None,
           "calibration": args.calibration, "steps_override": args.steps_override}
    save_json(cfg, out / "resolved_config.json")
    result = {"arm": args.arm, "seed": args.seed, "status": "COMPLETED", "claim_level": False,
              "before": before, "after": after,
              "delta": {k: after[k] - before[k] for k in ("forget", "retain", "holdout")},
              "teacher_forwards_in_loop": teacher_forwards, "checkpoint": str(ckpt),
              "elapsed_sec": round(time.time() - started, 2)}
    save_json(result, out / "result.json")
    print(f"[{args.arm} seed={args.seed}] DONE dF={result['delta']['forget']:+.4f} "
          f"dR={result['delta']['retain']:+.4f} dH={result['delta']['holdout']:+.4f} "
          f"elapsed={result['elapsed_sec']}s", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--arm", choices=["asu", "a01", "c7", "proxy", "a04", "c8", "c1", "c2", "c4"])
    ap.add_argument("--lam", type=float, default=None, help="A04 的 λ*（缺省取 --calibration 里的 lam_star）")
    ap.add_argument("--u-mode", choices=["uniform", "marginal"], default="uniform")
    ap.add_argument("--c8-calibration", default=None, help="probe_a04.py --calibrate-c8 的产物")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps-override", type=int, default=None, help="smoke only")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    forget = load_jsonl(FORGET)
    if args.calibrate:
        return calibrate(args, tok, forget)
    retain, holdout = load_jsonl(RETAIN), load_jsonl(HOLDOUT)
    return train(args, tok, forget, retain, holdout)


if __name__ == "__main__":
    sys.exit(main())
