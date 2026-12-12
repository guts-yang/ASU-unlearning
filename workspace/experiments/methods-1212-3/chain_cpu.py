"""CPU synthetic chain for batch 1212-3 (wiring only; NOT forgetting evidence).

A tiny HF Llama memorises synthetic (subject, relation) -> 3 answer tokens + EOS facts.  The chain then
  1. builds a frozen teacher from theta_0 (global ASU temperature, an edge-class variant, or an output-temperature null),
  2. computes the pre-registered gate (displacement D_med >= D_MIN, else DIAGNOSTIC_KILL with 0 steps and no checkpoint),
  3. trains the student with  lambda_F * KL(T || p_S) on forget answers + beta * NLL on retain answers.
It exercises the SAME patched attention (`edgeattn.EdgeTemperature`) and readout code used on the real 1B model.
"""
from __future__ import annotations

import copy
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

import edgeattn
import teachers

V, PAD, BOS, EOS, SEP = 48, 0, 1, 2, 3
SUBJ0, N_SUBJ, REL0, N_REL, ANS0, N_ANS = 4, 16, 20, 4, 24, 24
D_MIN = 0.01  # nats; pre-registered gate floor (same value as ATLAS D_MIN)


def make_model(seed: int = 0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=32, pad_token_id=PAD, bos_token_id=BOS,
                      eos_token_id=EOS, attn_implementation="eager", tie_word_embeddings=False)
    return LlamaForCausalLM(cfg).float().eval()


def make_facts(seed: int = 0):
    rng = np.random.RandomState(seed)
    table = rng.randint(0, N_ANS, size=(N_SUBJ, N_REL, 3))
    seqs, labels, subj = [], [], []
    for s in range(N_SUBJ):
        for r in range(N_REL):
            prompt = [BOS, SUBJ0 + s, REL0 + r, SEP]
            ans = [ANS0 + int(t) for t in table[s, r]] + [EOS]
            seqs.append(prompt + ans)
            labels.append([-100] * 4 + ans)
            subj.append(s)
    return torch.tensor(seqs), torch.tensor(labels), np.array(subj)


def split(ids, lab, subj, n_forget_subj: int = 8):
    f = subj < n_forget_subj
    return (ids[f], lab[f], subj[f]), (ids[~f], lab[~f], subj[~f])


def answer_start(lab: torch.Tensor) -> torch.Tensor:
    return (lab != -100).float().argmax(-1)


def teacher_logits(model, ids, lab, kind: str, tau: float, layers=None, row_keep=None):
    a = answer_start(lab)
    T = ids.shape[1]
    inv = edgeattn.inv_scale(kind, a, T, tau, row_keep)
    with torch.no_grad(), edgeattn.EdgeTemperature(model, inv, layers):
        return model(input_ids=ids).logits.float()


def _pos(logits, lab):
    m = lab[:, 1:] != -100
    return logits[:, :-1][m], lab[:, 1:][m], m


def memorise(model, ids, lab, steps: int = 400, lr: float = 3e-3):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        z = model(input_ids=ids).logits
        zz, g, _ = _pos(z, lab)
        loss = F.cross_entropy(zz, g)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        zz, g, _ = _pos(model(input_ids=ids).logits, lab)
    return float((zz.argmax(-1) == g).float().mean())


def nll(model, ids, lab) -> float:
    with torch.no_grad():
        zz, g, _ = _pos(model(input_ids=ids).logits, lab)
        return float(F.cross_entropy(zz, g))


def disp_median(model, ids, lab, subj, kind, tau, layers=None) -> float:
    z0 = model(input_ids=ids).logits.float()
    zt = teacher_logits(model, ids, lab, kind, tau, layers)
    z0p, g, m = _pos(z0, lab)
    ztp, _, _ = _pos(zt, lab)
    D = teachers.kl_rows(ztp, z0p).detach().cpu().numpy()
    cl = np.repeat(subj, m.sum(-1).numpy())
    return float(np.mean([np.median(D[cl == c]) for c in sorted(set(cl.tolist()))]))


def run_chain(kind: str = "all", tau: float = 3.0, steps: int = 40, lr: float = 1e-3, lam_f: float = 1.0,
              beta: float = 1.0, seed: int = 0, pretrain_steps: int = 400, otn: bool = False, layers=None) -> Dict:
    ids, lab, subj = make_facts(seed)
    (fi, fl, fs), (ri, rl, rs) = split(ids, lab, subj)
    teacher = make_model(seed)
    acc = memorise(teacher, ids, lab, pretrain_steps)
    out: Dict = {"pretrain_acc": acc, "kind": kind, "tau": tau}
    d = disp_median(teacher, fi, fl, fs, kind, tau, layers)
    out["D_med"] = d
    if d < D_MIN:
        out.update(gate="DIAGNOSTIC_KILL", steps=0, checkpoint=None,
                   reason=f"median D {d:.5f} < D_MIN {D_MIN}")
        return out
    out["gate"] = "PROCEED"
    # teacher target (stop-grad), cached once
    zt = teacher_logits(teacher, fi, fl, kind, tau, layers)
    z0 = teacher(input_ids=fi).logits.float().detach()
    tz, gold, m = _pos(zt, fl)
    if otn:
        z0p, _, _ = _pos(z0, fl)
        s = teachers.output_temperature_for_entropy(z0p, teachers.entropy_rows(tz))
        tz = z0p / s[:, None]
    tlp = F.log_softmax(tz, -1)

    student = copy.deepcopy(teacher).train()
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    out["forget_nll_before"], out["retain_nll_before"] = nll(teacher, fi, fl), nll(teacher, ri, rl)

    def forget_loss():
        sz, _, _ = _pos(student(input_ids=fi).logits, fl)
        return F.kl_div(F.log_softmax(sz, -1), tlp, reduction="none", log_target=True).sum(-1).mean()

    def retain_loss():
        sz, g, _ = _pos(student(input_ids=ri).logits, rl)
        return F.cross_entropy(sz, g)

    lf0 = forget_loss()
    gf = torch.autograd.grad(lf0, [p for p in student.parameters() if p.requires_grad], retain_graph=False)
    out["method_only_grad_norm"] = float(torch.sqrt(sum((g ** 2).sum() for g in gf)))
    out["forget_kl_step0"] = float(lf0)
    for _ in range(steps):
        loss = lam_f * forget_loss() + beta * retain_loss()
        opt.zero_grad(); loss.backward(); opt.step()
    student.eval()
    out["steps"] = steps
    out["forget_nll_after"], out["retain_nll_after"] = nll(student, fi, fl), nll(student, ri, rl)
    out["dF"] = out["forget_nll_after"] - out["forget_nll_before"]
    out["dR"] = out["retain_nll_after"] - out["retain_nll_before"]
    out["forget_kl_final"] = float(forget_loss())
    return out
