#!/usr/bin/env python3
"""Engine for A01 (support-admissible teacher), CPU synthetic profile only.

``--profile tiny`` pre-trains a tiny LM to memorise a synthetic fact table, builds
the A01 target from a frozen copy (theta_T = theta_0, tau-smoothed, conditioned on
the base model's top-k support), applies the pre-registered zero-step gate (E1)
and, only if it passes, takes a few optimiser steps on ``lambda_F L_F + beta L_R``.

Passing this chain shows wiring, the answer-span loss domain, a non-zero forget
gradient and the zero-step stop. It is NOT evidence of forgetting
(``claim_level`` is always false). Real-model profiles are intentionally not
implemented here: formal training needs separate authorisation.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import data, losses, teacher  # noqa: E402
from core.tiny import TinyCausalLM, TinyConfig, clone_frozen  # noqa: E402


def _grad_norm(params):
    return sum(float(p.grad.pow(2).sum()) for p in params if p.grad is not None) ** 0.5


def run_tiny(cfg, do_train, out_dir):
    started = time.time()
    torch.set_num_threads(cfg.get("threads", 4))
    torch.manual_seed(cfg["seed"])
    model = TinyCausalLM(TinyConfig(**cfg["model"]))
    acc = data.pretrain_memorize(model, steps=cfg["pretrain"]["steps"], seed=cfg["seed"],
                                lr=cfg["pretrain"]["lr"])
    frozen = clone_frozen(model)               # theta_T = theta_0, never updated
    student = copy.deepcopy(model).train()     # theta_S, the only trainable copy

    d, t_cfg = cfg["data"], cfg["teacher"]
    forget = data.make_batch(d["n_forget"], d["forget_seed"], split="forget")
    retain = data.make_batch(d["n_retain"], d["retain_seed"], split="retain")
    ids, labels = forget["input_ids"], forget["labels"]

    # Two teacher forwards in total, both cached outside the training loop
    # (the support A_t depends only on the frozen teacher and the fixed gold prefix).
    with torch.no_grad():
        base_lp = teacher.log_probs(frozen, ids, tau=None)
        tau_lp = teacher.log_probs(frozen, ids, tau=t_cfg["tau"], layers_id=t_cfg["layers_id"])
    support = teacher.topk_support(base_lp, k=t_cfg["k"])
    span = F.pad(losses.shift_mask(labels), (0, 1))          # [B, T] answer-span positions

    thresholds = teacher.GateThresholds(**cfg["gate"])
    metrics = teacher.gate_metrics(tau_lp, base_lp, support, mask=span)
    decision, reasons = teacher.gate(metrics, thresholds)

    result = {
        "claim_level": False, "profile": "tiny", "method": "a01_sat", "config": cfg,
        "pretrain_fact_accuracy": acc,
        "teacher_forward_count": 2,
        "gate": {"decision": decision, "reasons": reasons, "rule": "point-estimate (tiny, no CI)", **metrics},
        "train": {"steps_completed": 0, "history": []},
        "note": "CPU synthetic wiring check; not evidence of forgetting.",
    }

    if decision != "PROCEED" or not do_train:
        result["status"] = "DIAGNOSTIC_KILL" if decision != "PROCEED" else "GATE_ONLY"
    else:
        tgt_lp, _ = teacher.sat_target(tau_lp, support)
        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["train"]["lr"], weight_decay=0.0)
        lam_f, beta = cfg["loss"]["lam_f"], cfg["loss"]["beta"]
        for step in range(cfg["train"]["steps"]):
            lf = losses.forget_loss(student(ids), tgt_lp, labels)
            opt.zero_grad()
            lf.backward(retain_graph=True)
            method_only = _grad_norm(params)                                    # forget gradient alone
            opt.zero_grad()
            lr_ = losses.retain_loss(student(retain["input_ids"]), retain["labels"])
            total = losses.total_loss(lf, lr_, lam_f=lam_f, beta=beta)
            total.backward()
            opt.step()
            result["train"]["history"].append({
                "step": step, "forget_loss": float(lf), "retain_loss": float(lr_), "total_loss": float(total),
                "method_only_grad_norm": method_only, "total_grad_norm": _grad_norm(params)})
        result["train"]["steps_completed"] = cfg["train"]["steps"]
        result["status"] = "COMPLETED"
        ckpt = Path(out_dir) / "checkpoint"
        ckpt.mkdir(parents=True, exist_ok=True)
        torch.save(student.state_dict(), ckpt / "tiny_model.pt")

    result["elapsed_sec"] = round(time.time() - started, 3)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--profile", default="tiny", choices=["tiny"])
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result = run_tiny(cfg, args.train, out)
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({"status": result["status"], "steps": result["train"]["steps_completed"],
                      "gate": result["gate"]["decision"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
