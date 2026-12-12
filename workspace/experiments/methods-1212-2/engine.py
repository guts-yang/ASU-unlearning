#!/usr/bin/env python3
"""Engine for B01 (GMD) / B03 (VAT) and the ASU controls, CPU synthetic profile only.

``--profile tiny`` pre-trains a tiny LM to memorise a synthetic fact table under
three prompt views, builds the method's target from a frozen copy (theta_T =
theta_0, tau-smoothed), applies the pre-registered zero-step gate and, only if it
passes, takes a few optimiser steps on ``lambda_F L_F + beta L_R``.

Passing this chain shows wiring, the answer-span loss domain, a non-zero forget
gradient and the zero-step stop. It is NOT evidence of forgetting
(``claim_level`` is always false). Real-model profiles are intentionally not
implemented here: formal training needs separate authorisation (RUN_LOG: BLOCKED);
the real-model pure-forward / first-order diagnostics live in ``probe.py``.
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

from core import data, losses, targets  # noqa: E402
from core.tiny import TinyCausalLM, TinyConfig, clone_frozen  # noqa: E402

METHODS = ("asu", "asu_mv", "gmd", "vat")


def _grad_norm(params):
    return sum(float(p.grad.pow(2).sum()) for p in params if p.grad is not None) ** 0.5


def _gold_full(ids):
    """Gold token for the position predicting ids[:, t+1]; last column is a dummy index."""
    return F.pad(ids[:, 1:], (0, 1))


def run_tiny(cfg, do_train, out_dir):
    started = time.time()
    method = cfg["method"]
    assert method in METHODS, method
    torch.set_num_threads(cfg.get("threads", 4))
    torch.manual_seed(cfg["seed"])
    model = TinyCausalLM(TinyConfig(**cfg["model"]))
    acc = data.pretrain_memorize(model, steps=cfg["pretrain"]["steps"], seed=cfg["seed"], lr=cfg["pretrain"]["lr"])
    frozen = clone_frozen(model)               # theta_T = theta_0, never updated
    student = copy.deepcopy(model).train()     # theta_S, the only trainable copy

    d, t_cfg = cfg["data"], cfg["teacher"]
    items = data.make_batch(d["n_forget"], d["forget_seed"], split="forget")["items"]
    n_views = data.N_VIEWS if method in ("vat", "asu_mv") else 1
    views = [data.encode_items(items, v) for v in range(data.N_VIEWS)]
    retain = data.make_batch(d["n_retain"], d["retain_seed"], split="retain")

    base_lp, tau_lp = [], []
    with torch.no_grad():
        for v in views:
            b_lp = F.log_softmax(frozen(v["input_ids"]), -1)
            t_lp = F.log_softmax(frozen(v["input_ids"], attention_temp=t_cfg["tau"], layers_id=t_cfg["layers_id"]), -1)
            base_lp.append(b_lp)
            tau_lp.append(t_lp)

    mask = losses.shift_mask(views[0]["labels"])
    gold = _gold_full(views[0]["input_ids"])[:, :-1][mask]
    sel = lambda x: x[:, :-1][mask]                                             # noqa: E731
    thresholds = targets.GateThresholds(**cfg["gate"])

    if method == "gmd":
        metrics = targets.gmd_metrics(sel(tau_lp[0]), sel(base_lp[0]), gold)
        decision, reasons = targets.gate_gmd(metrics, thresholds)
    elif method == "vat":
        metrics = targets.vat_metrics([{"tau": sel(tau_lp[v]), "base": sel(base_lp[v])} for v in range(data.N_VIEWS)], gold)
        decision, reasons = targets.gate_vat(metrics, thresholds)
    else:  # controls: only the displacement floor (no leverage -> no gradient worth taking)
        disp = targets.displacement(sel(tau_lp[0]), sel(base_lp[0]))
        metrics = {"n_positions": int(gold.numel()), "displacement_median": float(disp.median())}
        ok = metrics["displacement_median"] >= thresholds.d_min
        decision, reasons = ("PROCEED", []) if ok else (
            "DIAGNOSTIC_KILL", [f"median d {metrics['displacement_median']:.4g} < {thresholds.d_min} nats"])

    result = {
        "claim_level": False, "profile": "tiny", "method": method, "config": cfg,
        "pretrain_fact_accuracy": acc,
        "gate": {"decision": decision, "reasons": reasons, "rule": "point-estimate (tiny, no CI)", **metrics},
        "train": {"steps_completed": 0, "history": []},
        "note": "CPU synthetic wiring check; not evidence of forgetting.",
    }

    if decision != "PROCEED" or not do_train:
        result["status"] = "DIAGNOSTIC_KILL" if decision != "PROCEED" else "GATE_ONLY"
    else:
        gold_f = [_gold_full(v["input_ids"]) for v in views]

        def target_for(v):
            if method == "asu" or method == "asu_mv":
                return tau_lp[v]
            if method == "gmd":
                return targets.gmd_target(tau_lp[v], base_lp[v], gold_f[v])
            return targets.view_average(tau_lp, "geo")                         # vat: shared target

        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["train"]["lr"], weight_decay=0.0)
        lam_f, beta = cfg["loss"]["lam_f"], cfg["loss"]["beta"]
        for step in range(cfg["train"]["steps"]):
            lf = sum(losses.forget_loss(student(views[v]["input_ids"]), target_for(v), views[v]["labels"])
                     for v in range(n_views)) / n_views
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
