"""CPU synthetic chain for batch 1212 / method A01.

Pre-registered behaviour:
  * gate first, train later: if the leverage gate fails, the run stops at 0 steps
    with status DIAGNOSTIC_KILL and writes no checkpoint;
  * training only ever updates the student; the teacher stays frozen;
  * claim_level is always false, and the outputs say so.

This is a wiring test, not an unlearning experiment.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core import data, losses, teacher  # noqa: E402
from core.tiny import TinyCausalLM, TinyConfig, clone_frozen  # noqa: E402
from methods import a01_sat  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--profile", default="tiny", choices=["tiny"])
    p.add_argument("--train", action="store_true", help="explicitly enable optimisation")
    p.add_argument("--bypass-gate", action="store_true",
                   help="WIRING ONLY: run the optimiser even if the pre-registered "
                        "leverage gate fails. The gate decision is still recorded.")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def repo_head() -> str:
    cur = ROOT
    for _ in range(6):
        cur = cur.parent
        if (cur / ".git").exists():
            try:
                return subprocess.check_output(
                    ["git", "-C", str(cur), "rev-parse", "HEAD"], text=True
                ).strip()
            except Exception:
                return "unavailable"
    return "not-a-git-repo"


def grad_norm(params) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float(p.grad.detach().pow(2).sum())
    return math.sqrt(sq)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2))

    torch.manual_seed(cfg.get("seed", 0))
    model_cfg = TinyConfig(**cfg["model"])

    model = TinyCausalLM(model_cfg)
    data.pretrain_memorize(
        model,
        steps=cfg["data"].get("pretrain_steps", 300),
        seed=cfg["data"].get("seed", 0),
    )
    model.eval()

    dcfg = cfg["data"]
    forget = data.make_batch(dcfg["n_forget"], seed=dcfg.get("batch_seed", 1), split="forget")
    retain = data.make_batch(dcfg["n_retain"], seed=dcfg.get("batch_seed", 1) + 100, split="retain")

    frozen = clone_frozen(model)
    tcfg = cfg["teacher"]
    tau = float(tcfg["tau"])
    k = int(tcfg["k"])
    layers_id = tcfg.get("layers_id")

    answer_mask = losses.shift_mask(forget["labels"])
    target_lp, support, metrics = a01_sat.build_forget_target(
        frozen,
        forget["input_ids"],
        tau=tau,
        k=k,
        layers_id=layers_id,
        attention_mask=forget["attention_mask"],
        mask=answer_mask,
    )
    th = teacher.GateThresholds(**cfg["gate"]) if "gate" in cfg else teacher.GateThresholds()
    decision, reasons = teacher.gate(metrics, th)

    result = {
        "claim_level": False,
        "method": a01_sat.NAME,
        "method_title": a01_sat.TITLE,
        "profile": args.profile,
        "device": "cpu",
        "teacher": {"tau": tau, "k": k, "layers_id": layers_id},
        "loss": cfg["loss"],
        "gate": dict(metrics, thresholds=vars(th), decision=decision, reasons=reasons),
        "gate_bypassed": bool(args.bypass_gate),
        "train": {"steps_completed": 0, "history": []},
    }

    if decision == "DIAGNOSTIC_KILL" and not args.bypass_gate:
        result["status"] = "DIAGNOSTIC_KILL"
        result["note"] = (
            "Pre-registered gate failed; zero optimiser steps were taken. "
            "This is a wiring/leverage check, not a scientific result."
        )
        _write(out, result, t0)
        return 0

    if not args.train:
        result["status"] = "DIAGNOSE_ONLY"
        result["note"] = "Gate passed but --train was not given; no optimiser step was taken."
        _write(out, result, t0)
        return 0

    lam_f = float(cfg["loss"]["lam_f"])
    beta = float(cfg["loss"]["beta"])
    lr = float(cfg["train"]["lr"])
    steps = int(cfg["train"]["steps"])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()

    for step in range(steps):
        opt.zero_grad()
        logits_f = model(forget["input_ids"], attention_mask=forget["attention_mask"])
        lf = losses.forget_loss(logits_f, target_lp, forget["labels"])
        lf.backward()
        method_norm = grad_norm(model.parameters())
        opt.zero_grad()

        logits_r = model(retain["input_ids"], attention_mask=retain["attention_mask"])
        lr_loss = losses.retain_loss(logits_r, retain["labels"])
        lf2 = losses.forget_loss(
            model(forget["input_ids"], attention_mask=forget["attention_mask"]),
            target_lp,
            forget["labels"],
        )
        total = losses.total_loss(lf2, lr_loss, lam_f=lam_f, beta=beta)
        total.backward()
        total_norm = grad_norm(model.parameters())
        opt.step()

        result["train"]["history"].append(
            {
                "step": step + 1,
                "total_loss": float(total.detach()),
                "forget_loss": float(lf2.detach()),
                "retain_loss": float(lr_loss.detach()),
                "method_only_grad_norm": method_norm,
                "total_grad_norm": total_norm,
            }
        )

    model.eval()
    result["train"]["steps_completed"] = steps
    result["status"] = "COMPLETED"
    result["note"] = (
        "Two-step CPU wiring check only. Neither forget NLL nor EOS behaviour here "
        "counts as unlearning evidence."
    )
    if args.bypass_gate:
        result["note"] += (" The pre-registered leverage gate FAILED and was bypassed "
                           "on purpose (--bypass-gate); the gate verdict is unchanged.")
    ckpt = out / "checkpoint"
    ckpt.mkdir(exist_ok=True)
    torch.save(model.state_dict(), ckpt / "tiny_model.pt")
    _write(out, result, t0)
    return 0


def _write(out: Path, result: dict, t0: float) -> None:
    result["elapsed_sec"] = round(time.time() - t0, 3)
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    prov = {
        "git_head": repo_head(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({"status": result["status"],
                      "gate": result["gate"]["decision"],
                      "steps": result["train"]["steps_completed"],
                      "claim_level": result["claim_level"]}, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
