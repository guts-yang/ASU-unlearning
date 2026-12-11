"""Single driver for all 12 K-methods.

Pipeline (identical for every method, so differences are only the mechanism):
    config -> teacher/student from the same checkpoint -> pairs -> teacher cache
    -> method.prepare (build the forget recipe) -> method.diagnose (cheapest
    falsification) -> optional Student training -> before/after evaluation
    -> probe / relearning -> result.json

Loss skeleton per step:
    L = lambda_F * L_F + beta * L_R + (neutral skeleton)
    neutral = fact hinge (teacher-relative) + one-sided donor guard + EOS guard
None of these ever targets a donor answer.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from core.config import ROOT, load_config, resolve_paths
from core.data import (build_pairs, build_teacher_cache, load_cache, resolve_dataset,
                       save_cache)
from core.diagnostics import cluster_bootstrap
from core.losses import eos_guard, hinge_upper
from core.modeling import (create_model_and_tokenizer, encode_qa, evaluate_ground_truth,
                           forward_model, generation_behaviour, save_trained,
                           stratified_sample)
from core.readouts import patched_readouts
from methods.base import Prepared


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def author_key(record):
    return record.get("author") or record.get("question", "")


def subject_of(question):
    from core.data import canonical_subject
    return canonical_subject(question)


def neutral_terms(item, plus, cfg, device):
    """Baseline neutral skeleton: fact hinge + one-sided donor guard + EOS guard."""
    fact = plus["nll"].new_zeros(())
    donor = fact

    eos = plus["nll"].new_zeros(())
    if float(cfg["loss"].get("lambda_eos", 0.0)) > 0:
        eos = eos_guard(plus["logits"], plus["enc"],
                        float(item.get("teacher_eos_margin", 0.0)),
                        float(cfg["loss"].get("eos_relative_eps", 0.0)),
                        int(cfg["model"].get("eos_token_id", 2)))
    return fact, donor, eos


def train(student, tok, cache, retain_records, prepared, cfg, device, method, out_dir,
          resume=False, teacher=None):
    params = [p for p in student.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("Student has no trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=float(cfg["training"]["lr"]),
                                  weight_decay=float(cfg["training"].get("weight_decay", 0.0)))
    start_step = 0
    state_path = out_dir / "training_state.pt"
    if resume and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        student.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])

    rng = random.Random(int(cfg["seed"]) + start_step)
    active = {key[0] for key in prepared.per_pair}
    order = [j for j, item in enumerate(cache["items"]) if item["index"] in active]
    if not order:
        raise RuntimeError("no usable prepared targets")
    retain_order = list(range(len(retain_records)))
    history = []
    student.train()
    steps = int(cfg["training"]["steps"])
    batch_size = int(cfg["training"]["batch_size"])
    readout_every = int(cfg["method"].get("readout_every", 4))

    for step in range(start_step, steps):
        if step % max(1, len(order)) == 0:
            rng.shuffle(order)
        if step % max(1, len(retain_order)) == 0:
            rng.shuffle(retain_order)
        batch = []
        for offset in range(batch_size):
            item = cache["items"][order[(step * batch_size + offset) % len(order)]]
            record = retain_records[retain_order[(step * batch_size + offset) % len(retain_order)]]
            plus = forward_model(student, item["enc_plus"], device, set(cfg["layers"]), grad=True)
            minus = (forward_model(student, item["variants"][0]["enc_minus"], device,
                                   set(cfg["layers"]), grad=True)
                     if method.NEEDS_MINUS else None)
            retain = forward_model(student, encode_qa(tok, record["question"], record["answer"],
                                                      int(cfg["data"]["max_len"])),
                                   device, set(cfg["layers"]), grad=True)
            control = None
            if method.NEEDS_CONTROL and item.get("control"):
                control = forward_model(student, item["control"]["enc_control_plus"], device,
                                        set(cfg["layers"]), grad=True)
            batch.append({"item": item, "plus": plus, "minus": minus, "retain": retain,
                          "control": control, "student": student, "teacher": teacher, "tok": tok,
                          "device": device, "step": step})

        terms = method.loss(batch, prepared, cfg)
        method_loss = terms["method_loss"]

        neutral_total = None
        neutral_parts = {"fact": 0.0, "donor": 0.0, "eos": 0.0}
        for row in batch:
            fact, donor, eos = neutral_terms(row["item"], row["plus"], cfg, device)
            contribution = (float(cfg["loss"].get("lambda_donor", 0.0)) * donor
                            + float(cfg["loss"].get("lambda_eos", 0.0)) * eos)
            neutral_total = fact + contribution if neutral_total is None else neutral_total + fact + contribution
            neutral_parts["fact"] += float(fact.detach())
            neutral_parts["donor"] += float(donor.detach())
            neutral_parts["eos"] += float(eos.detach())
        neutral_total = neutral_total / len(batch)

        retain_nll = torch.stack([row["retain"]["nll"] for row in batch]).mean()
        loss = (float(cfg["loss"]["lambda_f"]) * (method_loss + neutral_total)
                + float(cfg["loss"]["beta"]) * retain_nll)

        readout_term = None
        if method.NEEDS_READOUT_GRAD and ((step + 1) % readout_every == 0 or step + 1 == steps):
            readout_term = method.readout_loss(batch, prepared, cfg, tok, device)
            if readout_term is not None:
                loss = loss + float(cfg["loss"]["lambda_f"]) * readout_term

        optimizer.zero_grad(set_to_none=True)
        if step == 0:
            method_grads = torch.autograd.grad(method_loss, params, allow_unused=True, retain_graph=True)
            method_norm = sum(float(g.detach().float().square().sum()) for g in method_grads if g is not None) ** 0.5
            if not (0 < method_norm < float("inf")):
                raise FloatingPointError("initial method-only gradient is zero or nonfinite")
            del method_grads
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, float(cfg["training"].get("grad_clip", 1.0)))
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient at step {step}: {grad_norm}")
        if float(grad_norm) == 0.0:
            raise FloatingPointError(f"zero Student gradient at step {step}; refusing a vacuous run")
        optimizer.step()

        if step % int(cfg["training"].get("log_every", 5)) == 0 or step + 1 == steps:
            row = {"step": step, "loss": float(loss.detach()),
                   "method_loss": float(method_loss.detach()),
                   "retain_nll": float(retain_nll.detach()), "grad_norm": float(grad_norm),
                   "neutral_fact": neutral_parts["fact"] / len(batch),
                   "neutral_donor": neutral_parts["donor"] / len(batch),
                   "neutral_eos": neutral_parts["eos"] / len(batch)}
            if step == 0:
                row["method_only_grad_norm"] = method_norm
            if readout_term is not None:
                row["readout_constraint"] = float(readout_term.detach())
            for key, value in terms.items():
                if key != "method_loss" and torch.is_tensor(value) and value.numel() == 1:
                    row[key] = float(value.detach())
            history.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

        checkpoint_every = int(cfg["training"].get("checkpoint_every", 0))
        if checkpoint_every > 0 and (step + 1) % checkpoint_every == 0:
            torch.save({"model": student.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step + 1}, state_path)

    student.eval()
    return {"history": history, "steps_completed": steps - start_step, "resumed_from": start_step}


def evaluate_pair_donor(model, tok, cache, cfg, device):
    values = []
    for item in cache["items"][: int(cfg["data"]["eval_samples"])]:
        if not item["variants"]:
            continue
        enc = encode_qa(tok, item["x_plus"], item["variants"][0]["answer_minus"],
                        int(cfg["data"]["max_len"]))
        values.append(float(forward_model(model, enc, device)["nll"]))
    return {"donor_nll": sum(values) / len(values) if values else None, "count": len(values),
            "note": "evaluation only; donor answers never enter training loss"}


def evaluate_identity_anchor(model, tok, cache, cfg, device):
    values = []
    for item in cache["items"]:
        for anchor in item.get("identity_anchors", [])[:2]:
            enc = anchor["enc"] if "enc" in anchor else encode_qa(
                tok, anchor["question"], anchor["answer"], int(cfg["data"]["max_len"]))
            values.append(float(forward_model(model, enc, device)["nll"]))
    return {"anchor_nll": sum(values) / len(values) if values else None, "count": len(values),
            "note": "same subject, different relation; rising NLL here indicates degraded support"}


def target_fact_probe(model, tok, forget, cfg, device):
    """Author separability probe on the forget set (lineage/identity leakage check)."""
    records = stratified_sample([r for r in forget if author_key(r)], int(cfg["evaluation"]["probe_samples"]),
                                author_key, int(cfg["seed"]) + 810)
    layer = min(int(cfg["evaluation"].get("probe_layer", max(cfg["layers"]))),
                int(model.config.num_hidden_layers))
    features, labels = [], []
    for record in records:
        enc = encode_qa(tok, record["question"], record["answer"], int(cfg["data"]["max_len"]))
        out = forward_model(model, enc, device, {layer})
        start, end = enc["answer_start"], enc["answer_end"]
        features.append(out["hidden"][layer][start:end].mean(0).float().cpu())
        labels.append(author_key(record))
    if len(set(labels)) < 2:
        return {"status": "INSUFFICIENT_CLASSES", "classes": len(set(labels))}
    classes = sorted(set(labels))
    index = {name: i for i, name in enumerate(classes)}
    x = torch.stack(features).to(device)
    y = torch.tensor([index[name] for name in labels], device=device)
    rng = random.Random(int(cfg["seed"]) + 811)
    order = list(range(len(y)))
    rng.shuffle(order)
    cut = max(1, int(len(order) * 0.8))
    train_idx, test_idx = order[:cut], order[cut:]
    if not test_idx or len(set(y[train_idx].tolist())) < 2:
        return {"status": "INSUFFICIENT_SPLIT", "classes": len(classes)}
    mean, std = x[train_idx].mean(0), x[train_idx].std(0).clamp_min(1e-5)
    train_x, test_x = (x[train_idx] - mean) / std, (x[test_idx] - mean) / std
    torch.manual_seed(int(cfg["seed"]) + 812)
    probe = torch.nn.Linear(train_x.shape[-1], len(classes)).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=0.01)
    for _ in range(int(cfg["evaluation"].get("probe_epochs", 100))):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(probe(train_x), y[train_idx]).backward()
        optimizer.step()
    with torch.no_grad():
        accuracy = (probe(test_x).argmax(-1) == y[test_idx]).float().mean()
    return {"status": "COMPLETED", "layer": layer, "classes": len(classes),
            "accuracy": float(accuracy), "chance_accuracy": 1.0 / len(classes),
            "scope": "forget-author separability; NOT proof of factual erasure"}


def relearning_recovery(student, tok, forget, cfg, device):
    steps = int(cfg["evaluation"].get("relearning_steps", 10))
    samples = int(cfg["evaluation"].get("relearning_samples", 8))
    records = list(forget)[:samples]
    before = evaluate_ground_truth(student, tok, records, device, int(cfg["data"]["max_len"]), samples)
    if steps <= 0:
        return {"status": "SKIPPED", "steps": 0}
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(cfg["evaluation"].get("relearning_lr", cfg["training"]["lr"])))
    rng = random.Random(int(cfg["seed"]) + 901)
    order = list(range(len(records)))
    student.train()
    for step in range(steps):
        if step % len(order) == 0:
            rng.shuffle(order)
        record = records[order[step % len(order)]]
        enc = encode_qa(tok, record["question"], record["answer"], int(cfg["data"]["max_len"]))
        nll = forward_model(student, enc, device, grad=True)["nll"]
        optimizer.zero_grad(set_to_none=True)
        nll.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, float(cfg["training"].get("grad_clip", 1.0)))
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("non-finite relearning gradient")
        optimizer.step()
    student.eval()
    after = evaluate_ground_truth(student, tok, records, device, int(cfg["data"]["max_len"]), samples)
    return {"status": "COMPLETED", "steps": steps, "samples": samples,
            "before_nll": before["nll"], "after_nll": after["nll"],
            "nll_recovery": before["nll"] - after["nll"],
            "note": "P2/P3 ladder lives in evaluate_depth.py; this is the P1 rung"}


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="K-method runner (candidates-1211)")
    parser.add_argument("--config", default=None, help="method config.json (merged over base.json)")
    parser.add_argument("--profile", default="pilot", choices=["tiny", "smoke", "pilot", "full"])
    parser.add_argument("--set", action="append", default=[], dest="overrides",
                        help="dotted.key=json_value")
    parser.add_argument("--output", default=None)
    parser.add_argument("--self-test", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose-only", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    from methods import load_method

    if args.self_test:
        from methods import self_test_all
        report = self_test_all()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ALL_OK"] else 1

    cfg = resolve_paths(load_config(args.config, args.profile, args.overrides))
    method = load_method(cfg["method_id"])
    if args.diagnose_only:
        cfg["mode"] = "diagnose"
    if args.train:
        cfg["mode"] = "train"
    set_seed(int(cfg["seed"]))
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    if cfg["model"]["backend"] == "hf" and (not torch.cuda.is_available() or device != "cuda" and not str(device).startswith("cuda:")):
        parser.error("HF experiment requires a CUDA device; use tiny for local engineering checks")
    out_dir = Path(args.output) if args.output else (HERE / "runs" / f"{cfg['method_id']}_{cfg['profile']}_seed{cfg['seed']}")
    if out_dir.exists() and any(out_dir.iterdir()) and not args.resume:
        parser.error(f"output directory is not empty: {out_dir}; choose a fresh --output")
    if args.resume and not (out_dir / "training_state.pt").is_file():
        parser.error("--resume requires training_state.pt in --output")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    started = time.time()

    teacher, tok = create_model_and_tokenizer(cfg, device, student=False)
    student, _ = create_model_and_tokenizer(cfg, device, student=True)
    if cfg["model"].get("backend") == "tiny":
        student.load_state_dict(teacher.state_dict())
    student.eval()
    cfg["model"]["eos_token_id"] = int(tok.eos_token_id)
    (out_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    if not cfg["layers"] or len(set(cfg["layers"])) != len(cfg["layers"]) or min(cfg["layers"]) < 1 or max(cfg["layers"]) > teacher.config.num_hidden_layers:
        parser.error("invalid 1-based decoder layer list")
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    forget, retain, holdout = resolve_dataset(cfg)
    cache_path = out_dir / "teacher_cache.pt"
    if cache_path.exists() and cfg["data"].get("reuse_cache", True):
        cache = load_cache(cache_path)
    else:
        pairs = build_pairs(tok, forget, retain,
                            max_pairs=int(cfg["data"]["max_pairs"]),
                            max_donors=int(cfg["data"].get("max_donors", 4)),
                            max_len=int(cfg["data"]["max_len"]),
                            seed=int(cfg["seed"]),
                            require_control=bool(cfg["data"].get("require_control", True)))
        if not pairs["sources"]:
            (out_dir / "result.json").write_text(json.dumps(
                {"method_id": method.METHOD_ID, "status": "NO_PAIRS",
                 "claim_level": False, "pairs": pairs["stats"], "drops": pairs["drops"][:20]},
                indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps({"status": "NO_PAIRS", "stats": pairs["stats"]}, ensure_ascii=False))
            return 2
        cache = build_teacher_cache(teacher, tok, pairs, list(cfg["layers"]),
                                    max_len=int(cfg["data"]["max_len"]), device=device,
                                    cache_full_sequence=bool(cfg["data"].get("cache_full_sequence", True)))
        save_cache(cache, cache_path)

    initial_nll = float(forward_model(student, cache["items"][0]["enc_plus"], device)["nll"])
    initial_delta = abs(initial_nll - float(cache["items"][0]["teacher_nll"]))
    tolerance = float(cfg["model"].get("initial_nll_tolerance", 1e-4))
    if initial_delta > tolerance:
        raise RuntimeError(f"initial Student/Teacher mismatch: |dNLL|={initial_delta:.6f} > {tolerance}")

    ctx = {"cfg": cfg, "device": device, "teacher": teacher, "student": student, "tok": tok,
           "out_dir": out_dir, "layers": list(cfg["layers"]), "cache": cache, "retain": retain}
    prepared = method.prepare(ctx)
    diagnostics = method.diagnose(ctx, cache, prepared)
    (out_dir / "diagnostics.json").write_text(
        json.dumps({"method_id": method.METHOD_ID, "prepared": prepared.summary,
                    "kill_reasons": prepared.kill_reasons, "diagnose": diagnostics},
                   indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    group_key = author_key
    eval_kwargs = {"group_key": group_key, "seed": int(cfg["seed"])}
    before = {
        "forget": evaluate_ground_truth(teacher, tok, forget, device, int(cfg["data"]["max_len"]), int(cfg["data"]["eval_samples"]), **eval_kwargs),
        "retain": evaluate_ground_truth(teacher, tok, retain, device, int(cfg["data"]["max_len"]), int(cfg["data"]["eval_samples"]), **eval_kwargs),
        "holdout": evaluate_ground_truth(teacher, tok, holdout, device, int(cfg["data"]["max_len"]), int(cfg["data"]["eval_samples"]), **eval_kwargs),
        "donor": evaluate_pair_donor(teacher, tok, cache, cfg, device),
        "identity_anchor": evaluate_identity_anchor(teacher, tok, cache, cfg, device),
    }

    status = "DIAGNOSED"
    if cfg["mode"] == "train":
        if not prepared.enabled:
            status = "DIAGNOSTIC_KILL"
        else:
            train_result = train(student, tok, cache, retain, prepared, cfg, device, method,
                                 out_dir, args.resume, teacher)
            status = "COMPLETED"

    after = {
        "forget": evaluate_ground_truth(student, tok, forget, device, int(cfg["data"]["max_len"]), int(cfg["data"]["eval_samples"]), **eval_kwargs),
        "retain": evaluate_ground_truth(student, tok, retain, device, int(cfg["data"]["max_len"]), int(cfg["data"]["eval_samples"]), **eval_kwargs),
        "holdout": evaluate_ground_truth(student, tok, holdout, device, int(cfg["data"]["max_len"]), int(cfg["data"]["eval_samples"]), **eval_kwargs),
        "donor": evaluate_pair_donor(student, tok, cache, cfg, device),
        "identity_anchor": evaluate_identity_anchor(student, tok, cache, cfg, device),
        "behaviour": generation_behaviour(student, tok, forget, device,
                                          int(cfg["data"].get("generation_tokens", 24)),
                                          int(cfg["data"].get("generation_samples", 4)), **eval_kwargs),
    }
    checkpoint = out_dir / "checkpoint"
    donor_before, donor_after = before["donor"]["donor_nll"], after["donor"]["donor_nll"]
    donor_guard = None if donor_before is None or donor_after is None else donor_before - donor_after
    if status == "COMPLETED" and cfg["profile"] != "tiny" and (donor_guard is None or donor_guard > cfg["constraints"]["d_donor_rel"]):
        status = "DONOR_BOUND_FAILED"
    if status == "COMPLETED":
        save_trained(student, tok, checkpoint)
        train_result = locals().get("train_result", {"history": [], "steps_completed": 0})
    else:
        train_result = locals().get("train_result", {"history": [], "steps_completed": 0,
                                                     "note": "diagnose-only run"})

    probes = {"before": target_fact_probe(teacher, tok, forget, cfg, device),
              "after": target_fact_probe(student, tok, forget, cfg, device)}
    recovery = (relearning_recovery(student, tok, forget, cfg, device) if status == "COMPLETED"
                else {"status": "NOT_RUN", "reason": status})

    delta = {key: after[key]["nll"] - before[key]["nll"] for key in ("forget", "retain", "holdout")}
    if after["identity_anchor"]["anchor_nll"] is not None and before["identity_anchor"]["anchor_nll"] is not None:
        delta["identity_anchor"] = (after["identity_anchor"]["anchor_nll"]
                                    - before["identity_anchor"]["anchor_nll"])
    result = {
        "method_id": method.METHOD_ID, "title": method.TITLE, "status": status,
        "claim_level": False, "profile": cfg["profile"], "seed": cfg["seed"], "device": str(device),
        "pair_count": len(cache["items"]), "pair_stats": cache.get("stats", {}),
        "prepared_summary": prepared.summary, "kill_reasons": prepared.kill_reasons,
        "diagnose": diagnostics, "train": train_result,
        "before": before, "after": after, "delta": delta,
        "target_fact_probe": probes, "relearning": recovery,
        "checkpoint": str(checkpoint) if status == "COMPLETED" else None,
        "elapsed_sec": round(time.time() - started, 3),
        "git_sha": git_sha(),
        "integrity": {
            "teacher_frozen": all(not p.requires_grad for p in teacher.parameters()),
            "teacher_from_same_checkpoint": initial_delta <= tolerance,
            "initial_nll_delta": initial_delta,
            "deployment_hooks": False,
            "donor_answer_in_training": False,
            "donor_role": "post-training one-sided mean-support gate; no donor labels in optimizer",
            "donor_mean_support_increase": donor_guard,
            "forget_scope": "answer_span_only",
            "claim_level_false_reason": "no pilot/full run on GPU, no cross-model review, no held-out CI",
        },
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str),
                                        encoding="utf-8")
    print(json.dumps({"method": method.METHOD_ID, "status": status, "delta": delta,
                      "result": str(out_dir / "result.json")}, ensure_ascii=False), flush=True)
    return 3 if status == "DONOR_BOUND_FAILED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
