"""CLI dispatcher for the CF3-v2 top-5 self-contained method implementations.

Usage

    python run.py --method a01            # single method, tiny profile
    python run.py --method all           # all five, sequentially
    python run.py --method a05 --steps 60 --device cpu
    python run.py --method a03 --config configs/cfg_a03.json

Every run writes a fresh directory under runs/:

    runs/<method>-<profile>-<UTCSTAMP>/
        resolved_config.json
        provenance.json
        result.json
        SUMMARY.md

Honest scope. The model is a 4-layer character-level TinyTransformer trained
from random init inside this repo. It exists so the wiring, the gates and the
gradient paths of each proposal can be executed and inspected end to end. It is
NOT a language model and these runs are NOT evidence about unlearning in real
LLMs. Every result.json carries evidence_level=mechanism-based,
claim_level=false, validation_status=not-run.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common.config import DataCfg, ModelCfg, RunConfig, TrainCfg, resolve_device

METHODS: Dict[str, Dict[str, str]] = {
    "a01": {
        "module": "methods.a01_aclg",
        "id": "CF3-v2-01",
        "title": "answer-commitment layer gating",
    },
    "a02": {
        "module": "methods.a02_cdm",
        "id": "CF3-v2-02",
        "title": "counterfactual distribution matching",
    },
    "a03": {
        "module": "methods.a03_llrs",
        "id": "CF3-v2-03",
        "title": "late-layer reversal suppression",
    },
    "a04": {
        "module": "methods.a04_eidu",
        "id": "CF3-v2-04",
        "title": "erasure-index driven unlearning",
    },
    "a05": {
        "module": "methods.a05_vdds",
        "id": "CF3-v2-05",
        "title": "variance-decomposed delta suppression",
    },
    "a08": {
        "module": "methods.a08_pcr",
        "id": "CF3-v2-08",
        "title": "prior-context competition reallocation (pi diagnostic)",
    },
}

ORDER: List[str] = ["a01", "a02", "a03", "a04", "a05", "a08"]

# Per-profile training budget. "tiny" is the only profile that is expected to
# finish on a laptop CPU in seconds; "small" exists so the same code path can be
# stretched without editing the methods.
PROFILES: Dict[str, Dict] = {
    "tiny": {
        "model": dict(n_layers=4, d_model=64, n_heads=4, d_mlp=128, max_len=128),
        "data": dict(
            n_subjects=24, n_relations=6, n_answers=32, n_pairs_main=40,
            n_pairs_control=40,
        ),
        "train": dict(steps=40, lr=5e-3, batch_size=8),
    },
    "small": {
        "model": dict(n_layers=6, d_model=96, n_heads=6, d_mlp=192, max_len=128),
        "data": dict(
            n_subjects=40, n_relations=8, n_answers=48, n_pairs_main=64,
            n_pairs_control=64,
        ),
        "train": dict(steps=120, lr=3e-3, batch_size=16),
    },
}

# Method-specific knobs. Thresholds that were relaxed relative to the proposal
# (because a 4-layer proxy quantises layer-indexed statistics very coarsely) are
# marked in the owning method's gate record, not silently applied here.
#
# PRETRAIN is shared by all five: the Teacher is trained to assert a_old before
# any unlearning runs, otherwise every gate tests the empty proposition that an
# untrained network stores no facts.
PRETRAIN = dict(pretrain_steps=400, pretrain_lr=3e-3, pretrain_target_margin=2.0)

EXTRA: Dict[str, Dict] = {
    "a01": dict(kappa=0.5, jaccard_min=0.30, n_gate_pairs=16, gate_eps=0.02,
                b_min=0.2, gamma=0.1, **PRETRAIN),
    "a02": dict(top_k_layers=2, tau_max=2.0, rho_min=-0.5, lora_rank=4,
                entropy_floor=0.7, n_gate_pairs=16, **PRETRAIN),
    "a03": dict(delta_quantile=0.90, jaccard_min=0.30, lora_rank=4,
                iso_nu=0.05, n_gate_pairs=16, **PRETRAIN),
    "a04": dict(inner_steps=2, inner_lr=0.05, beta=1.0, lora_rank=4,
                curriculum_max_inner=3, n_gate_pairs=16, **PRETRAIN),
    "a05": dict(rho_max=0.90, rank_max=4, lora_rank=4, n_gate_pairs=24,
                control_energy=0.95, **PRETRAIN),
    "a08": dict(n_gate_pairs=24, pi_gap_min=1.0, spearman_max=0.90, **PRETRAIN),
}

WEIGHTS: Dict[str, Dict[str, float]] = {
    "a01": dict(cf=1.0, sup=1.0, ret=0.5),
    "a02": dict(kl=1.0, tail=0.5, ret=0.5),
    "a03": dict(traj=1.0, cf=1.0, ret=0.5, iso=0.5),
    "a04": dict(ei=1.0, cf=1.0, ret=0.5, tr=1.0),
    "a05": dict(sel=1.0, cf=1.0, ret=0.5, ctrl=1.0),
    # a08 is a zero-training-step diagnostic; loss weights are unused.
    "a08": {},
}


def build_config(method: str, args: argparse.Namespace) -> RunConfig:
    prof = PROFILES[args.profile]
    model = ModelCfg(**prof["model"])
    data = DataCfg(**prof["data"], seed=args.seed)
    train = TrainCfg(**prof["train"], weights=dict(WEIGHTS[method]))
    if args.steps is not None:
        train.steps = args.steps
    if args.lr is not None:
        train.lr = args.lr
    extra = dict(EXTRA[method])

    if args.config:
        blob = json.loads(Path(args.config).read_text())
        for key, sub in (("model", model), ("data", data), ("train", train)):
            for k, v in (blob.get(key) or {}).items():
                setattr(sub, k, v)
        extra.update(blob.get("extra") or {})

    return RunConfig(
        method=METHODS[method]["module"].split(".")[-1].replace("_", "-"),
        method_title="%s %s" % (METHODS[method]["id"], METHODS[method]["title"]),
        profile=args.profile,
        device=resolve_device(args.device),
        seed=args.seed,
        out_root=str(HERE / "runs"),
        model=model,
        data=data,
        train=train,
        extra=extra,
    )


def run_one(method: str, args: argparse.Namespace) -> Dict:
    cfg = build_config(method, args)
    mod = importlib.import_module(METHODS[method]["module"])
    print("=" * 72)
    print("[%s] %s" % (method, cfg.method_title))
    print("  device=%s profile=%s steps=%d seed=%d"
          % (cfg.device, cfg.profile, cfg.train.steps, cfg.seed))
    out = mod.run(cfg)
    print("  -> status=%s" % out.get("status"))
    print("  -> %s" % out.get("out_dir"))
    return {"method": method, **out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="a01",
                    choices=ORDER + ["all"],
                    help="which method to run, or 'all' for a01..a05")
    ap.add_argument("--profile", default="tiny", choices=sorted(PROFILES))
    ap.add_argument("--device", default="auto",
                    help="auto | cpu | mps | cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None,
                    help="override the profile's optimiser step budget")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--config", default=None,
                    help="JSON overlay applied on top of the profile")
    ap.add_argument("--keep-going", action="store_true",
                    help="with --method all, continue after a crash")
    args = ap.parse_args()

    targets = ORDER if args.method == "all" else [args.method]
    results = []
    for m in targets:
        try:
            results.append(run_one(m, args))
        except Exception:
            traceback.print_exc()
            results.append({"method": m, "status": "CRASHED"})
            if not args.keep_going:
                return 1

    print("=" * 72)
    for r in results:
        print("%-5s %-18s %s" % (r["method"], r.get("status"), r.get("out_dir", "")))
    print("\nReminder: tiny self-contained proxy. Not evidence about real LLMs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
