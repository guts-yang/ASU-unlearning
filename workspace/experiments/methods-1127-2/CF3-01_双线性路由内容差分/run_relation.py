#!/usr/bin/env python3
"""Runner for CF3-01 relation candidate protocols A/B (diagnose-only).

Usage:
    python3 run_relation.py --self-test
    python3 run_relation.py --scheme A --profile tiny
    python3 run_relation.py --scheme B --config configs/relation_v12.json \
        --profile pilot --output runs/relation_B_seed0

Does not train a Student and never writes Stage-B targets. claim_level=false.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from modeling import create_model_and_tokenizer  # noqa: E402
from relation_protocol import (SCHEMES, build_relation_cache, build_relation_pairs,
                               run_relation, self_test)  # noqa: E402
from runtime import load_config, resolve_data, set_seed  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(HERE / "configs" / "relation_v12.json"))
    ap.add_argument("--profile", default="tiny", choices=["tiny", "smoke", "pilot", "full"])
    ap.add_argument("--scheme", default="A", choices=list(SCHEMES))
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--output", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(self_test(), indent=2, ensure_ascii=False))
        return 0

    cfg = load_config(args.config, args.profile, args.overrides)
    set_seed(int(cfg["seed"]))
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output) if args.output else HERE / "runs" / f"relation_{args.scheme}_{cfg['profile']}_seed{cfg['seed']}"
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher, tok = create_model_and_tokenizer(cfg, device, student=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    forget, retain, _ = resolve_data(cfg)
    built = build_relation_pairs(tok, forget, retain, cfg)
    (out_dir / "relation_pairs.json").write_text(
        json.dumps(built, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if built["status"] != "OK":
        print(json.dumps({"phase": "relation", "scheme": args.scheme,
                          "status": built["status"], "coverage": built["coverage"],
                          "report": str(out_dir / "relation_pairs.json")},
                         ensure_ascii=False), flush=True)
        return 0

    started = time.time()
    cache = build_relation_cache(teacher, tok, built["pairs"], cfg, device)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = "UNAVAILABLE"
    pairs_text = "\n".join(json.dumps(p, sort_keys=True, ensure_ascii=False)
                           for p in built["pairs"])
    manifest = {"claim_level": False, "git_commit": commit, "scheme": args.scheme,
                "profile": cfg["profile"], "seed": int(cfg["seed"]),
                "model_path": cfg["model"]["path"], "data_root": cfg["data"]["root"],
                "pairs_hash": hashlib.sha256(pairs_text.encode("utf-8")).hexdigest(),
                "cache_full_dtype": "float16", "cache_control_full_dtype": "float32",
                "config_path": str(args.config)}
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    report = run_relation(teacher, tok, cache, cfg, device, args.scheme, out_dir)
    report["elapsed_sec"] = round(time.time() - started, 3)
    (out_dir / "relation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"method": "CF3-01", "phase": "relation", "scheme": args.scheme,
                      "verdict": report["verdict"], "relation_pass": report["relation_pass"],
                      "selected": report["selected"], "reasons": report["reasons"],
                      "report": str(out_dir / "relation_report.json")},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
