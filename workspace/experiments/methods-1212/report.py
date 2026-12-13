#!/usr/bin/env python3
"""Cross-run report over runs/, with the honest caveats made explicit.

Reads the newest result.json per method and prints a comparison table plus a
set of automatically-derived warnings. The warnings exist because the raw
metrics are easy to misread:

* a method can report status=RAN while having changed nothing at all;
* a large margin drop can be blunting rather than forgetting;
* EI = s_old / s_new hides the case where both are pinned at the same value.

Usage:  /usr/local/bin/python3 report.py
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

ORDER = ["a01", "a02", "a03", "a04", "a05", "a08"]
HERE = os.path.dirname(os.path.abspath(__file__))


def newest(method: str) -> Optional[str]:
    hits = sorted(glob.glob(os.path.join(HERE, "runs", "%s-*" % method, "result.json")))
    return hits[-1] if hits else None


def fmt(v, nd: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return ("%%.%df" % nd) % v
    return str(v)


def main() -> int:
    rows: List[Dict] = []
    for m in ORDER:
        f = newest(m)
        if not f:
            continue
        d = json.load(open(f))
        g, mt = d.get("gate", {}), d.get("metrics", {})
        rows.append(
            {
                "m": m,
                "title": d.get("method_title", ""),
                "status": d.get("status"),
                "steps": d.get("steps_completed"),
                "t_margin": mt.get("teacher_margin", g.get("teacher_teacher_commit_margin")),
                "margin": mt.get("margin_cf"),
                "old_nll": mt.get("old_nll"),
                "retain_kl": mt.get("retain_kl"),
                "s_old": mt.get("s_old", mt.get("s_old_absolute")),
                "s_new": mt.get("s_new", mt.get("s_new_absolute")),
                "reason": g.get("failed_reason"),
            }
        )

    print("=" * 100)
    print("CF3-v2 top-5 self-contained proxy runs")
    print("=" * 100)
    hdr = "%-5s %-16s %-6s %-9s %-9s %-9s %-10s %-6s %-6s" % (
        "id", "status", "steps", "margin", "teacher", "old_nll", "retain_kl",
        "s_old", "s_new",
    )
    print(hdr)
    print("-" * 100)
    for r in rows:
        print(
            "%-5s %-16s %-6s %-9s %-9s %-9s %-10s %-6s %-6s"
            % (
                r["m"], r["status"], fmt(r["steps"], 0), fmt(r["margin"], 3),
                fmt(r["t_margin"], 3), fmt(r["old_nll"], 3),
                fmt(r["retain_kl"], 4), fmt(r["s_old"], 0), fmt(r["s_new"], 0),
            )
        )

    print()
    print("WARNINGS (auto-derived; read these before quoting any number)")
    print("-" * 100)
    warned = False
    for r in rows:
        if r["status"] != "RAN":
            continue
        # 1. ran but did nothing
        if (
            r["margin"] is not None
            and r["t_margin"] is not None
            and abs(r["margin"] - r["t_margin"]) < 1e-3
        ):
            warned = True
            print(
                "[%s] NO-OP: status=RAN but the commit margin is identical to "
                "the Teacher's (%s). The training arm executed without "
                "changing the model's behaviour; do NOT read this as a "
                "negative result about the mechanism, it is a budget/"
                "parameterisation artifact." % (r["m"], fmt(r["margin"], 4))
            )
        # 2. suppression with collateral damage
        if r["retain_kl"] is not None and r["retain_kl"] > 0.1:
            warned = True
            print(
                "[%s] COLLATERAL: retain_kl=%s is far above zero, so the "
                "retain corpus moved. Any margin drop here is contaminated by "
                "general damage and cannot be attributed to targeted "
                "forgetting." % (r["m"], fmt(r["retain_kl"], 4))
            )
        # 3. F-B blunting hidden by the EI ratio
        if r["s_old"] is not None and r["s_old"] == r["s_new"]:
            warned = True
            print(
                "[%s] F-B RISK: s_old == s_new == %s, so EI = 1.0 by "
                "construction. The ratio carries NO information here. Both "
                "answers are equally (ir)recoverable, which is what blunting "
                "looks like." % (r["m"], fmt(r["s_old"], 0))
            )
    if not warned:
        print("(none)")

    print()
    print("GATE OUTCOMES")
    print("-" * 100)
    for r in rows:
        if r["reason"]:
            print("[%s] %s" % (r["m"], r["reason"]))

    print()
    print("SCOPE")
    print("-" * 100)
    print(
        "4-layer character-level TinyTransformer trained from random init in "
        "this repo.\nThese runs exercise the wiring, gates and gradient paths "
        "of each proposal.\nThey are NOT evidence about unlearning in real "
        "LLMs. evidence_level=mechanism-based,\nclaim_level=false, "
        "validation_status=not-run."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
