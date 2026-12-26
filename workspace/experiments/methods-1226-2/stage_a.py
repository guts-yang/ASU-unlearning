"""Offline entry point for the frozen same-operator experiment."""

import argparse
import json
from pathlib import Path

from data import (DEFAULT_ISOLATION, DEFAULT_PAIRS, PHASES, load_donor_ids, load_facts,
                  load_retain, load_split, read_json, split_record, verify_fact_isolation)

SCHEMA = "same-operator-stage-a-v1"


def write_report(path: Path, obj: dict) -> None:
    payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(payload)


def check_lock(lock, manifest, source, checkpoint, isolation, facts, retain):
    if lock.get("schema") != SCHEMA or lock.get("status") != "DISCOVERY_LOCKED":
        raise ValueError("confirmation requires a discovery lock from a passed engineering check")
    if (lock.get("split"), lock.get("source"), lock.get("checkpoint"), lock.get("isolation")) != (
        manifest, source, checkpoint, isolation,
    ):
        raise ValueError("confirmation cannot change the split, source pair path, donor isolation or checkpoint settings")
    verify_fact_isolation(lock["exposure"], facts)
    overlap = set(lock["retain_ids"]).intersection(row.id for row in retain)
    if overlap:
        raise ValueError(f"discovery and confirmation retain IDs overlap: {sorted(overlap)}")
    doses = lock["doses"]
    for arm, choice in lock["selected"].items():
        candidate, dose = choice["candidate"], choice["dose"]
        if (candidate is None and dose != 0) or (candidate is not None and dose not in doses):
            raise ValueError(f"invalid locked dose for {arm}")


def parser_for_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (("check", "validate declared CF3 records without loading a model"),
                               ("discover", "rank and lock the three arms on discovery only"),
                               ("confirm", "apply only locked candidates and record confirmation")):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
        sub.add_argument("--split", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if command == "check":
            sub.add_argument("--phase", choices=PHASES, default="discover")
            continue
        sub.add_argument("--isolation", type=Path, default=DEFAULT_ISOLATION)
        sub.add_argument("--retain", type=Path, required=True)
        sub.add_argument("--model-dir", type=Path, required=True)
        sub.add_argument("--device", default="cuda")
        sub.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
        if command == "discover":
            sub.add_argument("--doses", type=float, nargs=2, required=True)
            sub.add_argument("--top-k", type=int, choices=range(1, 7), default=6)
            sub.add_argument("--numeric-atol", type=float, required=True)
            sub.add_argument("--retain-limits", type=Path, required=True)
        else:
            sub.add_argument("--lock", type=Path, required=True)
            sub.add_argument("--max-new-tokens", type=int, default=128)
    return parser


def run(args):
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"refusing to overwrite report: {args.out}")
    split = load_split(args.split)
    phase = args.phase if args.command == "check" else args.command
    facts = load_facts(args.pairs, split[phase])
    exposure = [fact.exposure() for fact in facts]
    if args.command == "check":
        return {"status": "INPUTS_ONLY", "phase": phase, "exposure": exposure}

    from operators import load_checkpoint
    from runner import confirm, discover, validate_doses, validate_limits

    donor_ids = load_donor_ids(args.isolation)
    missing = {world.donor for fact in facts for world in fact.worlds} - donor_ids
    if missing:
        raise ValueError(f"selected donors missing from isolation ledger: {sorted(missing)}")
    retain = load_retain(args.retain, donor_ids)
    model_path = args.model_dir.resolve()
    checkpoint = {"path": str(model_path), "dtype": args.dtype, "device": args.device}
    manifest, source = split_record(split), str(args.pairs.resolve())
    isolation = {"source": str(args.isolation.resolve()), "donor_authors": sorted(donor_ids)}
    report = {"schema": SCHEMA, "phase": phase, "split": manifest, "source": source,
              "exposure": exposure, "isolation": isolation,
              "retain_ids": [r.id for r in retain], "checkpoint": checkpoint}
    if args.command == "discover":
        limits = validate_limits(read_json(args.retain_limits), retain)
        doses = validate_doses(args.doses)
        engine, tokenizer = load_checkpoint(model_path, args.device, args.dtype)
        result = discover(engine, tokenizer, facts, retain, limits, doses, args.top_k, args.numeric_atol)
        return {**report, "doses": list(doses), "top_k": args.top_k, "numeric_atol": args.numeric_atol,
                "retain_limits": limits, **result}

    lock = read_json(args.lock)
    check_lock(lock, manifest, source, checkpoint, isolation, facts, retain)
    limits = validate_limits(lock["retain_limits"], retain)
    engine, tokenizer = load_checkpoint(model_path, args.device, args.dtype)
    result = confirm(engine, tokenizer, facts, retain, limits, lock["selected"], args.max_new_tokens)
    return {**report, "lock_path": str(args.lock.resolve()), "retain_limits": limits, **result}


def main(argv=None) -> None:
    parser = parser_for_cli()
    args = parser.parse_args(argv)
    try:
        result = run(args)
        write_report(args.out, result)
        print(f"{result['status']}: {args.out}")
    except (ValueError, OSError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
