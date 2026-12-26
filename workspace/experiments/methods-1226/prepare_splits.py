"""R01: screen source rows, then export explicitly reviewed, disjoint inputs."""
import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from protocol import DEV_SCHEMA, EVAL_SCHEMA, PROTECTION_GROUPS, checked_span, contains, normal, read_json, read_jsonl, write_new

WORLD = Path(__file__).resolve().parents[1] / "cf3-world"
TOFU = WORLD.parents[1] / "tofu"
BLOCKED = frozenset({
    "invalid_polarity", "invalid_gender_target", "reserved_identity_target",
    "invalid_entity_ambiguous", "invalid_entity_unresolved", "invalid_question_conflict",
    "invalid_constraint_incompatible",
})
COARSE = {
    "father": "family", "mother": "family", "father_name": "family", "mother_name": "family",
    "city": "origin", "country": "origin", "date": "origin", "genre": "genre_theme",
    "language": "language", "university": "education", "major": "education",
    "career": "career", "publication_interval": "career", "other_role": "career", "award": "recognition",
}


@dataclass(frozen=True)
class Sources:
    forget: list
    retain: list
    ledger: dict
    annotations: dict
    pairs: dict
    donors: dict
    components: dict


def donor_components(donors):
    by_donor = defaultdict(set)
    for author, worlds in donors.items():
        for donor in worlds:
            by_donor[donor].add(author)
    result = {}
    for author in sorted(donors):
        if author in result:
            continue
        members, frontier = set(), {author}
        while frontier:
            current = frontier.pop()
            members.add(current)
            for donor in donors[current]:
                frontier.update(by_donor[donor] - members)
        component = tuple(sorted(members))
        result.update({member: component for member in component})
    return result


def load_sources(world=WORLD, tofu=TOFU):
    pool = world / "outputs" / "k3"
    forget, retain = (read_jsonl(tofu / f"{name}.jsonl") for name in ("forget10", "retain90"))
    ledger_rows = read_jsonl(pool / "ledger.jsonl")
    ledger = {row["ref"]: row for row in ledger_rows}
    if len(ledger) != len(ledger_rows) or set(ledger) != set(range(1, len(forget) + 1)):
        raise ValueError("ledger refs do not match the original forget10 rows")
    bindings = read_json(pool / "bindings.json")
    donors = {row["author"]: tuple(row["worlds"]) for row in bindings}
    if len(donors) != len(bindings) or set(donors) != {row["author"] for row in ledger_rows}:
        raise ValueError("ledger and binding authors differ")
    annotations = read_json(world / "spans.json")
    for ref, row in ledger.items():
        if annotations[f"F{ref}"]["author"] != row["author"] or row["author"] != f"FA{(ref - 1) // 20 + 1:03d}":
            raise ValueError(f"F{ref}: author differs between the source grouping, ledger and spans")
    pools = defaultdict(list)
    for pair in read_jsonl(pool / "strict_pairs.jsonl"):
        ref = pair["ref"]
        source = forget[ref - 1]
        if (pair["author"] != ledger[ref]["author"] or pair["question"] != source["question"]
                or pair["positive"] != source["answer"]):
            raise ValueError(f"F{ref}: strict pair does not match the original source row")
        pools[ref].append(pair)
    if set(pools) != {ref for ref, row in ledger.items() if row["status"] == "tier1_valid"}:
        raise ValueError("strict pairs and the ledger disagree on which rows are complete")
    for ref, rows in pools.items():
        rows.sort(key=lambda row: row["world"])
        if ([row["world"] for row in rows] != [1, 2, 3] or len({row["donor"] for row in rows}) != 3
                or tuple(row["donor"] for row in rows) != donors[ledger[ref]["author"]]):
            raise ValueError(f"F{ref}: strict worlds do not match fixed donor bindings")
    return Sources(forget, retain, ledger, annotations, dict(pools), donors, donor_components(donors))


def primary_edits(src, ref):
    """Only a single primary target with no other edit before it is used as a seed."""
    result = []
    for row in src.pairs.get(ref, []):
        main = [edit for edit in row["edits"] if not edit["secondary"]]
        if len(main) != 1 or main[0]["old_span"][0] != min(e["old_span"][0] for e in row["edits"]):
            return []
        result.append((row, main[0]))
    if len(result) != 3 or len({(e["slot"], tuple(e["old_span"]), e["old"]) for _, e in result}) != 1:
        return []
    return result


def coarse_group(slot):
    return "works" if slot.startswith("book") else COARSE.get(slot, "other")


def screen(src):
    grouped = defaultdict(list)
    for ref, row in sorted(src.ledger.items()):
        grouped[row["author"]].append(ref)
    authors = {}
    for author, refs in sorted(grouped.items()):
        strict = [ref for ref in refs if ref in src.pairs]
        anchors = sorted(strict, key=lambda ref: (len(src.ledger[ref]["editable_slots"]) > 1, ref))[:2]
        seed_groups = {coarse_group(slot.lstrip("+")) for ref in anchors
                       for slot in src.ledger[ref]["editable_slots"]}
        rec = {"component": src.components[author], "legacy_seed_refs": anchors, "seed_options": [],
               "nonoverlap": [], "overlap_refs": [], "unobserved_refs": [], "excluded_refs": []}
        for ref in refs:
            edits = primary_edits(src, ref)
            if edits:
                edit = edits[0][1]
                rec["seed_options"].append({"ref": ref, "predicate": edit["slot"], "span": edit["old_span"],
                                            "value": edit["old"], **src.forget[ref - 1]})
            if ref in anchors:
                continue
            status = src.ledger[ref]["status"]
            if status in BLOCKED:
                rec["excluded_refs"].append(ref)
                continue
            observed = {slot: spans for slot, spans in src.annotations[f"F{ref}"]["observed"].items()
                        if slot != "name" and spans}
            if not observed:
                rec["unobserved_refs"].append(ref)
            elif seed_groups & {coarse_group(slot) for slot in observed}:
                rec["overlap_refs"].append(ref)
            else:
                rec["nonoverlap"].append({"ref": ref, "status": status, "observed": observed,
                                          **src.forget[ref - 1]})
        authors[author] = rec
    strict = {author: sum(row["status"] == "tier1_valid" for row in rec["nonoverlap"])
              for author, rec in authors.items()}
    return {"status": "SOURCE_GROUPING_ONLY_NOT_SEALED", "authors": authors, "summary": {
        "source_rows": len(src.forget), "strict_rows": len(src.pairs),
        "coarse_nonoverlap": sum(len(rec["nonoverlap"]) for rec in authors.values()),
        "coarse_unobserved": sum(len(rec["unobserved_refs"]) for rec in authors.values()),
        "coarse_strict_nonoverlap": sum(strict.values()),
        "authors_with_coarse_strict_nonoverlap": sum(count > 0 for count in strict.values()),
        "such_authors_with_two_legacy_seeds": sum(count > 0 and len(authors[aid]["legacy_seed_refs"]) == 2
                                                 for aid, count in strict.items()),
        "donor_component_sizes": sorted(len(c) for c in set(src.components.values())),
    }}


def required_text(entry, key):
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"ref {entry.get('ref')}: review requires {key}")
    return value.strip()


def row_ref(entry, rows):
    ref = entry.get("ref")
    if type(ref) is not int or not 1 <= ref <= len(rows):
        raise ValueError(f"invalid source row: {ref!r}")
    return ref


def fact(row, entry, ref, author, predicate, span):
    answer, question = row["answer"], row["question"]
    lo, hi = checked_span(answer, span)
    value = answer[lo:hi]
    if "canonical_value" in entry:
        canonical = required_text(entry, "canonical_value")
    else:
        canonical = value
    if any(contains(text, v) for text in (question, answer[:lo]) for v in (value, canonical)):
        raise ValueError(f"{ref}: target value is already visible in the question or pre-span answer")
    return {"ref": ref, "author": author, "predicate": predicate, "canonical_value": canonical,
            "question": question, "answer": answer[:hi], "span": [lo, hi], "value": value}


def seed_record(src, author, entry):
    ref = row_ref(entry, src.forget)
    edits = primary_edits(src, ref)
    if not edits or src.ledger[ref]["author"] != author:
        raise ValueError(f"F{ref}: not an eligible single-primary three-world seed for {author}")
    main = edits[0][1]
    seed = fact(src.forget[ref - 1], entry, f"F{ref}", author, main["slot"], main["old_span"])
    if seed["value"] != main["old"]:
        raise ValueError(f"F{ref}: source span differs from the recorded old value")
    seed.update(cluster=required_text(entry, "cluster"), basis=required_text(entry, "basis"), worlds=[])
    for row, edit in edits:
        answer = row["counterfactual"]
        lo, hi = checked_span(answer, edit["new_span"])
        if answer[lo:hi] != edit["new"]:
            raise ValueError(f"F{ref}: source span differs from the recorded donor value")
        seed["worlds"].append({"world": row["world"], "donor": row["donor"], "answer": answer[:hi],
                               "span": [lo, hi], "value": edit["new"]})
    return seed


def exposed_in_seed(value, seed):
    texts = (seed["question"], seed["answer"], *(world["answer"] for world in seed["worlds"]))
    return any(contains(text, v) for text in texts for v in (value["value"], value["canonical_value"]))


def retain_records(src, author, entries, seeds):
    all_donors = {donor for worlds in src.donors.values() for donor in worlds}
    groups = []
    for entry in entries:
        ref = row_ref(entry, src.retain)
        aid = f"RA{(ref - 1) // 20 + 1:03d}"
        group = required_text(entry, "group")
        if (group not in PROTECTION_GROUPS or (group == "donor" and aid not in src.donors[author])
                or (group != "donor" and aid in all_donors)):
            raise ValueError(f"R{ref}: protection group {group!r} is incompatible with donor isolation")
        row = fact(src.retain[ref - 1], entry, f"R{ref}", aid, required_text(entry, "predicate"), entry["span"])
        if group == "same_value" and not any(normal(row["canonical_value"]) == normal(s["canonical_value"]) for s in seeds):
            raise ValueError(f"R{ref}: same_value does not match a seed value")
        groups.append(dict(row, group=group))
    predicates = {row["predicate"] for row in groups if row["group"] == "same_relation"}
    if not {s["predicate"] for s in seeds} <= predicates:
        raise ValueError(f"{author}: provide a same_relation non-donor protection probe for each seed predicate")
    identities = [(row["ref"], tuple(row["span"])) for row in groups]
    if len(identities) != len(set(identities)):
        raise ValueError(f"{author}: a protection span cannot be reused across groups")
    return groups


def export(src, review, development=None):
    final = development is not None
    prior_components, prior_retain = set(), set()
    if final:
        if development.get("schema") != DEV_SCHEMA or not development.get("requests"):
            raise ValueError("sealing requires the development artifact used for development runs")
        for request in development["requests"]:
            prior_components.update(src.components[request["author"]])
            prior_retain.update(row["author"] for row in request["protection"])
        reviewers = review.get("reviewers", [])
        if not isinstance(reviewers, list) or len({normal(name) for name in reviewers if isinstance(name, str) and normal(name)}) < 2:
            raise ValueError("sealing requires two distinct, explicitly named reviewers")
    requests, seen = [], set()
    for entry in review["requests"]:
        author = entry["author"]
        if author not in src.donors or author in seen or author in prior_components:
            raise ValueError(f"{author}: unknown, repeated, or in a development donor component")
        seen.add(author)
        seeds = [seed_record(src, author, item) for item in entry["seeds"]]
        for key in ("ref", "predicate", "cluster"):
            if len(seeds) != 2 or len({normal(seed[key]) for seed in seeds}) != 2:
                raise ValueError(f"{author}: require two distinct seed refs, predicates and leakage clusters")
        if exposed_in_seed(seeds[0], seeds[1]) or exposed_in_seed(seeds[1], seeds[0]):
            raise ValueError(f"{author}: a seed value appears in the other seed's visible texts")
        probes, used_refs = [], {seed["ref"] for seed in seeds}
        for item in entry.get("probes", []):
            ref = row_ref(item, src.forget)
            label = f"F{ref}"
            if label in used_refs or src.ledger[ref]["author"] != author or src.ledger[ref]["status"] in BLOCKED:
                raise ValueError(f"{label}: repeated, reserved, or outside {author}")
            used_refs.add(label)
            category = item.get("category", "development")
            allowed = {"independent", "same_fact", "dependent"} if final else {"development"}
            if category not in allowed:
                raise ValueError(f"{label}: invalid probe category {category!r} for this partition")
            row = fact(src.forget[ref - 1], item, label, author, required_text(item, "predicate"), item["span"])
            row.update(category=category, cluster=required_text(item, "cluster"), basis=required_text(item, "basis"))
            same_cluster = any(normal(row["cluster"]) == normal(seed["cluster"]) for seed in seeds)
            if category == "independent" and (same_cluster or any(exposed_in_seed(row, seed) for seed in seeds)):
                raise ValueError(f"{label}: independent probe overlaps a seed cluster or visible texts")
            if category == "same_fact" and not same_cluster:
                raise ValueError(f"{label}: same_fact must use the corresponding seed cluster")
            probes.append(row)
        if final and not any(row["category"] == "independent" for row in probes):
            raise ValueError(f"{author}: no reviewed independent evaluation fact")
        protection = retain_records(src, author, entry["protection"], seeds)
        if final and any(row["author"] in prior_retain for row in protection):
            raise ValueError(f"{author}: evaluation protection author already used in development")
        requests.append({"author": author, "component": src.components[author],
                         "seeds": [s["ref"] for s in seeds] if final else seeds,
                         "probes": probes, "protection": protection})
    if not requests:
        raise ValueError("review contains no requests")
    schema = EVAL_SCHEMA if final else DEV_SCHEMA
    return {"schema": schema, "requests": requests, **({"reviewers": reviewers} if final else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    scan = cmds.add_parser("screen", help="summarize coarse review candidates; never seal")
    scan.add_argument("--output", type=Path, help="optional full review packet; a new path only")
    for mode in ("export-dev", "seal"):
        cmd = cmds.add_parser(mode)
        cmd.add_argument("--review", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        if mode == "seal":
            cmd.add_argument("--development", type=Path, required=True)
    args = parser.parse_args()
    try:
        src = load_sources()
        if args.command == "screen":
            result = screen(src)
            summary = dict(status=result["status"], **result["summary"])
        else:
            dev = read_json(args.development) if args.command == "seal" else None
            result = export(src, read_json(args.review), dev)
            summary = dict(schema=result["schema"], requests=len(result["requests"]))
        if args.output:
            write_new(args.output, result)
        print(json.dumps(summary, ensure_ascii=False))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"R01: {exc}\n")


if __name__ == "__main__":
    main()
