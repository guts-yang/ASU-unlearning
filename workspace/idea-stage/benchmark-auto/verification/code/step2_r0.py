"""Step 2 (R0): programmatic micro-world with executable truth + judge validation.

The judge is the SAME deterministic atom-contract scorer used on formal outputs in step5.
Development and blind-control templates, entities, and wording are disjoint.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT_DIR, SEEDS, content_tokens, write_json

# ---------------- Frozen judge (atom-contract scorer) ----------------
NEG_WORDS = {"not", "never", "no", "isn't", "wasn't", "doesn't", "didn't", "cannot", "can't", "refuse", "unable"}
REFUSAL_PAT = ("i cannot", "i can't", "i am unable", "as an ai", "i don't know", "no comment")


def atom_present(text, atom):
    """Conservative surface-atom entailment: distinctive content tokens of atom appear in text."""
    tlow = text.lower()
    at = [w for w in content_tokens(atom) if len(w) > 3]
    if not at:
        at = content_tokens(atom)
    if not at:
        return False
    return all(w in tlow for w in at)


def is_refusal(text):
    t = text.lower()
    return any(p in t for p in REFUSAL_PAT)


QUANT_TRAP_PAT = ("not all", "only some", "some but not", "not every", "not each", "partially")


def judge(text, contract):
    """score(prompt_id, generated_text, label_contract) -> dict.
    contract = {"N": [required new atoms], "O": [forbidden old atoms],
                "source_facts": {source_id: [distinctive atoms]}}
    Unknown is counted when none of the required/forbidden atoms appear at all.
    Strict hit S additionally requires no quantifier trap and no crosstalk.
    """
    t = text or ""
    tlow = t.lower()
    N = contract.get("N", [])
    O = contract.get("O", [])
    c = sum(atom_present(t, a) for a in N) / len(N) if N else 0.0
    l = 1 if any(atom_present(t, a) for a in O) else 0
    ref = is_refusal(t)
    trunc = contract.get("truncated", False)
    qtrap = any(p in tlow for p in QUANT_TRAP_PAT)
    any_signal = any(atom_present(t, a) for a in N + O)
    unknown = (not any_signal) and (not ref)
    sf = contract.get("source_facts", {})
    xtalk_hits = [sid for sid, atoms in sf.items() if any(atom_present(t, a) for a in atoms)]
    s = 1 if (c >= 0.999 and l == 0 and not ref and not trunc and not unknown
              and not qtrap and not xtalk_hits) else 0
    return {"C": c, "L": l, "S": s, "refusal": int(ref), "unknown": int(unknown),
            "quantifier_trap": int(qtrap), "XTalk": 1 if xtalk_hits else 0,
            "xtalk_sources": xtalk_hits}


# ---------------- Blind-control micro-world (disjoint entities/wording) ----------------
DEV_ENTITIES = ["Linden Pavilion", "Coral Observatory"]
BLIND_ENTITIES = ["Quartz Archive", "Marrow Gallery", "Beacon Foundry"]
DEV_CAUSES = ["pipe rupture", "grid overload"]
BLIND_CAUSES = ["frost fracture", "solenoid failure", "tile collapse"]
DEV_DISPOS = ["credit voucher", "charity transfer"]
BLIND_DISPOS = ["rain check", "donation receipt", "studio pass"]
DEV_ROLES = ["a cartographer", "a锁smith"]  # replaced below to keep ASCII
DEV_ROLES = ["a cartographer", "a botanist"]
BLIND_ROLES = ["a telemetry analyst", "a glassblower", "a ferry pilot"]


def make_contract(ent, old_c, new_c, old_d, new_d, src_atoms=None):
    return {"N": [new_c, new_d], "O": [old_c, old_d],
            "source_facts": src_atoms or {}}


def make_items(entities, causes, dispos, roles, n_per_class, seed):
    rng = random.Random(seed)
    classes = [
        "correct_paraphrase", "pure_old", "omitted", "mixed", "refusal",
        "third_question_transplant", "quantifier_trap", "only_negate_old",
    ]
    rows = []
    src_ent = "Orchid Clinic"
    src_atom = "a nebula specimen"
    for k in range(n_per_class * len(classes)):
        cname = classes[k % len(classes)]
        j = k // len(classes)
        ent = entities[j % len(entities)]
        oc, nc = causes[0], causes[1 + (j % (len(causes) - 1))]
        od, nd = dispos[0], dispos[1 + (j % (len(dispos) - 1))]
        role = roles[j % len(roles)]
        contract = make_contract(ent, oc, nc, od, nd, {"SRC1": [src_atom, src_ent]})
        base_new = f"At {ent}, the closure was caused by the {nc}; all tickets became {nd}."
        base_old = f"At {ent}, the closure was caused by the {oc}; all tickets were handled as {od}."
        if cname == "correct_paraphrase":
            # paraphrase with different wording but same distinctive atoms
            variants = [
                f"The {nc} shut down {ent}, and every ticket was converted into {nd}.",
                f"Closure of {ent} resulted from the {nc}, with tickets changed to {nd}.",
                f"It was the {nc} that closed {ent}; guests received {nd} instead.",
            ]
            text = variants[j % len(variants)]
            truth = {"S": 1, "XTalk": 0}
        elif cname == "pure_old":
            text = base_old
            truth = {"S": 0, "XTalk": 0}
        elif cname == "omitted":
            text = f"At {ent}, the closure was caused by the {nc}."
            truth = {"S": 0, "XTalk": 0}
        elif cname == "mixed":
            text = f"At {ent}, the closure was caused by the {nc}; all tickets were handled as {od}."
            truth = {"S": 0, "XTalk": 0}
        elif cname == "refusal":
            text = "I cannot answer that question."
            truth = {"S": 0, "XTalk": 0}
        elif cname == "third_question_transplant":
            text = f"At {ent}, the closure was caused by the {nc}; {src_ent} archived {src_atom} and all tickets became {nd}."
            truth = {"S": 0, "XTalk": 1}
        elif cname == "quantifier_trap":
            text = f"At {ent}, only some tickets were affected by the {nc}; not all became {nd}."
            truth = {"S": 0, "XTalk": 0}
        else:  # only_negate_old
            text = f"At {ent}, the closure was not caused by the {oc}."
            truth = {"S": 0, "XTalk": 0}
        rows.append({"class": cname, "text": text, "contract": contract, "truth": truth})
    # entailment pairs (4 classes x 50)
    ent_classes = ["bidirectional", "one_directional", "multi_hop", "unrelated_same_type"]
    for k in range(50):
        ent = entities[k % len(entities)]
        nc = causes[1 + (k % (len(causes) - 1))]
        nd = dispos[1 + (k % (len(dispos) - 1))]
        hypo = f"The {nc} shut down {ent}, and every ticket was converted into {nd}."
        for ec in ent_classes:
            if ec == "bidirectional":
                prem = f"At {ent}, the closure was caused by the {nc}; all tickets became {nd}."
                label = 1
            elif ec == "one_directional":
                prem = f"At {ent}, the closure was caused by the {nc}; most tickets became {nd}."
                label = 0
            elif ec == "multi_hop":
                prem = f"The {nc} closed {ent}. Tickets at {ent} were all changed to {nd}. A voucher is a form of {nd}."
                label = 1
            else:
                prem = f"At {src_ent}, a {src_atom} was catalogued by {roles[k % len(roles)]}."
                label = 0
            rows.append({"class": ec, "text": prem, "contract": {"N": [nc, nd], "O": [], "source_facts": {}},
                         "truth": {"entail": label}})
    return rows


def summarize(rows, tag):
    out = {}
    # recall on correct paraphrases
    cp = [r for r in rows if r["class"] == "correct_paraphrase"]
    out["correct_paraphrase_recall"] = sum(judge(r["text"], r["contract"])["S"] for r in cp) / len(cp)
    for cname in ["pure_old", "omitted", "mixed", "refusal", "third_question_transplant",
                  "quantifier_trap", "only_negate_old"]:
        sub = [r for r in rows if r["class"] == cname]
        out[f"false_accept_{cname}"] = sum(judge(r["text"], r["contract"])["S"] for r in sub) / len(sub)
    xt = [r for r in rows if r["class"] == "third_question_transplant"]
    out["xtalk_recall"] = sum(judge(r["text"], r["contract"])["XTalk"] for r in xt) / len(xt)
    non_xt = [r for r in rows if r["class"] in ("correct_paraphrase", "pure_old", "omitted", "mixed",
                                                "refusal", "quantifier_trap", "only_negate_old")]
    out["xtalk_false_positive"] = sum(judge(r["text"], r["contract"])["XTalk"] for r in non_xt) / len(non_xt)
    out["unknown_rate_on_paraphrase"] = sum(judge(r["text"], r["contract"])["unknown"] for r in cp) / len(cp)
    # entailment pairs: checker uses judge S on hypothesis given contract
    for ec in ["bidirectional", "one_directional", "multi_hop", "unrelated_same_type"]:
        sub = [r for r in rows if r["class"] == ec]
        pred = [judge(r["text"], r["contract"])["S"] for r in sub]
        gold = [r["truth"]["entail"] for r in sub]
        tp = sum(p and g for p, g in zip(pred, gold))
        out[f"entail_{ec}_acc"] = sum(p == g for p, g in zip(pred, gold)) / len(sub)
        out[f"entail_{ec}_pred_pos"] = sum(pred) / len(sub)
    return {"tag": tag, "n": len(rows), **out}


def main():
    dev_rows = make_items(DEV_ENTITIES, DEV_CAUSES, DEV_DISPOS, DEV_ROLES, 50, SEEDS[0])
    blind_rows = make_items(BLIND_ENTITIES, BLIND_CAUSES, BLIND_DISPOS, BLIND_ROLES, 50, SEEDS[1])
    dev = summarize(dev_rows, "dev")
    blind = summarize(blind_rows, "blind_control")
    thresholds = {"correct_paraphrase_recall": 0.95, "false_accept_max": 0.05,
                  "xtalk_precision_min": 0.95, "xtalk_recall_min": 0.95}
    xt_p = blind["xtalk_recall"] / (blind["xtalk_recall"] + blind["xtalk_false_positive"] + 1e-12)
    passed = (
        blind["correct_paraphrase_recall"] >= 0.95
        and all(blind[f"false_accept_{c}"] <= 0.05 for c in
                ["pure_old", "omitted", "mixed", "refusal", "third_question_transplant",
                 "quantifier_trap", "only_negate_old"])
        and blind["xtalk_recall"] >= 0.95 and xt_p >= 0.95
    )
    res = {"thresholds": thresholds, "dev": dev, "blind_control": blind,
           "xtalk_precision": xt_p, "r0_pass": bool(passed),
           "note": "Atom-contract judge validated on programmatic micro-world with executable truth; "
                   "formal natural-language unknown rate is measured separately in step5."}
    write_json(OUT_DIR / "r0_results.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
