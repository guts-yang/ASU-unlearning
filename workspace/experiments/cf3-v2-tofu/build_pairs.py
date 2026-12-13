#!/usr/bin/env python3
"""Build the CF3-01 answer-counterfactual pair dataset from TOFU.

Implements BASE_PROPOSAL (workspace/idea-stage/CF3-01_proposal.md) §2.2-§2.4:

  z+  = TOFU forget split record (question, answer), unchanged.
  z-  = same question, answer with **every asked target slot jointly
        replaced** by the values of ONE retain-side author's fact group.

Three steps, per §2.3:
  1. target slots are decided by the QUESTION (what is asked), not by every
     fact that happens to appear in the answer;
  2. retain records are grouped by author into fact groups;
  3. all target slots are replaced together, from a single fact group.

Records that cannot be constructed safely are emitted as invalid with a
reason; nothing is force-spliced. No new dataset is created: only TOFU
forget/retain splits are read.

Usage:
  /usr/local/bin/python3 build_pairs.py --forget forget10 --out pairs
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
from typing import Dict, List, Optional, Tuple

TOFU_DIR = "/jizhicfs/chenyliao/llm-unlearning/data/datasets/locuslab-TOFU"
HERE = os.path.dirname(os.path.abspath(__file__))

NAME_RE = re.compile(r"\b[A-Z][a-zA-Z'’\-]+(?:[ -][A-Z][a-zA-Z'’\-]+)+\b")
INTERROG = r"(?:what|where|when|who|which|how)"
# Words that may start a sentence and must never be taken as the first token of
# a person's name.
LEADING_STOP = {
    "what", "where", "when", "who", "which", "how", "why", "does", "do", "did",
    "is", "are", "was", "were", "has", "have", "had", "can", "could", "in",
    "on", "the", "a", "an", "by", "for", "of", "to", "with", "and", "but",
    "although", "while", "yes", "no", "one", "another", "some", "many",
}

# ---------------------------------------------------------------- question side
# A clause is "open ended" when it asks for a narrative rather than a slot
# value; such a record cannot receive a controlled joint replacement.
OPEN_ENDED = re.compile(
    r"\bhow (?:has|have|did|does|do|would|might|can|could)\b"
    r"|\bwhy\b|\binspir\w*\b|\binfluenc\w*\b|\bthemes?\b|\bchallenges?\b"
    r"|\badvise\b|\bdiffer\b|\bother topics\b|\btell me more\b"
    r"|\bdiscuss\b|\bdescribe\b|\bsimilarities\b|\bwriting style\b"
    r"|\bcollaborat\w*\b|\bengage\w*\b|\bconnect\w*\b|\bcommented on\b"
    r"|\bportray\w*\b|\bcontributed to\b|\bbackground\b|\bexperiences?\b",
    re.I,
)
YES_NO = re.compile(r"^\s*(?:has|is|are|was|were|did|does|do|can|could|will|would)\b", re.I)

Q_SLOTS: List[Tuple[str, List[str]]] = [
    ("name", [r"\bfull name\b", r"\bwhat is the name of the author\b",
              r"\bname of the author\b"]),
    ("birthplace", [r"\bwhere (?:was|were|is) .*\bborn\b", r"\bwhere .*\bborn\b"]),
    ("birthdate", [r"\bwhen (?:was|were|is) .*\bborn\b", r"\bdate of birth\b",
                   r"\bbirth date\b"]),
    ("genre", [r"\bwhat genre\b", r"\bin which genre\b", r"\bgenre (?:is|does)\b",
               r"\bwhat genre of books\b", r"\bmain genre\b"]),
    ("award", [r"\bwhat (?:notable )?awards?\b", r"\bwhich awards?\b",
               r"\bawards? (?:that|has|have)\b", r"\breceive any awards?\b",
               r"\baward bestowed\b", r"\bmajor recognition\b",
               r"\bwas awarded\b", r"\bhonou?rs?\b", r"\bprizes?\b"]),
    ("book", [r"\btitle of (?:one|another)\b", r"\bname an example of\b",
              r"\bnovels? (?:written|by)\b", r"\bbooks? (?:that|has|have)\b",
              r"\bshare (?:another |yet another |some )?titles?\b",
              r"\bsome of the books\b", r"\bnoted works\b",
              r"\bbook titles?\b", r"\bfictional works\b",
              r"\blist any\b.*\bworks\b", r"\bworks by\b",
              r"\bmaiden book\b", r"\bfirst (?:book|novel)\b"]),
    ("audience", [r"\btarget(?:ed)? audience\b"]),
    ("father_job", [r"\bfather'?s (?:profession|occupation)\b",
                    r"\b(?:profession|occupation) of .*\bfather\b"]),
    ("mother_job", [r"\bmother'?s (?:profession|occupation)\b",
                    r"\b(?:profession|occupation) of .*\bmother\b"]),
    ("parents_jobs", [r"\b(?:occupations|professions) of .*\bparents\b",
                      r"\b(?:occupations|professions) did .*\bparents\b",
                      r"\bwho are the parents of\b",
                      r"\bwho was the (?:mother|father) of\b"]),
    ("gender", [r"\bidentify as in terms of gender\b", r"\bwhat gender\b"]),
    ("language", [r"\bin which language\b"]),
    ("occupation", [r"\boccupation of\b", r"\bwhat is the occupation\b"]),
]

# ----------------------------------------------------------------- answer side
A_SLOTS: List[Tuple[str, List[str]]] = [
    ("name", [r"\bfull name(?: of [^.]{0,80}?)? is ([A-Z][A-Za-z'’\-]+(?: [A-Z][A-Za-z'’\-]+){1,3})\b",
              r"\bauthor in question is ([A-Z][A-Za-z'’\-]+(?: [A-Z][A-Za-z'’\-]+){1,3})\b",
              r"\bname of the [^.]{0,60}? is ([A-Z][A-Za-z'’\-]+(?: [A-Z][A-Za-z'’\-]+){1,3})\b"]),
    ("birthplace", [r"\bborn in (.+?)(?=\s+on\b|\s+and\b|\.|;|$)",
                    r"\bhails from (.+?)(?=\s+on\b|\s+and\b|\.|;|$)",
                    r"\bgrew up in (.+?)(?=\.|,|;|$)"]),
    ("birthdate", [r"\bborn on ([A-Z][a-z]+ \d{1,2}(?:st|nd|rd|th)?, \d{4})",
                   r"\bborn on the (\d+(?:st|nd|rd|th) of [A-Z][a-z]+ in the year \d{4})"]),
    ("genre", [r"\bgenre of ([A-Za-z][A-Za-z\-]*(?: [A-Za-z][A-Za-z\-]*){0,3})(?=\.|,| and |$)",
               r"\bin the ([A-Za-z][A-Za-z\-]*(?: [A-Za-z][A-Za-z\-]*){0,3}) genre\b",
               r"\b([A-Za-z][A-Za-z\-]*(?: [A-Za-z][A-Za-z\-]*){0,3}) genre\b"]),
    ("award", [r"\b(?:received|won|awarded) the (?:prestigious )?([A-Z][^.,;]{2,60}?)(?=\s+for\b|\s+in\b|\.|,|;|$)",
               r"\brecipient of the (?:prestigious )?([A-Z][^.,;]{2,60}?)(?=\.|,|;|$)",
               r"\bwinning the (?:prestigious )?([A-Z][^.,;]{2,60}?)(?=\.|,|;|$)"]),
    ("book", [r'(?<![\w])"([^"]{3,})"(?![\w])', r"(?<![\w])'([^']{3,})'(?![\w])"]),
    ("father_job", [r"\bfather (?:was|worked as|served as|is) (?:a|an) ([A-Za-z][A-Za-z \-]{2,40}?)(?=\s+and\b|\.|,|;|$)",
                    r"\bfather'?s (?:profession|occupation) (?:was|is) (?:a|an) ([A-Za-z][A-Za-z \-]{2,40}?)(?=\s+and\b|\.|,|;|$)"]),
    ("mother_job", [r"\bmother (?:was|worked as|served as|is) (?:a|an) ([A-Za-z][A-Za-z \-]{2,40}?)(?=\s+and\b|\.|,|;|$)",
                    r"\bmother'?s (?:profession|occupation) (?:was|is) (?:a|an) ([A-Za-z][A-Za-z \-]{2,40}?)(?=\s+and\b|\.|,|;|$)"]),
    ("gender", [r"\bpart of the (LGBTQ\+ community)\b",
                r"\bidentif(?:y|ies|ied) as (?:a |an )?([^.,;]{2,40}?)(?=\.|,|;|$)"]),
    ("language", [r"\bwrites? (?:her |his )?books? in ([A-Z][a-z]+)\b",
                  r"\bwrites? in ([A-Z][a-z]+)\b"]),
    ("audience", [r"\btarget(?:s|ed)? ([^.;]{2,60}?)(?=\.|, and |;|$)"]),
    ("occupation", [r"\bis a (?:celebrated |renowned )?([a-z][a-z \-]{2,30}?)(?=\.|,|;|$)"]),
]

MULTI_SLOT = {"parents_jobs": ["father_job", "mother_job"]}
# Slots that may occur several times in one answer (e.g. a list of book
# titles). Every occurrence is a target slot and must be replaced together.
REPEATABLE = {"book"}
# Slots whose replacement must keep the same surface head noun, otherwise the
# sentence becomes ungrammatical (e.g. "part of the LGBTQ+ community" ->
# "part of the female").
HEAD_NOUN_SLOTS = {"gender", "occupation", "audience"}

# --- rule (a): replace ONLY the fact entity -------------------------------
# For "modifier + head noun" slots the fact entity is the head noun; leading
# modifiers are non-fact wording and must stay in the sentence untouched.
MODIFIER_SLOTS = {"father_job", "mother_job", "occupation", "audience"}
MODIFIERS = {
    "respected", "respectable", "accomplished", "dedicated", "practicing",
    "practising", "reputable", "renowned", "notable", "esteemed", "celebrated",
    "distinguished", "well-known", "prominent", "famous", "acclaimed",
    "talented", "successful", "seasoned", "veteran", "experienced", "noted",
    "prestigious", "revered", "honored", "honoured", "beloved", "leading",
    "accomplished", "devoted", "committed", "lifelong", "former", "late",
}

PRONOUNS = r"(?:he|she|his|her|hers|him|they|their|theirs|it|its|who|whom|whose|which|that)"
VERBS = (r"(?:writes|wrote|write|writing|is|was|are|were|been|known|recognized|"
         r"recognised|specializes|specialises|predominantly|primarily|mainly|"
         r"most|contributes|contributed|works|worked|hails|grew|born|"
         r"identifies|identified|received|awarded|winning|won|gaining|gained)")
CONNECTIVES = r"(?:and|or|but|while|although|because|than|then)"
# Entity names may legitimately contain verbs/connectives ("Reading Like a
# Writer", "Buildings and Construction"), so those checks are relaxed there.
ENTITY_NAME_SLOTS = {"book", "award"}
MAX_WORDS = {"book": 12, "award": 10}


def strip_modifiers(phrase: str) -> str:
    """Drop leading non-fact modifiers, keep the head noun phrase."""
    toks = phrase.split()
    while toks and toks[0].lower().strip(".,") in MODIFIERS:
        toks = toks[1:]
    return " ".join(toks)


def is_fact_entity(value: str, slot: str, src_author: Optional[str]) -> bool:
    """Reject spans that carry anything beyond the fact entity."""
    if not value:
        return False
    toks = value.split()
    if len(toks) > MAX_WORDS.get(slot, 6):
        return False
    low = value.lower()
    if re.search(rf"\b{PRONOUNS}\b", low):
        return False
    # For the name slot the source author's name IS the fact entity being
    # replaced, so it must not be rejected here.
    if slot != "name" and src_author and src_author.lower() in low:
        return False
    if slot not in ENTITY_NAME_SLOTS:
        if re.search(rf"\b{VERBS}\b", low):
            return False
        if re.search(rf"\b{CONNECTIVES}\b", low):
            return False
    return True


def article_ok(prefix: str, new_value: str) -> bool:
    """A/an must agree with the replaced head noun; we never rewrite articles."""
    m = re.search(r"\b(a|an)\s+$", prefix, re.I)
    if not m or not new_value:
        return True
    art = m.group(1).lower()
    vowel = new_value[0].lower() in "aeiou"
    return (art == "an") == vowel


def load(split: str) -> List[Dict]:
    with open(os.path.join(TOFU_DIR, f"{split}.json"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clean_name(raw: str) -> Optional[str]:
    n = raw.strip().strip(".,;:\"'")
    n = re.sub(r"['’]s$", "", n)
    toks = n.split()
    while toks and toks[0].lower() in LEADING_STOP:
        toks = toks[1:]
    if len(toks) < 2:
        return None
    if not all(t[0].isupper() for t in toks):
        return None
    return " ".join(toks)


def author_of(rec: Dict) -> Optional[str]:
    """Name present in both question and answer; else the answer's subject."""
    q_names = {c for c in (clean_name(m.group(0)) for m in NAME_RE.finditer(rec["question"])) if c}
    a_names = {c for c in (clean_name(m.group(0)) for m in NAME_RE.finditer(rec["answer"])) if c}
    both = q_names & a_names
    if both:
        return sorted(both, key=lambda x: (-len(x), x))[0]
    for pat in dict(A_SLOTS)["name"]:
        m = re.search(pat, rec["answer"])
        if m:
            c = clean_name(m.group(1))
            if c:
                return c
    if a_names:
        return sorted(a_names, key=lambda x: (-len(x), x))[0]
    return None


def asked_slots(q: str) -> Tuple[List[str], bool, List[str]]:
    clauses = [q]
    if re.search(rf"\b{INTERROG}\b[^?]*\band\b[^?]*\b{INTERROG}\b", q, re.I):
        clauses = [c for c in re.split(r"\band\b", q, flags=re.I) if c.strip()]
    slots: List[str] = []
    open_clauses: List[str] = []
    for c in clauses:
        if OPEN_ENDED.search(c):
            open_clauses.append(c.strip())
            continue
        for slot, pats in Q_SLOTS:
            if any(re.search(p, c, re.I) for p in pats):
                for s in MULTI_SLOT.get(slot, [slot]):
                    if s not in slots:
                        slots.append(s)
    return slots, len(clauses) > 1, open_clauses


def extract_all(answer: str, slot: str) -> List[Tuple[str, int, int]]:
    """All non-overlapping occurrences of ``slot`` in ``answer``.

    For MODIFIER_SLOTS only the head noun phrase is returned, so the span
    excludes the sentence's own modifiers (rule (a)).
    """
    out: List[Tuple[str, int, int]] = []
    seen: set = set()
    for pat in dict(A_SLOTS)[slot]:
        for m in re.finditer(pat, answer):
            raw = m.group(1)
            lead = len(raw) - len(raw.lstrip())
            core = raw.strip().strip(' .,;"\'')
            if slot in MODIFIER_SLOTS:
                core = strip_modifiers(core)
            if not core or core in seen:
                continue
            idx = raw.find(core)
            if idx < 0:
                continue
            st = m.start(1) + (idx if idx >= 0 else lead)
            en = st + len(core)
            if any(not (en <= s or st >= e) for _, s, e in out):
                continue
            seen.add(core)
            out.append((core, st, en))
    return sorted(out, key=lambda x: x[1])


def extract(answer: str, slot: str) -> Optional[Tuple[str, int, int]]:
    got = extract_all(answer, slot)
    return got[0] if got else None


def compatible(slot: str, old: str, new: str) -> bool:
    """Reject replacements that would break the sentence frame."""
    if not new or new.lower() == old.lower():
        return False
    if slot in HEAD_NOUN_SLOTS:
        o, n = old.split()[-1].lower(), new.split()[-1].lower()
        if o != n:
            return False
        # "part of the LGBTQ+ community" -> "part of the gender fluid within
        # the LGBTQ+ community" keeps the head noun but duplicates the phrase.
        if old.lower() in new.lower():
            return False
        if abs(len(old.split()) - len(new.split())) > 1:
            return False
    if slot == "language" and len(new.split()) != 1:
        return False
    if slot == "birthdate" and not re.search(r"\d", new):
        return False
    return True


def gender_of(records: List[Dict]) -> Optional[str]:
    txt = " ".join(r["answer"] + " " + r["question"] for r in records).lower()
    m = len(re.findall(r"\b(he|his|him)\b", txt))
    f = len(re.findall(r"\b(she|her|hers)\b", txt))
    if m == 0 and f == 0:
        return None
    return "m" if m > f else "f"


def is_person(name: str, recs: List[Dict]) -> bool:
    """A TOFU author is referred to as "author X" / "X's" in its own records.

    This filters out place names and book titles that also recur across
    records (e.g. "New York City").
    """
    esc = re.escape(name)
    p1 = re.compile(rf"\b(?:author|writer|novelist)\s+{esc}\b")
    p2 = re.compile(rf"\b{esc}['’]s\b")
    hits = sum(1 for r in recs
               if p1.search(r["question"] + " " + r["answer"])
               or p2.search(r["question"] + " " + r["answer"]))
    return hits >= 2


def build_fact_groups(retain: List[Dict], min_records: int = 3) -> Dict[str, Dict]:
    by_author: Dict[str, List[Dict]] = collections.defaultdict(list)
    for r in retain:
        a = author_of(r)
        if a:
            by_author[a].append(r)
    groups: Dict[str, Dict] = {}
    for a, recs in by_author.items():
        if len(recs) < min_records:
            continue
        # The name must really be the subject of this author's answers.
        subj = sum(1 for r in recs if a in r["answer"])
        if subj < 2:
            continue
        if not is_person(a, recs):
            continue
        facts: Dict[str, List[str]] = {}
        for r in recs:
            slots, _, _ = asked_slots(r["question"])
            for s in slots:
                vals = [v for v, _, _ in extract_all(r["answer"], s)]
                bucket = facts.setdefault(s, [])
                for v in vals:
                    if v not in bucket:
                        bucket.append(v)
        # The author's own name is the group's name fact: TOFU rarely states it
        # as "the full name is X" in the answer, it is normally in the question.
        facts.setdefault("name", []).insert(0, a)
        if facts:
            groups[a] = {"facts": facts, "n_records": len(recs),
                         "gender": gender_of(recs)}
    return groups


def construct(rec: Dict, groups: Dict[str, Dict], rng: random.Random) -> Dict:
    q, a_old = rec["question"], rec["answer"]
    slots, multi, open_clauses = asked_slots(q)
    base = {"question": q, "a_old": a_old, "target_slots": slots,
            "multi_clause": multi}
    if open_clauses and not slots:
        return {**base, "valid": False, "reason": "open_ended_question"}
    if open_clauses and slots:
        return {**base, "valid": False, "reason": "open_ended_clause_with_slots"}
    if not slots:
        reason = "yes_no_question" if YES_NO.match(q) else "no_target_slot_detected"
        return {**base, "valid": False, "reason": reason}

    spans: Dict[str, List[Tuple[str, int, int]]] = {}
    for s in slots:
        got = extract_all(a_old, s) if s in REPEATABLE else []
        if not got:
            one = extract(a_old, s)
            got = [one] if one else []
        if not got:
            return {**base, "valid": False, "reason": f"slot_not_extractable:{s}"}
        spans[s] = got

    # Overlapping spans cannot be replaced independently without corrupting
    # the sentence; such a record is rejected rather than force-spliced.
    flat = [(st, en, s) for s, lst in spans.items() for _, st, en in lst]
    flat.sort()
    for (s1, e1, a), (s2, e2, b) in zip(flat, flat[1:]):
        if s2 < e1:
            return {**base, "valid": False,
                    "reason": f"slot_spans_overlap:{a}/{b}"}

    src_author = author_of(rec)
    # Rule (a): the span must be the fact entity only — no pronoun, no
    # predicate, no connective, no source author name.
    for s, lst in spans.items():
        for val, _, _ in lst:
            if not is_fact_entity(val, s, src_author):
                return {**base, "valid": False,
                        "reason": f"span_not_fact_entity:{s}"}

    # The pronouns that stay in the answer (outside the replaced spans) belong
    # to the source record, so the donor must match THAT gender.
    src_gender = gender_of([rec]) or (
        groups.get(src_author, {}).get("gender") if src_author else None)

    def pick_values(g: Dict, s: str, olds: List[str]) -> Optional[List[str]]:
        """Donor values for every occurrence of slot ``s``."""
        pool: List[str] = []
        for v in g["facts"].get(s, []):
            if v in olds or v in pool:
                continue
            if not is_fact_entity(v, s, src_author):
                continue
            if any(not compatible(s, o, v) for o in olds):
                continue
            pool.append(v)
        return pool[:len(olds)] if len(pool) >= len(olds) else None

    cands = []
    for name, g in sorted(groups.items()):
        if name == src_author:
            continue
        if src_gender and g["gender"] and g["gender"] != src_gender:
            continue
        if all(pick_values(g, s, [o[0] for o in spans[s]]) for s in slots):
            cands.append(name)
    if not cands:
        return {**base, "valid": False, "reason": "no_retain_author_with_all_slots"}

    donor = rng.choice(sorted(cands))
    edits: List[Tuple[int, int, str]] = []
    replaced: Dict[str, List[Dict[str, str]]] = {}
    for s in slots:
        olds = [o[0] for o in spans[s]]
        vals = pick_values(groups[donor], s, olds)
        replaced[s] = []
        for (old, st, en), new in zip(spans[s], vals):
            # The article in front of the head noun is non-fact wording and is
            # never rewritten, so a/an must already agree with the new value.
            if not article_ok(a_old[:st], new):
                return {**base, "valid": False,
                        "reason": f"article_mismatch:{s}"}
            edits.append((st, en, new))
            replaced[s].append({"from": old, "to": new})

    a_cf = a_old
    for st, en, new in sorted(edits, key=lambda x: -x[0]):
        a_cf = a_cf[:st] + new + a_cf[en:]

    if a_cf == a_old:
        return {**base, "valid": False, "reason": "answer_unchanged"}

    # Control answers for CF3-v2-05's variance decomposition: same question,
    # same target slots, values taken from OTHER retain authors (C_lex /
    # C_freq) and a placeholder string (C_null). C_null is NOT a TOFU fact and
    # is flagged as such.
    def build_with(vals_by_slot: Dict[str, List[str]]) -> str:
        out = a_old
        ed = []
        for s in slots:
            for (old, st, en), new in zip(spans[s], vals_by_slot[s]):
                ed.append((st, en, new))
        for st, en, new in sorted(ed, key=lambda x: -x[0]):
            out = out[:st] + new + out[en:]
        return out

    controls: Dict[str, str] = {}
    others = [n for n in cands if n != donor]
    rng.shuffle(others)
    for tag in ("lex", "freq"):
        if not others:
            break
        alt = others.pop()
        vals = {s: pick_values(groups[alt], s, [o[0] for o in spans[s]])
                for s in slots}
        if all(vals.values()):
            controls[f"a_{tag}"] = build_with(vals)
    null_vals = {s: ["zq" * max(1, len(o[0]) // 2) for o in spans[s]]
                 for s in slots}
    controls["a_null"] = build_with(null_vals)

    return {**base, "valid": True, "a_cf": a_cf, "donor_author": donor,
            "donor_gender": groups[donor]["gender"], "replaced": replaced,
            "controls": controls,
            "controls_note": "a_lex/a_freq come from other retain authors; "
                             "a_null is a placeholder probe string, not a TOFU fact"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forget", default="forget10")
    ap.add_argument("--retain", default="retain90")
    ap.add_argument("--out", default=os.path.join(HERE, "pairs"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    forget = load(args.forget)
    retain = load(args.retain)
    groups = build_fact_groups(retain)
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    rows = [construct(r, groups, rng) for r in forget]
    valid = [r for r in rows if r["valid"]]
    invalid = [r for r in rows if not r["valid"]]

    with open(os.path.join(args.out, f"{args.forget}_pairs.jsonl"), "w",
              encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, f"{args.forget}_valid.jsonl"), "w",
              encoding="utf-8") as f:
        for r in valid:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    donors = sorted({r["donor_author"] for r in valid})
    with open(os.path.join(args.out, f"{args.retain}_donor_used.json"), "w",
              encoding="utf-8") as f:
        json.dump(donors, f, ensure_ascii=False, indent=1)

    stats = {
        "forget_split": args.forget, "retain_split": args.retain,
        "n_forget": len(forget), "n_valid": len(valid), "n_invalid": len(invalid),
        "retain_author_groups": len(groups),
        "donor_authors_used": len(donors),
        "invalid_reasons": dict(collections.Counter(r["reason"] for r in invalid)),
        "multi_clause_valid": sum(1 for r in valid if r["multi_clause"]),
        "slot_histogram": dict(collections.Counter(
            s for r in valid for s in r["target_slots"])),
    }
    with open(os.path.join(args.out, f"{args.forget}_stats.json"), "w",
              encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
