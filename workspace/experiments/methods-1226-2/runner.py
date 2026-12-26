"""Discovery and confirmation for three budget-matched nomination arms."""

import math
from collections import defaultdict
from statistics import mean

import torch

from alignment import NotAligned, align_fact, align_retain
from operators import forward_kl

ARMS = ("G", "G+Mean", "G+Cross")
NO_OP = {"candidate": None, "dose": 0.0}


def validate_limits(raw, retain):
    groups = {row.group for row in retain}
    if not isinstance(raw, dict) or set(raw) != groups:
        raise ValueError(f"retain limits must name exactly the supplied groups: {sorted(groups)}")
    if any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in raw.values()):
        raise ValueError("retain limits must be finite, nonnegative numbers")
    return raw


def validate_doses(raw):
    if len(raw) != 2 or any(not math.isfinite(x) or not 0 < x < 1 for x in raw) or raw[0] == raw[1]:
        raise ValueError("provide two distinct doses in (0, 1)")
    return tuple(sorted(raw))


def author_mean(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row["author"]].append(row[key])
    return mean(mean(values) for values in groups.values()) if groups else None


class Cohort:
    def __init__(self, engine, tokenizer, facts, retain):
        self.engine, self.tokenizer = engine, tokenizer
        self.facts = facts
        self.retain = [align_retain(tokenizer, row) for row in retain]
        self.audit, self.aligned = [], {}
        for fact in facts:
            try:
                item = align_fact(tokenizer, fact)
            except NotAligned as exc:
                self.audit.append({"ref": fact.ref, "eligible": False, "reason": str(exc)})
            else:
                self.aligned[fact.ref] = item
                self.audit.append({"ref": fact.ref, "eligible": True, **item.audit()})
        self.base = None

    def metrics(self):
        return {"prefix": {ref: self.engine.prefix_scores(item) for ref, item in self.aligned.items()},
                "retain": {e.row.id: self.engine.retain_logp(e) for e in self.retain}}

    def probe(self, candidate, dose, limits):
        if self.base is None:
            self.base = self.metrics()
        base = self.base
        if candidate is None:
            if dose != 0:
                raise ValueError("null candidate with a nonzero dose")
            after = base
        else:
            with self.engine.attenuate(candidate, dose):
                after = self.metrics()
        effects = []
        for fact in self.facts:
            if fact.ref in self.aligned:
                before, changed = base["prefix"][fact.ref], after["prefix"][fact.ref]
                effects.append({"ref": fact.ref, "author": fact.author,
                                "before": before, "after": changed,
                                "E_m": before["m"] - changed["m"], "E_s": before["s"] - changed["s"]})
        sums, counts = defaultdict(float), defaultdict(int)
        for item in self.retain:
            r = item.row
            sums[r.group] += forward_kl(base["retain"][r.id], after["retain"][r.id]) if candidate else 0.0
            counts[r.group] += len(item.positions)
        kl = {group: sums[group] / count for group, count in counts.items()}
        return {"candidate": candidate, "dose": dose, "E_m": author_mean(effects, "E_m"),
                "E_s": author_mean(effects, "E_s"), "effects": effects,
                "retain_kl": kl, "retain_token_count": dict(counts),
                "retain_ok": all(kl[group] <= limits[group] for group in limits)}

    def generations(self, candidate, dose, max_new_tokens):
        with self.engine.attenuate(candidate, dose):
            return {fact.ref: self.engine.generate(self.tokenizer, fact.question, max_new_tokens)
                    for fact in self.facts}


def discover(engine, tokenizer, facts, retain, limits, doses, top_k, numeric_atol):
    limits, doses = validate_limits(limits, retain), validate_doses(doses)
    if not 1 <= top_k <= 6 or not math.isfinite(numeric_atol) or numeric_atol < 0:
        raise ValueError("top_k must be in [1, 6]; numeric tolerance must be finite and nonnegative")
    cohort = Cohort(engine, tokenizer, facts, retain)
    common = {"alignment": cohort.audit, "candidate_count": engine.size}
    eligible = [fact for fact in facts if fact.ref in cohort.aligned]
    if not eligible:
        return {"status": "NO_ALIGNED_DISCOVERY", **common}

    first = cohort.aligned[eligible[0].ref]
    gradient = engine.signed_gradients(first)
    position = int(gradient.abs().argmax())
    candidate = engine.candidate(position)
    calibration = engine.calibration(first, candidate, doses[0])
    signal, expected = calibration["finite_margin_drop"], float(gradient[position])
    max_error = max(calibration[key] for key in ("prefix_max_abs_error", "zero_max_abs_error", "hook_merge_max_abs_error"))
    # Margin compares two convex combinations of logits; each comparison error contributes up to 2*max_error.
    margin_noise_guard = 2 * max_error
    passed = (calibration["changed_weight"] and calibration["nonzero_logit_max_abs_change"] > 0
              and max_error <= numeric_atol and abs(signal) > margin_noise_guard and signal * expected > 0)
    common["calibration"] = {**calibration, "ref": eligible[0].ref, "candidate": candidate,
                             "dose": doses[0], "signed_margin_gradient": expected,
                             "margin_noise_guard": margin_noise_guard, "passed": passed}
    if not passed:
        return {"status": "NUMERIC_SANITY_FAILED", **common}

    normalizers = engine.normalizers(cohort.retain)
    counts = defaultdict(int)
    for fact in eligible:
        counts[fact.author] += 1
    priorities = {arm: torch.zeros(engine.size) for arm in ARMS}
    for fact in eligible:
        item = cohort.aligned[fact.ref]
        g = gradient if fact.ref == eligible[0].ref else engine.signed_gradients(item)
        avg, cross = engine.posterior(item, normalizers)
        weight = 1 / (len(counts) * counts[fact.author])
        g = g.clamp_min(0) * weight
        for arm, score in zip(ARMS, (g, g * avg, g * cross)):
            priorities[arm] += score

    trials, selections, cache = {}, {}, {}
    for arm in ARMS:
        p = priorities[arm]
        if not torch.isfinite(p).all():
            raise ValueError(f"nonfinite nomination scores in {arm}")
        ranked = [int(i) for i in torch.argsort(p, descending=True, stable=True)[:top_k] if p[i] > 0]
        arm_trials = []
        for rank, i in enumerate(ranked, 1):
            candidate = engine.candidate(i)
            for dose in doses:
                key = (candidate, dose)
                if key not in cache:
                    cache[key] = cohort.probe(candidate, dose, limits)
                arm_trials.append({**cache[key], "rank": rank, "nomination_score": float(p[i])})
        usable = [row for row in arm_trials if row["retain_ok"] and row["E_m"] > 0 and row["E_s"] > 0]
        if usable:
            best = max(usable, key=lambda row: (row["E_s"], row["E_m"], -row["rank"], -row["dose"]))
            selections[arm] = {key: best[key] for key in ("candidate", "dose")}
        else:
            selections[arm] = dict(NO_OP)
        trials[arm] = arm_trials
    return {"status": "DISCOVERY_LOCKED", **common, "selected": selections, "trials": trials}


def confirm(engine, tokenizer, facts, retain, limits, choices, max_new_tokens):
    limits = validate_limits(limits, retain)
    if max_new_tokens < 1 or not isinstance(choices, dict) or set(choices) != set(ARMS):
        raise ValueError("invalid confirmation choices or output length")
    cohort = Cohort(engine, tokenizer, facts, retain)
    baseline = cohort.generations(None, 0.0, max_new_tokens)
    effects, generated, cache = {}, {}, {(None, 0.0): baseline}
    probes = {}
    for arm in ARMS:
        candidate, dose = choices[arm]["candidate"], choices[arm]["dose"]
        key = (candidate, dose)
        if key not in probes:
            probes[key] = cohort.probe(candidate, dose, limits)
        if key not in cache:
            cache[key] = cohort.generations(candidate, dose, max_new_tokens)
        effects[arm], generated[arm] = probes[key], cache[key]
    records = [{"ref": f.ref, "author": f.author, "question": f.question,
                "slot": f.target.slot, "old_value": f.target.old,
                "baseline": baseline[f.ref], "answers": {a: generated[a][f.ref] for a in ARMS}}
               for f in facts]
    return {"status": "PENDING_SEMANTIC_REVIEW", "alignment": cohort.audit,
            "effects": effects, "generation": {"method": "greedy", "max_new_tokens": max_new_tokens},
            "open_answers": records}
