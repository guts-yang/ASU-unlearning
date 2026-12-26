"""Shared, dependency-free records for the CF3 development/evaluation boundary."""
import json
import re
import unicodedata

DEV_SCHEMA = "CF3_R02_DEVELOPMENT_V1"
EVAL_SCHEMA = "CF3_R01_EVALUATION_ONLY_V1"
PROTECTION_GROUPS = frozenset({"same_relation", "same_value", "donor", "independent_retain"})


def normal(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def contains(text, value):
    value = normal(value)
    return bool(value) and f" {value} " in f" {normal(text)} "


def checked_span(answer, bounds):
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
            or any(type(x) is not int for x in bounds)):
        raise ValueError("span must be a pair of integer character offsets")
    lo, hi = bounds
    if not (0 <= lo < hi <= len(answer)) or not normal(answer[lo:hi]):
        raise ValueError(f"invalid answer span {bounds!r}")
    return lo, hi


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_new(path, payload):
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)
