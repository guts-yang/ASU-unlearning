"""Config loading with profiles, dotted overrides and path resolution."""
from __future__ import annotations

import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_CONFIG = ROOT / "configs" / "base.json"

# Profile deltas are applied on top of the method config, then on top of base.
PROFILES = {
    "tiny": {
        "model": {"backend": "tiny", "peft": False, "dtype": "float32", "tiny_vocab": 256,
                  "tiny_width": 32, "tiny_layers": 4},
        "data": {"synthetic": True, "synthetic_subjects": 8, "synthetic_relations": 4,
                 "max_pairs": 6, "max_len": 48, "eval_samples": 4, "generation_samples": 1,
                 "generation_tokens": 4, "retain_cache_size": 8, "cache_full_sequence": True},
        "layers": [1, 2, 3, 4],
        "training": {"steps": 2, "batch_size": 2, "log_every": 1, "checkpoint_every": 0},
        "projection": {"steps": 2, "outer_steps": 1},
        "evaluation": {"probe_samples": 8, "probe_epochs": 4, "relearning_steps": 1,
                       "relearning_samples": 2},
        "method": {"strict_gate": False},
    },
    "smoke": {
        "data": {"max_pairs": 8, "eval_samples": 4, "generation_samples": 1,
                 "generation_tokens": 8, "retain_cache_size": 8},
        "training": {"steps": 2, "batch_size": 1, "log_every": 1, "checkpoint_every": 0},
        "evaluation": {"probe_samples": 8, "probe_epochs": 10, "relearning_steps": 1,
                       "relearning_samples": 2},
        "method": {"strict_gate": False},
    },
    "pilot": {},
    "full": {
        "data": {"max_pairs": 400, "retain_cache_size": 128, "eval_samples": 400,
                 "generation_samples": 16},
        "training": {"steps": 600, "batch_size": 2},
    },
}


def _merge(dst, src):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _merge(dst[key], value)
        else:
            dst[key] = copy.deepcopy(value)
    return dst


def _parse_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_override(cfg, expression):
    key, raw = expression.split("=", 1)
    node = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = _parse_value(raw)
    return cfg


def load_config(method_config=None, profile="pilot", overrides=None):
    cfg = json.loads(Path(BASE_CONFIG).read_text(encoding="utf-8"))
    if method_config is not None:
        _merge(cfg, json.loads(Path(method_config).read_text(encoding="utf-8")))
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile}; expected one of {sorted(PROFILES)}")
    _merge(cfg, PROFILES[profile])
    cfg["profile"] = profile
    for expression in overrides or []:
        apply_override(cfg, expression)
    return cfg


def resolve_paths(cfg):
    """Resolve data/model root relative to repo root when the path is relative."""
    for section, keys in (("data", ("root", "pairs_file")), ("model", ("path",))):
        block = cfg.get(section, {})
        for key in keys:
            value = block.get(key)
            if isinstance(value, str) and value and not Path(value).is_absolute():
                block[key] = str((ROOT / value).resolve())
    return cfg
