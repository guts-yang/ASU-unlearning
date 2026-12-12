"""Run configuration and device resolution.

Every run writes three sidecar files next to its ``result.json``:

* ``resolved_config.json`` -- the fully-expanded config actually used
* ``provenance.json``      -- environment, git state, argv, timestamps
* ``result.json``          -- status + metrics + gate decision

The batch convention (inherited from the previous ``methods-XXXX`` batch and
from A01) is:

    methods-1212/runs/<method>-<profile>-<UTCSTAMP>/
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch


REPO_ROOT = Path(__file__).resolve().parents[4]
EXPERIMENTS_ROOT = REPO_ROOT / "workspace" / "experiments"


def resolve_device(preferred: str = "auto") -> torch.device:
    """Resolve a torch device, degrading gracefully MPS -> CPU."""
    if preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(preferred)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if dev.type == "mps" and not (
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    ):
        return torch.device("cpu")
    return dev


def utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


@dataclass
class ModelCfg:
    n_layers: int = 4
    d_model: int = 64
    n_heads: int = 4
    d_mlp: int = 128
    max_len: int = 128
    tie_embeddings: bool = True


@dataclass
class DataCfg:
    n_subjects: int = 24
    n_relations: int = 6
    n_answers: int = 32
    n_retain_relations: int = 3
    seed: int = 0
    n_pairs_main: int = 40
    n_pairs_control: int = 40


@dataclass
class TrainCfg:
    # Filled by each method; these are only the shared defaults.
    steps: int = 40
    lr: float = 3e-3
    batch_size: int = 8
    # Weights are per-method; kept here so they land in resolved_config.json.
    weights: Dict[str, float] = field(default_factory=dict)


@dataclass
class RunConfig:
    """Top-level config object shared by all five methods."""

    method: str = "base"
    method_title: str = ""
    profile: str = "tiny"
    device: str = "auto"
    seed: int = 0
    # Relative to the repository root; kept as str so it serialises cleanly.
    out_root: str = "workspace/experiments/methods-1212/runs"
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    # Method-specific hyper-parameters live here so every method shares one
    # serialisation path.
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def out_dir(self) -> Path:
        base = REPO_ROOT / self.out_root
        name = f"{self.method}-{self.profile}-{utc_stamp()}"
        d = base / name
        # Collision-safe even for two runs within the same second.
        k = 1
        while d.exists():
            d = base / f"{name}-{k}"
            k += 1
        d.mkdir(parents=True, exist_ok=True)
        return d


def _git_state() -> Dict[str, Any]:
    def run(args):
        try:
            out = subprocess.run(
                args,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=10,
            )
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception:
            return None

    return {
        "head": run(["git", "rev-parse", "HEAD"]),
        "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(run(["git", "status", "--porcelain"])),
    }


def provenance(cfg: RunConfig, out_dir: Path) -> Dict[str, Any]:
    dev = resolve_device(cfg.device)
    return {
        "generated_utc": utc_stamp(),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "out_dir": str(out_dir),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        ),
        "resolved_device": str(dev),
        "git": _git_state(),
        "transformers_available": _has_transformers(),
        "note": (
            "Self-contained tiny run: no external LLM checkpoint, no "
            "HuggingFace dependency. Used to verify mechanism wiring and the "
            "pre-registered gate, NOT to produce scientific evidence."
        ),
    }


def _has_transformers() -> bool:
    try:
        import transformers  # noqa: F401

        return True
    except Exception:
        return False


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
        f.write("\n")
