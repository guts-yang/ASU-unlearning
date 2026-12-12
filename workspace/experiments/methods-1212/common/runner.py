"""Run recorder: the three sidecar files every run must emit.

``result.json`` always carries the same top-level keys so a batch-wide reader
can aggregate across methods:

    method, method_title, status, steps_completed, gate, metrics, notes,
    evidence_level, claim_level, validation_status

``status`` is one of:
    DIAGNOSTIC_KILL  -- the pre-registered gate failed; zero training steps.
    RAN              -- training ran; ``metrics`` has post-training readouts.
    ERROR            -- an exception was caught (see ``notes``).
"""

from __future__ import annotations

import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from .config import RunConfig, dump_json, provenance


class GateFailed(Exception):
    """Raised by a method's gate to abort before any optimiser step."""


class RunRecorder:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.out_dir: Path = cfg.out_dir()
        self.gate: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}
        self.notes: Dict[str, Any] = {}
        self.status = "PENDING"
        self.steps_completed = 0
        dump_json(cfg.to_dict(), self.out_dir / "resolved_config.json")
        dump_json(provenance(cfg, self.out_dir), self.out_dir / "provenance.json")

    # ------------------------------------------------------------- gate API
    def record_gate(self, **kwargs: Any) -> None:
        self.gate.update(kwargs)

    def require(self, condition: bool, reason: str) -> None:
        """Abort the run before training if ``condition`` is False."""
        if not condition:
            self.gate["failed_reason"] = reason
            raise GateFailed(reason)

    # ---------------------------------------------------------- metric API
    def record_metrics(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            self.metrics[k] = _serialisable(v)

    def record_note(self, **kwargs: Any) -> None:
        self.notes.update(kwargs)

    # ------------------------------------------------------------ lifecycle
    @contextmanager
    def life(self):
        try:
            yield self
        except GateFailed as e:
            self.status = "DIAGNOSTIC_KILL"
            self.steps_completed = 0
            self.notes["kill_reason"] = str(e)
            self.notes.setdefault(
                "interpretation",
                "Pre-registered gate failed; zero optimiser steps were taken. "
                "This is a wiring/leverage check, not a scientific result.",
            )
        except Exception as e:  # noqa: BLE001
            self.status = "ERROR"
            self.notes["error"] = f"{type(e).__name__}: {e}"
            self.notes["traceback"] = traceback.format_exc()
        finally:
            if self.status == "PENDING":
                self.status = "RAN"
            self.write()

    def write(self) -> None:
        payload = {
            "method": self.cfg.method,
            "method_title": self.cfg.method_title,
            "profile": self.cfg.profile,
            "status": self.status,
            "steps_completed": self.steps_completed,
            "gate": self.gate,
            "metrics": self.metrics,
            "notes": self.notes,
            "evidence_level": "mechanism-based",
            "claim_level": False,
            "validation_status": "not-run",
            "out_dir": str(self.out_dir),
        }
        dump_json(payload, self.out_dir / "result.json")
        self.summary_path = self.out_dir / "SUMMARY.md"
        self.summary_path.write_text(self.markdown_summary(payload), encoding="utf-8")

    def markdown_summary(self, payload: Dict[str, Any]) -> str:
        lines = [
            f"# {payload['method']} -- {payload['method_title']}",
            "",
            f"- profile: `{payload['profile']}`",
            f"- status: **{payload['status']}**",
            f"- steps_completed: {payload['steps_completed']}",
            "- evidence_level: `mechanism-based`, claim_level: `false`, "
            "validation_status: `not-run`",
            "",
            "## Gate",
            "",
        ]
        for k, v in payload["gate"].items():
            lines.append(f"- `{k}`: {v}")
        lines += ["", "## Metrics", ""]
        for k, v in payload["metrics"].items():
            lines.append(f"- `{k}`: {v}")
        if payload["notes"]:
            lines += ["", "## Notes", ""]
            for k, v in payload["notes"].items():
                lines.append(f"- `{k}`: {v}")
        lines += [
            "",
            "---",
            "",
            "Tiny self-contained run. Verifies mechanism wiring and the "
            "pre-registered gate on a synthetic fact world. Not a scientific "
            "result; do not cite the numbers.",
        ]
        return "\n".join(lines) + "\n"


def _serialisable(v: Any) -> Any:
    try:
        import torch

        if isinstance(v, torch.Tensor):
            if v.numel() == 1:
                return float(v.detach().cpu())
            return [float(x) for x in v.detach().cpu().flatten()]
    except Exception:
        pass
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_serialisable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _serialisable(x) for k, x in v.items()}
    return str(v)
