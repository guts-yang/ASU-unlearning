"""Selected method for batch 1212 (rank 1): A01 support-admissible teacher."""
from __future__ import annotations

import torch

from core import teacher

NAME = "A01"
TITLE = "支持集可采纳教师（Support-Admissible Teacher）"


def build_forget_target(frozen_teacher, input_ids, tau: float, k: int,
                        layers_id=None, attention_mask=None, mask=None):
    """Return (target_log_probs, support, gate metrics).

    Two teacher forwards are needed here, but in a real run the base forward can
    be cached offline: support depends only on the frozen teacher, the data and
    the fixed gold prefixes, never on the student.
    """
    base_lp = teacher.log_probs(frozen_teacher, input_ids, tau=None,
                                layers_id=layers_id, attention_mask=attention_mask)
    tau_lp = teacher.log_probs(frozen_teacher, input_ids, tau=tau,
                               layers_id=layers_id, attention_mask=attention_mask)
    support = teacher.topk_support(base_lp, k)
    target_lp, _z = teacher.sat_target(tau_lp, support)
    metrics = teacher.gate_metrics(tau_lp, base_lp, support, mask=mask)
    return target_lp, support, metrics


def reference_target(frozen_teacher, input_ids, tau: float, layers_id=None,
                     attention_mask=None):
    """ASU baseline target: the smoothed teacher with full support."""
    return teacher.log_probs(frozen_teacher, input_ids, tau=tau,
                             layers_id=layers_id, attention_mask=attention_mask)


def meta() -> dict:
    return {"name": NAME, "title": TITLE, "claim_level": False}
