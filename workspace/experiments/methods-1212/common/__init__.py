"""Shared infrastructure for the methods-1212 experiment batch.

This package is deliberately dependency-light: pure PyTorch, no ``transformers``
and no HuggingFace tokenizer. Everything (tokenizer, model, data) is small
enough to run on a laptop CPU/MPS in a few seconds, so that each method's
mechanism and its pre-registered gate can be executed end-to-end as a
wiring/leverage check.

Nothing here is a scientific result. See ``README.md``.
"""

from .config import RunConfig, resolve_device  # noqa: F401
from .tokenizer import CharTokenizer  # noqa: F401
from .model import TinyTransformer, TinyConfig  # noqa: F401
from .data import build_fact_world, FactWorld, CounterfactualPair  # noqa: F401
from .probe import (  # noqa: F401
    answer_first_token_ids,
    commit_margin,
    layer_logit_margin_trajectory,
    delta_energy_by_layer,
    capture_hidden,
)
from .runner import RunRecorder  # noqa: F401
