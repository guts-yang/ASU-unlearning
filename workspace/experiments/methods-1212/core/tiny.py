"""Tiny causal LM with ASU-style attention temperature (CPU synthetic chain only).

Attention convention follows ``open-unlearning/src/my_models/my_llama.py`` (eager
path): scores are divided by ``tau * sqrt(d_head)`` *before* the softmax, and only
in the layers listed in ``layers_id`` (``None`` = all layers). ``attention_temp``
``None`` and ``1.0`` both leave the model unmodified.

Stand-in, NOT a model of Llama: every block reads the same input embedding ``x0``
for its attention and its outputs are summed into the residual stream, so a
layer's attention depends only on the input tokens and that layer's ``tau``.
``tests/test_core.py::test_layers_id_is_respected`` pins exactly this
(smoothing layer 0 must leave layer-1 attention unchanged). Nothing computed on
this model is evidence about forgetting.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class TinyConfig:
    vocab_size: int = 64
    d_model: int = 32
    n_layer: int = 2
    n_head: int = 4
    n_pos: int = 16


class _Block(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.n_head, self.d_head = cfg.n_head, cfg.d_model // cfg.n_head
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model), nn.GELU(), nn.Linear(4 * cfg.d_model, cfg.d_model)
        )

    def forward(self, x0, tau):
        b, t, d = x0.shape
        q, k, v = self.qkv(self.ln1(x0)).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.n_head, self.d_head).transpose(1, 2) for z in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        if tau is not None and tau != 1.0:
            scores = scores / tau
        causal = torch.ones(t, t, dtype=torch.bool, device=x0.device).tril()
        attn = scores.masked_fill(~causal, float("-inf")).softmax(-1)
        h = self.proj((attn @ v).transpose(1, 2).reshape(b, t, d))
        return h + self.mlp(self.ln2(h)), attn


class TinyCausalLM(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.n_pos, cfg.d_model)
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, ids, attention_temp=None, layers_id=None, return_attn=False):
        x0 = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        h, attns = x0, []
        for idx, block in enumerate(self.blocks):
            out, attn = block(x0, attention_temp if (layers_id is None or idx in layers_id) else None)
            h = h + out
            attns.append(attn)
        logits = self.head(self.ln_f(h))
        return (logits, attns) if return_attn else logits


def clone_frozen(model: nn.Module) -> nn.Module:
    """Frozen copy used as the teacher (theta_T = theta_0): eval mode, no grads."""
    frozen = copy.deepcopy(model).eval()
    for p in frozen.parameters():
        p.requires_grad_(False)
    return frozen
