"""Edge-class attention temperature for HF Llama (eager path), transformers 4.46.x.

Scores s_qk of the selected layers are multiplied by `inv[b,0,q,k]` (= 1/tau_e on the selected edge set, 1 elsewhere)
BEFORE the causal mask is added and BEFORE softmax.  With `inv == 1/tau` everywhere this is exactly the official
ASU attention temperature `Q K^T / (tau sqrt(d))` (my_llama.py) -- the invariant is a hard gate (PROBE_SPEC section 4).

Edge classes (a = index of the first answer token; decoding rows D = {q >= a-1}, i.e. the rows whose NEXT token is
in the answer span S_f):
    all        every edge                                  (== ASU)
    dp         q in D, k <  a    decoding row reads prompt keys (retrieval edges)
    da         q in D, k >= a    decoding row reads generated-answer keys (continuation edges)
    pp         q <  a-1          prompt-internal encoding rows
    dp_nolast  q >= a, k < a     `dp` without the row q = a-1
"""
from __future__ import annotations

import math
import types
from typing import Iterable, Optional

import torch
import torch.nn as nn

EDGE_KINDS = ("all", "dp", "da", "pp", "dp_nolast")


def edge_mask(kind: str, a: torch.Tensor, T: int, row_keep: Optional[torch.Tensor] = None) -> torch.Tensor:
    """bool [B,T,T]; True where the temperature applies.  `a`: LongTensor [B] (first answer token index)."""
    if kind not in EDGE_KINDS:
        raise ValueError(f"unknown edge kind {kind!r}")
    dev = a.device
    q = torch.arange(T, device=dev)[None, :, None]
    k = torch.arange(T, device=dev)[None, None, :]
    a_ = a[:, None, None]
    dec = q >= (a_ - 1)
    if kind == "all":
        m = torch.ones(a.shape[0], T, T, dtype=torch.bool, device=dev)
    elif kind == "dp":
        m = dec & (k < a_)
    elif kind == "da":
        m = dec & (k >= a_)
    elif kind == "pp":
        m = (~dec) & (k <= q)
    else:  # dp_nolast
        m = (q >= a_) & (k < a_)
    if row_keep is not None:
        m = m & row_keep[:, :, None]
    return m


def inv_scale(kind: str, a: torch.Tensor, T: int, tau: float, row_keep: Optional[torch.Tensor] = None,
              dtype=torch.float32) -> torch.Tensor:
    """[B,1,T,T] multiplicative factor on attention scores."""
    m = edge_mask(kind, a, T, row_keep)
    inv = torch.where(m, torch.tensor(1.0 / float(tau), dtype=dtype, device=a.device),
                      torch.tensor(1.0, dtype=dtype, device=a.device))
    return inv[:, None]


def _edge_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                  output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None, **kwargs):
    """Copy of LlamaAttention.forward (eager, no KV cache, pretraining_tp==1) with an extra score factor."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
    bsz, q_len, _ = hidden_states.size()
    q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    if position_embeddings is None:
        cos, sin = self.rotary_emb(v, position_ids)
    else:
        cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = repeat_kv(k, self.num_key_value_groups)
    v = repeat_kv(v, self.num_key_value_groups)
    scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
    scores = scores * self._edge_inv.to(scores.dtype)
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, :, : k.shape[-2]]
    w = nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(w, v).transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
    out = self.o_proj(out)
    return out, (w if output_attentions else None), past_key_value


class EdgeTemperature:
    """Context manager: patch the selected decoder layers' attention with a per-batch edge factor `inv` [B,1,T,T]."""

    def __init__(self, model, inv: torch.Tensor, layers: Optional[Iterable[int]] = None):
        self.model, self.inv = model, inv
        n = model.config.num_hidden_layers
        self.layers = sorted(range(n) if layers is None else set(int(l) for l in layers))
        self._patched = []

    def __enter__(self):
        for l in self.layers:
            att = self.model.model.layers[l].self_attn
            att._edge_inv = self.inv
            att.forward = types.MethodType(_edge_forward, att)
            self._patched.append(att)
        return self

    def __exit__(self, *exc):
        for att in self._patched:
            if "forward" in att.__dict__:
                del att.__dict__["forward"]
            if hasattr(att, "_edge_inv"):
                del att._edge_inv
        self._patched = []
        return False
