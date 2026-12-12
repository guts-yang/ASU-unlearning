"""Minimal causal LM with an ASU-compatible attention temperature.

Mirrors the properties that matter for the ASU baseline:
  * the temperature divides attention logits *before* the softmax;
  * ``layers_id`` restricts which layers receive it, and an empty list means
    "all layers" (ASU.py:13).

This is a synthetic stand-in for the 1B Llama used in real runs. It exists only
so the wiring and the pre-registered gate can be exercised on CPU.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyConfig:
    vocab_size: int = 64
    d_model: int = 32
    n_layer: int = 2
    n_head: int = 4
    n_pos: int = 16


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class TinyAttention(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, attention_temp=None, key_pad=None):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        if attention_temp is not None and attention_temp != 1.0:
            scores = scores / attention_temp
        keep = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        keep = keep.unsqueeze(0).unsqueeze(0).expand(b, self.n_head, t, t).clone()
        if key_pad is not None:
            keep = keep & key_pad[:, None, None, :]
        scores = scores.masked_fill(~keep, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.proj(out), attn


class TinyBlock(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = TinyAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.fc2 = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, x, attention_temp=None, key_pad=None):
        a, attn = self.attn(self.ln1(x), attention_temp, key_pad)
        x = x + a
        h = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h)))
        return x, attn


class TinyCausalLM(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.n_pos, cfg.d_model)
        self.blocks = nn.ModuleList([TinyBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, input_ids, attention_temp=None, layers_id=None,
                attention_mask=None, return_attn=False):
        # Mirrors ASU.py:13 -- an empty list means "all layers", not "no layer".
        if layers_id is not None and len(layers_id) == 0:
            layers_id = None
        b, t = input_ids.shape
        h = self.embed(input_ids) + self.pos(torch.arange(t, device=input_ids.device))
        key_pad = None if attention_mask is None else attention_mask.bool()
        attns = []
        for idx, block in enumerate(self.blocks):
            use_temp = attention_temp if (layers_id is None or idx in layers_id) else None
            h, attn = block(h, use_temp, key_pad)
            attns.append(attn)
        logits = self.lm_head(self.ln_f(h))
        if return_attn:
            return logits, attns
        return logits


def clone_frozen(model: nn.Module) -> nn.Module:
    """Frozen reference copy: the ASU teacher (theta_T = theta_0, stop-grad)."""
    frozen = copy.deepcopy(model)
    frozen.eval()
    for p in frozen.parameters():
        p.requires_grad_(False)
    return frozen
