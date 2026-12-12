"""A deliberately small, fully-exposed Transformer.

Design constraints that come from the proposals, not from convenience:

* **Per-layer hidden states must be addressable.** CF3-v2-01 needs per-layer
  MLP-output gating, CF3-v2-03 needs a per-layer margin trajectory with a
  residual-scale knob, CF3-v2-05 needs per-layer projections. So the forward
  pass returns the hidden state *after* every block.
* **``P_commit`` = last question token.** Because the model is causal, hidden
  states on ``1..T_q`` are identical for ``Z_old`` and ``Z_cf``. That invariant
  is a design premise of the whole batch, so it must hold exactly -- which it
  does here since prefixes are byte-identical.
* **The unembedding is tied to the embedding** (``tie_embeddings``). CF3-v2-03
  explicitly requires knowing the tying status before trusting a raw logit
  lens; here we fix it to tied so the untied-model caveat cannot bite.
* **Attention output is exposed per layer** so a method can hook it, though
  none of the current five needs it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyConfig:
    vocab_size: int
    n_layers: int = 4
    d_model: int = 64
    n_heads: int = 4
    d_mlp: int = 128
    max_len: int = 128
    tie_embeddings: bool = True
    dropout: float = 0.0


class Block(nn.Module):
    """Pre-LN block. Kept explicit so methods can reach inside it."""

    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp_fc = nn.Linear(cfg.d_model, cfg.d_mlp)
        self.mlp_proj = nn.Linear(cfg.d_mlp, cfg.d_model)
        # Optional low-rank adapters, installed by methods that need them.
        # Kept as explicit attributes (rather than swapping nn.Linear) because
        # nn.MultiheadAttention reads ``out_proj.weight`` directly.
        self.attn_lora: Optional[nn.Module] = None
        self.mlp_lora: Optional[nn.Module] = None

    def mlp(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp_proj(F.gelu(self.mlp_fc(h)))

    def forward(
        self,
        h: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        mlp_gate: Optional[torch.Tensor] = None,
        residual_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (h_out, mlp_output).

        ``mlp_gate``       : [B, 1, d] multiplicative gate on the MLP branch
                             (CF3-v2-01 commitments-layer gating).
        ``residual_scale`` : scalar/[...] scale on the residual increment
                             (CF3-v2-03 alpha).
        """
        ln = self.ln1(h)
        a, _ = self.attn(ln, ln, ln, attn_mask=attn_mask)
        if self.attn_lora is not None:
            a = a + self.attn_lora(ln)
        res = a if residual_scale is None else residual_scale * a
        h = h + res
        m = self.mlp(self.ln2(h))
        if self.mlp_lora is not None:
            m = m + self.mlp_lora(self.ln2(h))
        if mlp_gate is not None:
            m = mlp_gate * m
        res = m if residual_scale is None else residual_scale * m
        h = h + res
        return h, m


class TinyTransformer(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        # MultiheadAttention expects True == "not allowed".
        return torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        gates: Optional[Dict[int, torch.Tensor]] = None,
        residual_scales: Optional[Dict[int, torch.Tensor]] = None,
        return_hidden: bool = True,
        return_mlp: bool = False,
    ):
        """Forward pass.

        ``gates``           : layer index -> [B,1,d] MLP gate (CF3-v2-01)
        ``residual_scales`` : layer index -> scalar residual scale (CF3-v2-03)

        Returns ``logits`` ([B,T,V]); if ``return_hidden`` also
        ``hidden`` -- a list of length ``n_layers + 1`` where ``hidden[0]`` is
        the embedding output and ``hidden[l]`` is the output of block ``l-1``.
        Hidden states are NOT final-LN'd, matching the "residual stream" reading
        used by every probe in ``common.probe``.
        """
        B, T = input_ids.shape
        assert T <= self.cfg.max_len, f"seq len {T} > max_len {self.cfg.max_len}"
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        if attn_mask is None:
            attn_mask = self._causal_mask(T, input_ids.device)

        hidden: List[torch.Tensor] = [h] if return_hidden else []
        mlps: List[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            g = None if gates is None else gates.get(i)
            s = None if residual_scales is None else residual_scales.get(i)
            h, m = blk(h, attn_mask=attn_mask, mlp_gate=g, residual_scale=s)
            if return_hidden:
                hidden.append(h)
            if return_mlp:
                mlps.append(m)

        logits = self.head(self.ln_f(h))
        out = {"logits": logits}
        if return_hidden:
            out["hidden"] = hidden
        if return_mlp:
            out["mlps"] = mlps
        return out

    # ------------------------------------------------------------------ utils
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)
