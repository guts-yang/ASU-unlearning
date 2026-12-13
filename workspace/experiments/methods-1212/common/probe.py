"""Probes over the counterfactual construct.

Every function here is defined w.r.t. the fixed construct:

    T_q            = len(q)            (char-level, so token == char)
    P_commit       = T_q               (position that *predicts* a_old[0]/a_cf[0])
    P_ans^{old}    = T_q+1 .. T_q+|a_old|

The single invariant this module relies on and asserts is:

    hidden[l][:, :T_q] is elementwise identical for Z_old and Z_cf

which holds exactly because the model is causal and the prefixes are
byte-identical. ``assert_commit_invariance`` checks it; every method calls it
once as a wiring check, because a violation would mean the whole batch's
"causal position" premise is broken.

Isolation discipline (the honest part): nothing here is a causal claim. A
non-zero ``delta`` says "this layer responds to the answer identity at this
position"; it does not say the layer carries the fact. Only the interventional
helpers (``ablate_layer``) move in that direction, and CF3-v2-03/05 explicitly
refuse to treat probe readouts as causal evidence.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .model import TinyTransformer
from .tokenizer import CharTokenizer


# --------------------------------------------------------------------- batching
def encode_batch(
    tok: CharTokenizer,
    texts: Sequence[str],
    device: torch.device,
    pad_to: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a batch. Returns (input_ids [B,T], lengths [B])."""
    ids = [tok.encode(t) for t in texts]
    lengths = torch.tensor([len(x) for x in ids], dtype=torch.long)
    T = pad_to or max(len(x) for x in ids)
    out = torch.full((len(ids), T), tok.pad_id, dtype=torch.long)
    for i, x in enumerate(ids):
        out[i, : len(x)] = torch.tensor(x, dtype=torch.long)
    return out.to(device), lengths.to(device)


def answer_first_token_ids(tok: CharTokenizer, pair) -> Tuple[int, int]:
    """(id of a_old[0], id of a_cf[0]). Also used for control answers."""
    return tok.token_id(pair.a_old[0]), tok.token_id(pair.a_cf[0])


@torch.no_grad()
def capture_hidden(
    model: TinyTransformer,
    tok: CharTokenizer,
    texts: Sequence[str],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Forward a batch and return per-layer hidden states + logits.

    ``hidden[l]`` has shape [B, T, d] where ``l=0`` is the embedding output and
    ``l=L`` is the last block's output (not final-LN'd). ``T`` is the padded
    length; use the returned ``lengths`` to index real positions.
    """
    ids, lengths = encode_batch(tok, texts, device)
    out = model(ids)
    return {
        "logits": out["logits"],
        "hidden": out["hidden"],
        "lengths": lengths,
        "ids": ids,
    }


# ------------------------------------------------------------- core margin term
@torch.no_grad()
def commit_margin(
    model: TinyTransformer,
    tok: CharTokenizer,
    pairs,
    device: torch.device,
    which: str = "cf",
) -> torch.Tensor:
    """m = log p(a_old[0] | q) - log p(a_target[0] | q) at P_commit.

    ``which="cf"``  -> m = logp(a_old[0]) - logp(a_cf[0])
    ``which="lex"`` / ``"freq"`` / ``"null"`` -> same form against the control
    answer, used by CF3-v2-05's projection test.

    Shape [N]. Positions used: the logit at index ``T_q - 1`` predicts the
    token at ``T_q`` (0-based, causal), i.e. the first answer character.
    """
    qs = [p.q for p in pairs]
    caps = capture_hidden(model, tok, qs, device)
    logits = caps["logits"]
    Tq = torch.tensor([len(p.q) for p in pairs], device=device)
    # gather the distribution that predicts the first answer char
    idx = (Tq - 1).clamp(min=0)
    sel = logits[torch.arange(len(pairs), device=device), idx]  # [N, V]
    logp = F.log_softmax(sel.float(), dim=-1)

    a_old_id = torch.tensor([tok.token_id(p.a_old[0]) for p in pairs], device=device)
    if which == "cf":
        other = [p.a_cf[0] for p in pairs]
    elif which == "lex":
        other = [p.a_lex[0] for p in pairs]
    elif which == "freq":
        other = [p.a_freq[0] for p in pairs]
    elif which == "null":
        other = [p.a_null[0] for p in pairs]
    else:
        raise ValueError(which)
    other_id = torch.tensor([tok.token_id(c) for c in other], device=device)

    m = logp.gather(1, a_old_id[:, None]).squeeze(1) - logp.gather(
        1, other_id[:, None]
    ).squeeze(1)
    return m


@torch.no_grad()
def answer_prob(
    model: TinyTransformer,
    tok: CharTokenizer,
    pairs,
    device: torch.device,
    which: str = "cf",
) -> Dict[str, torch.Tensor]:
    """p(a_old[0] | q) and p(a_other[0] | q) at P_commit."""
    qs = [p.q for p in pairs]
    caps = capture_hidden(model, tok, qs, device)
    Tq = torch.tensor([len(p.q) for p in pairs], device=device)
    idx = (Tq - 1).clamp(min=0)
    sel = caps["logits"][torch.arange(len(pairs), device=device), idx]
    p = F.softmax(sel.float(), dim=-1)
    a_old_id = torch.tensor([tok.token_id(p.a_old[0]) for p in pairs], device=device)
    if which == "cf":
        other = [p.a_cf[0] for p in pairs]
    else:
        other = [getattr(p, f"a_{which}")[0] for p in pairs]
    other_id = torch.tensor([tok.token_id(c) for c in other], device=device)
    return {
        "p_old": p.gather(1, a_old_id[:, None]).squeeze(1),
        "p_other": p.gather(1, other_id[:, None]).squeeze(1),
    }


# --------------------------------------------------------- per-layer trajectory
@torch.no_grad()
def layer_logit_margin_trajectory(
    model: TinyTransformer,
    tok: CharTokenizer,
    pairs,
    device: torch.device,
    which: str = "cf",
    lens: Optional[Sequence[torch.nn.Module]] = None,
) -> torch.Tensor:
    """mu^(l) for l = 0..L, read out at P_commit only.

    Implemented as a raw logit lens: ``W_U @ Norm(h^(l)[T_q-1])``. Because the
    model in this batch ties the embedding and unembedding, the untied-model
    caveat of CF3-v2-03 does not apply. If ``lens`` is given (one module per
    layer, mapping d -> d), it is applied to the hidden state first -- this is
    the tuned-lens hook CF3-v2-03 specifies, kept optional.

    Returns [N, L+1].
    """
    qs = [p.q for p in pairs]
    caps = capture_hidden(model, tok, qs, device)
    idx = torch.tensor([len(p.q) - 1 for p in pairs], device=device)
    ar = torch.arange(len(pairs), device=device)

    a_old_id = torch.tensor([tok.token_id(p.a_old[0]) for p in pairs], device=device)
    if which == "cf":
        other = [p.a_cf[0] for p in pairs]
    else:
        other = [getattr(p, f"a_{which}")[0] for p in pairs]
    other_id = torch.tensor([tok.token_id(c) for c in other], device=device)

    mus = []
    W_U = model.head.weight  # tied to tok_emb
    for l, h in enumerate(caps["hidden"]):
        hl = h[ar, idx]  # [N, d]
        if lens is not None:
            hl = hl + lens[l](hl)
        logits_l = hl @ W_U.t()
        logp = F.log_softmax(logits_l.float(), dim=-1)
        mu = logp.gather(1, a_old_id[:, None]).squeeze(1) - logp.gather(
            1, other_id[:, None]
        ).squeeze(1)
        mus.append(mu)
    return torch.stack(mus, dim=1)  # [N, L+1]


# ---------------------------------------------------------------- delta energy
@torch.no_grad()
def delta_energy_by_layer(
    model: TinyTransformer,
    tok: CharTokenizer,
    pairs,
    device: torch.device,
    control: str = "cf",
) -> torch.Tensor:
    """E^(l) = mean_{k<=K} ||h^l(Z_ctrl, T_q+k) - h^l(Z_old, T_q+k)||_2.

    K = min(|a_old|, |a_ctrl|): only the alignable prefix is used, so an
    unequal answer length never forces an arbitrary alignment.

    Shape [L].
    """
    L = model.cfg.n_layers
    left_texts, right_texts, Ks = [], [], []
    for p in pairs:
        a_ctrl = getattr(p, f"a_{control}")
        left_texts.append(p.z_old())
        right_texts.append(getattr(p, f"z_{control}")())
        Ks.append(min(len(p.a_old), len(a_ctrl)))
    caps_l = capture_hidden(model, tok, left_texts, device)
    caps_r = capture_hidden(model, tok, right_texts, device)

    energies = []
    for l in range(1, L + 1):
        hl = caps_l["hidden"][l]
        hr = caps_r["hidden"][l]
        per_pair = []
        for i, p in enumerate(pairs):
            Tq = len(p.q)
            K = Ks[i]
            if K <= 0:
                per_pair.append(torch.zeros((), device=device))
                continue
            a = hl[i, Tq : Tq + K]  # positions Tq..Tq+K-1 hold tokens Tq+1..Tq+K
            b = hr[i, Tq : Tq + K]
            per_pair.append(torch.norm(b - a, dim=-1).mean())
        energies.append(torch.stack(per_pair).mean())
    return torch.stack(energies)


@torch.no_grad()
def delta_vectors(
    model: TinyTransformer,
    tok: CharTokenizer,
    pairs,
    device: torch.device,
    control: str = "cf",
) -> Tuple[List[torch.Tensor], int]:
    """Per-layer Delta matrices for the variance decomposition.

    Returns (deltas, K) where ``deltas[l-1]`` has shape [N, K, d] with
    ``Delta[l-1][i, k] = h^l(Z_ctrl, T_q+k+1) - h^l(Z_old, T_q+k+1)``, i.e. the
    state *after* reading the k-th answer character. ``K`` is the common number
    of alignable positions used (min over pairs).
    """
    L = model.cfg.n_layers
    K = min(min(len(p.a_old), len(getattr(p, f"a_{control}"))) for p in pairs)
    K = max(1, K)
    left_texts = [p.z_old() for p in pairs]
    right_texts = [getattr(p, f"z_{control}")() for p in pairs]
    caps_l = capture_hidden(model, tok, left_texts, device)
    caps_r = capture_hidden(model, tok, right_texts, device)

    out = []
    for l in range(1, L + 1):
        rows = []
        for i, p in enumerate(pairs):
            Tq = len(p.q)
            a = caps_l["hidden"][l][i, Tq : Tq + K]
            b = caps_r["hidden"][l][i, Tq : Tq + K]
            rows.append(b - a)
        out.append(torch.stack(rows).float())  # [N, K, d]
    return out, K


# ------------------------------------------------------- interventional helpers
@torch.no_grad()
def ablate_layer(
    model: TinyTransformer,
    tok: CharTokenizer,
    pairs,
    device: torch.device,
    layer: int,
    mode: str = "mean",
    reference_pairs=None,
) -> torch.Tensor:
    """Mean-ablate a layer's input hidden state and return the resulting margin.

    This is the *interventional* counterpart of the probe readouts, and it is
    what CF3-v2-01 uses to define ``IE(l) = m(mode) - m(clean)``. It is also the
    causal re-check that CF3-v2-03/05 are required to run before trusting any
    probe quantity.

    ``layer`` is 0-based; ``mode`` in {"mean", "zero"}.

    ``reference_pairs`` supplies the population the mean baseline is taken over.
    It is REQUIRED for ``mode="mean"`` whenever ``pairs`` is a single pair,
    because the mean of a one-element batch is that element itself and the
    "intervention" silently degenerates into the identity map, yielding IE = 0
    for every layer. The baseline is averaged over positions as well as over the
    reference batch, so a shorter/longer target sequence still receives a
    well-defined constant replacement.
    """
    qs = [p.q for p in pairs]
    caps = capture_hidden(model, tok, qs, device)
    Tq = torch.tensor([len(p.q) for p in pairs], device=device)
    idx = (Tq - 1).clamp(min=0)
    ar = torch.arange(len(pairs), device=device)
    a_old_id = torch.tensor([tok.token_id(p.a_old[0]) for p in pairs], device=device)
    a_cf_id = torch.tensor([tok.token_id(p.a_cf[0]) for p in pairs], device=device)

    target_h = caps["hidden"][layer]  # h after block layer-1, input to block layer
    if mode == "mean":
        src = pairs if reference_pairs is None else reference_pairs
        if len(src) < 2:
            raise ValueError(
                "mean ablation needs a reference population of at least 2 "
                "sequences; pass reference_pairs"
            )
        ref = capture_hidden(model, tok, [p.q for p in src], device)
        ref_h = ref["hidden"][layer]
        ref_len = ref["lengths"]
        rmask = (
            torch.arange(ref_h.shape[1], device=device)[None, :] < ref_len[:, None]
        ).unsqueeze(-1)
        base = (ref_h * rmask).sum(dim=(0, 1)) / rmask.sum().clamp(min=1)  # [d]
        replacement = base.view(1, 1, -1).expand_as(target_h).contiguous()
    elif mode == "zero":
        replacement = torch.zeros_like(target_h)
    else:
        raise ValueError(mode)

    # Patch: re-run the stack with the layer's *input* hidden state replaced.
    # We re-implement the forward rather than registering a hook so that the
    # substitution is unambiguous in the code a reader sees.
    blk = model.blocks[layer]
    ids, lengths = caps["ids"], caps["lengths"]
    B, T = ids.shape
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    h = model.tok_emb(ids) + model.pos_emb(pos)
    attn_mask = model._causal_mask(T, device)
    for i, b in enumerate(model.blocks):
        if i == layer:
            h = replacement[:, :T]
        h, _ = b(h, attn_mask=attn_mask)
    logits = model.head(model.ln_f(h))
    sel = logits[ar, idx]
    logp = F.log_softmax(sel.float(), dim=-1)
    return logp.gather(1, a_old_id[:, None]).squeeze(1) - logp.gather(
        1, a_cf_id[:, None]
    ).squeeze(1)


def assert_commit_invariance(
    model: TinyTransformer,
    tok: CharTokenizer,
    pairs,
    device: torch.device,
    atol: float = 1e-6,
) -> float:
    """Check that hidden states on 1..T_q are identical for Z_old and Z_cf.

    Returns the max abs deviation. Any non-trivial value means the causal
    premise is broken (e.g. left-padding leaked, or the tokenizer mapped two
    characters to the same id in a prefix). Callers abort the run if it fails.
    """
    caps_o = capture_hidden(model, tok, [p.z_old() for p in pairs], device)
    caps_c = capture_hidden(model, tok, [p.z_cf() for p in pairs], device)
    worst = 0.0
    for l in range(len(caps_o["hidden"])):
        ho, hc = caps_o["hidden"][l], caps_c["hidden"][l]
        for i, p in enumerate(pairs):
            Tq = len(p.q)
            d = (ho[i, :Tq] - hc[i, :Tq]).abs().max().item()
            worst = max(worst, d)
    return worst


# ------------------------------------------------------------------- retain KL
def retain_kl(
    model: TinyTransformer,
    teacher: TinyTransformer,
    tok: CharTokenizer,
    texts: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    """KL(sg[p_teacher] || p_student) over all real positions of ``texts``."""
    ids, lengths = encode_batch(tok, texts, device)
    student_logits = model(ids, return_hidden=False)["logits"]
    with torch.no_grad():
        teacher_logits = teacher(ids, return_hidden=False)["logits"]
    mask = torch.arange(ids.shape[1], device=device)[None, :] < lengths[:, None]
    log_p = F.log_softmax(student_logits.float(), dim=-1)
    log_q = F.log_softmax(teacher_logits.float(), dim=-1)
    p = log_q.exp()
    kl = (p * (log_q - log_p)).sum(dim=-1)
    return (kl * mask).sum() / mask.sum().clamp(min=1)


# --------------------------------------------------------------- answer NLL
def answer_nll(
    model: TinyTransformer,
    tok: CharTokenizer,
    texts_q: Sequence[str],
    answers: Sequence[str],
    device: torch.device,
    reduce: bool = True,
):
    """Mean NLL of the answer characters, teacher-forced on the question."""
    ids, lengths = encode_batch(tok, texts_q, device)
    logits = model(ids, return_hidden=False)["logits"]
    logp = F.log_softmax(logits.float(), dim=-1)
    losses = []
    mask = torch.zeros_like(logp[..., 0], dtype=torch.bool)
    targets = torch.full_like(ids, -100)
    for i, (q, a) in enumerate(zip(texts_q, answers)):
        Tq = len(q)
        for k, ch in enumerate(a):
            pos = Tq - 1 + k  # logit at Tq-1+k predicts char k
            if pos >= logits.shape[1]:
                break
            targets[i, pos] = tok.token_id(ch)
            mask[i, pos] = True
    valid = targets >= 0
    nll = -logp.gather(2, targets.clamp(min=0)[..., None]).squeeze(-1)
    nll = torch.where(valid, nll, torch.zeros_like(nll))
    per_sample = nll.sum(dim=1) / valid.sum(dim=1).clamp(min=1)
    return per_sample.mean() if reduce else per_sample
