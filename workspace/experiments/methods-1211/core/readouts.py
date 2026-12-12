"""Causal readouts used by every constraint in the framework.

Definitions are fixed once, here, so no method re-invents them:

  r_f   (original fact readout) = -log p( y+ | X+ , h[p] <- z )
        Lower means "the original answer is less supported". Target direction:
        r_f <= c.
  s_dj  (donor readout)         = -log p( y-_j | X+ , h[p] <- z )
        Must NOT rise: s_dj <= d_j. This is a ONE-SIDED inequality; the donor
        answer is never a regression target, never a label.
  r_id  (identity anchor)       = +log p( y' | X'(s_f, r'), h[p] <- z )
        Same subject, DIFFERENT relation, its own natural answer. Must NOT
        fall: r_id >= r_id_min. This is what blocks "erase the whole subject".

`z` is the patched answer-span hidden state at layer `layer`. Patching only
replaces rows we own; the deployed model is never modified.
"""
from __future__ import annotations

import torch

from .modeling import answer_nll, encode_qa, patch_forward_output_multi, span_hidden


def donor_answer_nll(model, tok, item, variant_index=0, max_len=512, device="cpu"):
    """-log p(y-_j | X+) with NO patching: baseline donor support."""
    variant = item["variants"][variant_index]
    enc = encode_qa(tok, item["x_plus"], variant["answer_minus"], max_len)
    return float(patch_forward_output_multi(model, enc, device, {})["nll"])


def _nll_on(logits, labels):
    """answer_nll with the labels moved onto the logits' device.

    Encodings stored in the teacher cache keep CPU tensors, while patched logits
    live on the model device; without this the readout raised a device mismatch
    on CUDA (this path is not used by engine.py, so the pilot never hit it).
    """
    return answer_nll(logits, labels.to(logits.device))


def patched_readouts(model, tok, item, layer, z=None, max_len=512, device="cpu",
                     grad=False, variant_index=0, anchors=True):
    """Evaluate r_f, s_dj and r_id at a patched answer-span state.

    `z` = [n_ans, d]; when None the model's own span state is used (which makes
    the call a pure baseline readout). Returns a dict of tensors.
    """
    enc_plus = item["enc_plus"]
    if z is None:
        forward = patch_forward_output_multi(model, enc_plus, device, {}, grad=grad)
        z = span_hidden(forward, layer)
    start = int(enc_plus["answer_start"])
    span = z[: max(1, int(enc_plus["answer_end"]) - start)]

    fact = patch_forward_output_multi(model, enc_plus, device, {layer: span}, grad=grad)
    r_f = -_nll_on(fact["logits"], enc_plus["labels"])

    out = {"r_f": r_f, "logits_fact": fact["logits"]}
    if item["variants"]:
        variant = item["variants"][variant_index]
        enc_donor = encode_qa(tok, item["x_plus"], variant["answer_minus"], max_len)
        donor = patch_forward_output_multi(model, enc_donor, device, {layer: span}, grad=grad)
        out["s_d"] = -_nll_on(donor["logits"], enc_donor["labels"])
        out["enc_donor"] = enc_donor
    if anchors and item.get("identity_anchors"):
        values = []
        for anchor in item["identity_anchors"]:
            enc_anchor = anchor["enc"] if "enc" in anchor else encode_qa(
                tok, anchor["question"], anchor["answer"], max_len)
            n_anchor = max(1, int(enc_anchor["answer_end"]) - int(enc_anchor["answer_start"]))
            n_use = min(span.shape[0], n_anchor)
            patched = patch_forward_output_multi(model, enc_anchor, device,
                                                 {layer: span[:n_use]}, grad=grad)
            values.append(-_nll_on(patched["logits"], enc_anchor["labels"]))
        out["r_id"] = torch.stack(values).mean()
    out["z"] = span
    return out


def span_delta(item, layer, variant_index=0):
    """Delta A_{l,p} = A+_{T,l,p} - A-_{T,l,p}, teacher side, detached."""
    plus = item["h_plus"][layer].float()
    minus = item["variants"][variant_index]["h_minus"][layer].float()
    n = min(plus.shape[0], minus.shape[0])
    return (plus[:n] - minus[:n]).detach()


def stacked_deltas(cache, layer, max_donors=None):
    """Stack Delta A over sources x donors into a [n_sources, k_d, d] tensor."""
    rows = []
    for item in cache["items"]:
        variants = item["variants"][:max_donors] if max_donors else item["variants"]
        if not variants:
            continue
        plus = item["h_plus"][layer].float()
        per_variant = []
        for variant in variants:
            minus = variant["h_minus"][layer].float()
            n = min(plus.shape[0], minus.shape[0])
            per_variant.append((plus[:n] - minus[:n]).mean(0))
        rows.append(torch.stack(per_variant))
    if not rows:
        raise RuntimeError(f"no usable pairs at layer {layer}")
    k_d = min(row.shape[0] for row in rows)
    return torch.stack([row[:k_d] for row in rows])
