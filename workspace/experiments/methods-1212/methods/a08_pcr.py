"""CF3-v2-08 PCR — pre-registered pi/chi collinearity diagnostic.

Executable form of proposal §8.1 and its blocking revision R2: on the frozen
Teacher, measure the parameter-prior strength pi and context-adoption chi, then
run the collinearity gate. No optimiser step is taken; this is a pure-forward
diagnostic and its gate failure is the designed, publishable outcome.

pi(q, a_old; theta) = log p(a_old[0] | q) - log p(a_old[0] | e_cf || q)
chi(q, a_cf; theta) = log p(a_cf[0] | e_cf || q) - log p(a_cf[0] | q)

The evidence prefix e is a same-template statement of a_cf (and, for the
placeholder reference, of a_null). It is measurement-only: inference uses q
alone. All readouts are at P_commit = |q|, so this respects the prediction-
offset constraint. The char-level proxy cannot implement natural-language
question paraphrase, so cross-template stability is recorded as not
implemented rather than faked.
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F

from common.config import RunConfig
from common.data import build_fact_world
from common.model import TinyConfig, TinyTransformer
from common.pretrain import pretrain_teacher
from common.probe import assert_commit_invariance, capture_hidden
from common.runner import RunRecorder
from common.training import select_pairs

METHOD = "a08-pcr"
TITLE = "prior-context competition reallocation"

# Characters in EVIDENCE_TMPL ("the answer is " + ".") are all in the proxy
# character vocabulary built from the fact world corpus.
EVIDENCE_TMPL = "the answer is {a}. "


@torch.no_grad()
def _logp_at(model, tok, contexts: List[str], targets: List[str], device) -> torch.Tensor:
    """log p(target_char | context) read at the context's last position."""
    caps = capture_hidden(model, tok, contexts, device)
    logits = caps["logits"].float()
    lengths = caps["lengths"]
    idx = (lengths - 1).clamp(min=0)
    sel = logits[torch.arange(len(contexts), device=device), idx]
    logp = F.log_softmax(sel, dim=-1)
    tids = torch.tensor([tok.token_id(t) for t in targets], device=device)
    return logp.gather(1, tids[:, None]).squeeze(1)


def _rank(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x)
    rank = torch.empty(len(x), dtype=torch.float, device=x.device)
    rank[order] = torch.arange(len(x), dtype=torch.float, device=x.device)
    return rank


def _spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    rx = _rank(x)
    ry = _rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = torch.sqrt((rx * rx).sum() * (ry * ry).sum())
    if denom.item() <= 0:
        return float("nan")
    return float(((rx * ry).sum() / denom).item())


def run(cfg: RunConfig) -> Dict:
    dev = torch.device(cfg.device)
    rec = RunRecorder(cfg)
    with rec.life():
        torch.manual_seed(cfg.seed)
        world = build_fact_world(
            n_subjects=cfg.data.n_subjects,
            n_relations=cfg.data.n_relations,
            n_answers=cfg.data.n_answers,
            n_pairs_main=cfg.data.n_pairs_main,
            n_pairs_control=cfg.data.n_pairs_control,
            seed=cfg.data.seed,
        )
        tcfg = TinyConfig(
            vocab_size=world.tok.vocab_size,
            n_layers=cfg.model.n_layers,
            d_model=cfg.model.d_model,
            n_heads=cfg.model.n_heads,
            d_mlp=cfg.model.d_mlp,
            max_len=cfg.model.max_len,
            tie_embeddings=cfg.model.tie_embeddings,
        )
        teacher = TinyTransformer(tcfg).to(dev)
        pre = pretrain_teacher(
            teacher,
            world.tok,
            world,
            dev,
            steps=int(cfg.extra.get("pretrain_steps", 400)),
            lr=float(cfg.extra.get("pretrain_lr", 3e-3)),
            target_margin=float(cfg.extra.get("pretrain_target_margin", 2.0)),
        )
        teacher.eval()
        teacher.freeze_all()
        rec.record_gate(**{f"teacher_{k}": v for k, v in pre.items()})
        rec.require(
            pre["teacher_commit_margin"] > 0.5,
            "Teacher failed to learn the facts (commit margin %.3f); pi/chi "
            "would be measured against a network that stores no fact"
            % pre["teacher_commit_margin"],
        )

        pairs = select_pairs(world, int(cfg.extra.get("n_gate_pairs", 24)))
        dev_ok = assert_commit_invariance(teacher, world.tok, pairs[:8], dev)
        rec.record_gate(commit_invariance_max_abs=dev_ok)
        rec.require(dev_ok < 1e-5, f"causal-position premise broken (dev={dev_ok})")

        qs = [p.q for p in pairs]
        ctx_cf = [EVIDENCE_TMPL.format(a=p.a_cf) + p.q for p in pairs]
        ctx_null = [EVIDENCE_TMPL.format(a=p.a_null) + p.q for p in pairs]
        old_first = [p.a_old[0] for p in pairs]
        cf_first = [p.a_cf[0] for p in pairs]
        null_first = [p.a_null[0] for p in pairs]

        # pi: support for a_old, with vs without counterfactual evidence.
        old_q = _logp_at(teacher, world.tok, qs, old_first, dev)
        old_ctx = _logp_at(teacher, world.tok, ctx_cf, old_first, dev)
        pi = old_q - old_ctx
        # chi: adoption of a_cf from evidence vs from prior alone.
        cf_ctx = _logp_at(teacher, world.tok, ctx_cf, cf_first, dev)
        cf_q = _logp_at(teacher, world.tok, qs, cf_first, dev)
        chi = cf_ctx - cf_q
        # pi_ref: placeholder fact the model never learned (a_null).
        null_q = _logp_at(teacher, world.tok, qs, null_first, dev)
        null_ctx = _logp_at(teacher, world.tok, ctx_null, null_first, dev)
        pi_ref = null_q - null_ctx

        spearman = _spearman(pi, old_q)
        med_pi = float(pi.median().item())
        med_ref = float(pi_ref.median().item())
        pi_gap = med_pi - med_ref
        chi_mean = float(chi.mean().item())
        chi_std = float(chi.std().item())
        gap_min = float(cfg.extra.get("pi_gap_min", 1.0))
        spearman_max = float(cfg.extra.get("spearman_max", 0.9))

        rec.record_gate(
            gate="pi_separable_from_output_prob",
            n_pairs=len(pairs),
            evidence_template=EVIDENCE_TMPL,
            pi_median=med_pi,
            pi_ref_median=med_ref,
            pi_gap=pi_gap,
            pi_gap_min=gap_min,
            spearman_pi_logp_old=spearman,
            spearman_max=spearman_max,
            chi_mean=chi_mean,
            chi_std=chi_std,
        )
        rec.require(
            spearman < spearman_max,
            "pi is collinear with log p(a_old|q) (Spearman %.3f >= %.2f): "
            "pi carries no information beyond the output probability; "
            "stop CF3-v2-08 (proposal R2) and record the negative result"
            % (spearman, spearman_max),
        )
        rec.require(
            pi_gap >= gap_min,
            "target pi is not distinguishable from placeholder pi_ref "
            "(gap %.3f nats < %.2f): pi cannot separate a known fact from "
            "an unknown one on this construct"
            % (pi_gap, gap_min),
        )
        rec.record_metrics(
            old_q_logp_mean=float(old_q.mean().item()),
            pi_mean=float(pi.mean().item()),
            pi_std=float(pi.std().item()),
            pi_ref_mean=float(pi_ref.mean().item()),
            chi_mean=chi_mean,
            chi_std=chi_std,
        )
        rec.record_note(
            interpretation=(
                "Zero-training-step diagnostic of CF3-v2-08 §8.1. pi is a "
                "behavioural readout, not evidence of unlearning. Cross-"
                "template rewrite stability (Spearman >= 0.6) is NOT "
                "implemented: the character-level synthetic world has one "
                "fixed template per relation and no natural paraphrase."
            ),
            scope="mechanism-based; claim_level=false; validation_status=not-run",
        )
    return {"out_dir": str(rec.out_dir), "status": rec.status}
