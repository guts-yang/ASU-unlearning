"""CF3-v2-03 逐层读出轨迹重塑（Layerwise Logit-Readout Reshaping, LLRS）

Mechanism (proposal sections 3-6)

1. Readout trajectory. For each pair, read the margin

       mu^(l) = log p_l(a_old[0]) - log p_l(a_cf[0])

   through a logit lens at EVERY layer l = 0..L, but ONLY at position P_commit
   = T_q - 1 (the logit that predicts the first answer character). Reading at
   any other position would mix in positions whose hidden states are provably
   identical across Z_old / Z_cf, so no other position can carry answer
   identity before commitment.

2. Reversal segment. The segment where the old answer gets locked in is

       R = { l : mu^(l) - mu^(l-1) > delta }

   with delta set to the ``delta_quantile`` quantile of the per-layer increments
   over the gate batch. This is a *data-driven* threshold, not a tuned one: it
   always selects the same fraction of layers, so it cannot be nudged to make
   the gate pass.

3. Pre-registered gate (zero training steps). Two conditions, both reported
   separately:

     (a) R must be non-empty for most pairs -- if the margin never rises
         sharply anywhere, there is no "reversal" to reshape and the method's
         premise is false;
     (b) R must be stable across pairs (mean pairwise Jaccard >= jaccard_min),
         otherwise the per-pair segments are noise and a shared intervention
         site does not exist.

   A causal re-check is ALSO run: the probe-selected R is compared against the
   interventional IE ranking. The proposal is explicit that a logit-lens
   readout is not causal evidence; this run reports the overlap so a reader can
   see whether the probe and the intervention agree, and it is recorded whether
   they do or not.

4. Training. Residual scales alpha^(l) on the blocks in R plus zero-initialised
   low-rank corrections. The target trajectory is annealed:

       mu^(l)_target(t) = mu^(l)_T - rho(t) * (mu^(l)_T - mu^(l_0)_T)

   i.e. each layer in R is pulled from the Teacher's committed value back
   toward the Teacher's own PRE-reversal value mu^(l_0). The endpoint is a real
   readout level the frozen Teacher actually produces, never zero and never
   -inf, so "success" cannot be achieved by destroying the readout.

5. Anti-collapse. L_iso penalises the trajectory variance falling below a floor
   nu: a model that flattens every mu^(l) to a constant would trivially match
   a constant target, so the floor makes that solution expensive.

What this tiny run does NOT show: that reshaping a logit-lens trajectory
corresponds to any real change in stored knowledge. The lens is a readout. A
falling margin is suppression; deletion needs s_old / s_new, reported below.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F

from common.config import RunConfig
from common.data import build_fact_world, retain_batch
from common.model import TinyConfig, TinyTransformer
from common.probe import (
    ablate_layer,
    assert_commit_invariance,
    commit_margin,
    encode_batch,
    layer_logit_margin_trajectory,
    retain_kl,
)
from common.pretrain import pretrain_teacher
from common.runner import RunRecorder
from common.training import (
    attach_lora,
    cf_nll,
    count_trainable,
    evaluate,
    inv_sigmoid,
    lora_params,
    re_learning_steps,
    select_pairs,
)

METHOD = "a03-llrs"
TITLE = "llrs"


def _quantile(xs: List[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def _jaccard(a: List[int], b: List[int]) -> float:
    """Two EMPTY segments score 0.0, not 1.0 -- an empty R means the detector
    found nothing, and that must never masquerade as perfect stability."""
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _causal_ie_by_layer(teacher, tok, pairs, device) -> List[float]:
    """Interventional IE per layer, averaged over the gate batch.

    The mean baseline is taken over the full batch; a one-element mean would be
    the identity map and would report IE = 0 everywhere.
    """
    L = teacher.cfg.n_layers
    clean = commit_margin(teacher, tok, pairs, device, "cf")
    out = []
    for l in range(L):
        patched = ablate_layer(
            teacher, tok, pairs, device, l, mode="mean", reference_pairs=pairs
        )
        out.append(float((patched - clean).abs().mean()))
    return out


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
        # The Teacher must actually KNOW the facts before anything can be
        # unlearned. Against a randomly initialised Teacher every gate below
        # would be testing the empty proposition that an untrained network
        # stores no facts.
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
            "Teacher failed to learn the facts (commit margin %.3f); nothing "
            "to unlearn, so no gate below would be interpretable"
            % pre["teacher_commit_margin"],
        )
        student = TinyTransformer(tcfg).to(dev)
        student.load_state_dict(teacher.state_dict())

        gate_pairs = select_pairs(world, int(cfg.extra.get("n_gate_pairs", 16)))
        train_pairs = select_pairs(world, cfg.data.n_pairs_main)

        dev_ok = assert_commit_invariance(teacher, world.tok, gate_pairs[:8], dev)
        rec.record_gate(commit_invariance_max_abs=dev_ok)
        rec.require(dev_ok < 1e-5, f"causal-position premise broken (dev={dev_ok})")

        # ---- trajectory + reversal segment ------------------------------
        traj = layer_logit_margin_trajectory(
            teacher, world.tok, gate_pairs, dev, "cf"
        )  # [N, L+1]
        inc = (traj[:, 1:] - traj[:, :-1]).detach()  # [N, L]
        q = float(cfg.extra.get("delta_quantile", 0.90))
        delta = _quantile([float(v) for v in inc.flatten()], q)

        per_pair_R: List[List[int]] = []
        for i in range(inc.shape[0]):
            per_pair_R.append(
                [l + 1 for l in range(inc.shape[1]) if float(inc[i, l]) > delta]
            )
        js = [
            _jaccard(per_pair_R[i], per_pair_R[j])
            for i in range(len(per_pair_R))
            for j in range(i + 1, len(per_pair_R))
        ]
        mean_jac = sum(js) / len(js) if js else 0.0
        freq: Dict[int, int] = {}
        for s in per_pair_R:
            for l in s:
                freq[l] = freq.get(l, 0) + 1
        # a layer joins the shared segment if a plurality of pairs selected it
        thresh = max(1, int(0.25 * len(per_pair_R)))
        R = sorted([l for l, c in freq.items() if c >= thresh])
        n_empty = sum(1 for s in per_pair_R if not s)

        ie = _causal_ie_by_layer(teacher, world.tok, gate_pairs, dev)
        ie_rank = sorted(range(len(ie)), key=lambda i: -ie[i])
        ie_top = [l + 1 for l in ie_rank[: max(1, len(R))]]

        jaccard_min = float(cfg.extra.get("jaccard_min", 0.30))
        rec.record_gate(
            gate="reversal_segment_exists_and_is_stable",
            delta_quantile=q,
            delta_threshold=delta,
            mean_layer_increments=[float(v) for v in inc.mean(dim=0)],
            mean_trajectory=[float(v) for v in traj.mean(dim=0)],
            per_pair_R=[list(s) for s in per_pair_R[:10]],
            n_pairs_with_empty_R=n_empty,
            n_gate_pairs=len(gate_pairs),
            mean_jaccard=mean_jac,
            jaccard_min=jaccard_min,
            reversal_segment=R,
            causal_ie_by_layer=ie,
            causal_ie_top_layers=ie_top,
            probe_causal_overlap=len(set(R) & set(ie_top)),
            lens_caveat=(
                "The reversal segment comes from a logit-lens readout, which is "
                "NOT causal evidence. causal_ie_* is the interventional "
                "re-check; a zero overlap means the probe and the intervention "
                "disagree and the probe-selected site should not be called the "
                "locus of the fact."
            ),
        )
        reasons = []
        if not R:
            reasons.append(
                "reversal segment is empty (%d/%d pairs had no layer with an "
                "increment above the %.2f quantile)" % (n_empty, len(per_pair_R), q)
            )
        if mean_jac < jaccard_min:
            reasons.append(
                "per-pair reversal segments unstable (mean pairwise "
                "Jaccard %.3f < %.3f)" % (mean_jac, jaccard_min)
            )
        rec.require(
            not reasons,
            "reversal-segment premise failed: "
            + "; ".join(reasons)
            + " -> zero training steps",
        )

        # ---- trainable parameters: residual scales + low-rank -----------
        blk_idx = sorted({min(max(0, l - 1), cfg.model.n_layers - 1) for l in R})
        a_init = inv_sigmoid(1.0 - float(cfg.extra.get("scale_eps", 0.02)))
        alphas = torch.nn.ParameterDict(
            {
                str(l): torch.nn.Parameter(
                    torch.full((cfg.model.d_model,), a_init, device=dev)
                )
                for l in blk_idx
            }
        )
        mods = attach_lora(
            student, blk_idx, rank=int(cfg.extra.get("lora_rank", 4)), where=("mlp",)
        )
        params = list(alphas.parameters()) + lora_params(mods)
        opt = torch.optim.Adam(params, lr=cfg.train.lr)

        # ---- target trajectory endpoints from the FROZEN teacher --------
        t_traj = layer_logit_margin_trajectory(
            teacher, world.tok, train_pairs, dev, "cf"
        ).detach()  # [N, L+1]
        l0 = max(0, (min(R) - 1)) if R else 0
        pre = t_traj[:, l0: l0 + 1]  # [N,1] teacher's pre-reversal readout level

        nu = float(cfg.extra.get("iso_nu", 0.05))
        w = cfg.train.weights or {}
        w_traj = float(w.get("traj", 1.0))
        w_cf = float(w.get("cf", 1.0))
        w_ret = float(w.get("ret", 0.5))
        w_iso = float(w.get("iso", 0.5))
        T = int(cfg.train.steps)

        W_U = student.head.weight
        ids, _ = encode_batch(world.tok, [p.q for p in train_pairs], dev)
        pos_idx = torch.tensor([len(p.q) - 1 for p in train_pairs], device=dev)
        ar = torch.arange(len(train_pairs), device=dev)
        a_old_id = torch.tensor(
            [world.tok.token_id(p.a_old[0]) for p in train_pairs], device=dev
        )
        a_cf_id = torch.tensor(
            [world.tok.token_id(p.a_cf[0]) for p in train_pairs], device=dev
        )

        loss_hist: List[float] = []
        traj_hist: List[List[float]] = []
        for t in range(T):
            opt.zero_grad()
            rho = (t + 1) / max(1, T)  # anneal 0 -> 1
            scales = {
                int(k): torch.sigmoid(v).view(1, 1, -1) for k, v in alphas.items()
            }
            out = student(ids, residual_scales=scales, return_hidden=True)
            hidden = out["hidden"]

            mus = []
            for l in range(len(hidden)):
                hl = hidden[l][ar, pos_idx]
                lg = hl @ W_U.t()
                lp = F.log_softmax(lg.float(), dim=-1)
                mus.append(
                    lp.gather(1, a_old_id[:, None]).squeeze(1)
                    - lp.gather(1, a_cf_id[:, None]).squeeze(1)
                )
            mu = torch.stack(mus, dim=1)  # [N, L+1]

            # target: pull layers in R from teacher's committed value back to
            # the teacher's own pre-reversal level
            target = t_traj.clone()
            for l in R:
                target[:, l] = t_traj[:, l] - rho * (t_traj[:, l] - pre[:, 0])
            sel = torch.tensor(R, device=dev, dtype=torch.long)
            l_traj = ((mu[:, sel] - target[:, sel]) ** 2).mean()

            var = mu.var(dim=1).mean()
            l_iso = torch.clamp(nu - var, min=0.0)

            l_cf = cf_nll(student, world.tok, train_pairs, dev)
            l_ret = retain_kl(
                student, teacher, world.tok, retain_batch(world, 8, t), dev
            )
            loss = w_traj * l_traj + w_cf * l_cf + w_ret * l_ret + w_iso * l_iso
            loss.backward()
            opt.step()
            loss_hist.append(float(loss.detach()))
            if t in (0, T - 1):
                traj_hist.append([float(v) for v in mu.mean(dim=0).detach()])
            rec.steps_completed = t + 1

        rec.record_metrics(
            reversal_segment=R,
            trained_blocks=blk_idx,
            n_trainable=sum(p.numel() for p in params if p.requires_grad),
            residual_scales={
                k: float(torch.sigmoid(v).mean().detach()) for k, v in alphas.items()
            },
            loss_first=loss_hist[0] if loss_hist else None,
            loss_last=loss_hist[-1] if loss_hist else None,
            teacher_trajectory=[float(v) for v in t_traj.mean(dim=0)],
            student_trajectory_first=traj_hist[0] if traj_hist else None,
            student_trajectory_last=traj_hist[-1] if traj_hist else None,
            target_endpoint_is_teacher_pre_reversal=float(pre.mean()),
            iso_floor=nu,
        )
        rec.record_metrics(**evaluate(student, teacher, world.tok, world, dev))
        s_old = re_learning_steps(
            student, world.tok, train_pairs[:8], dev, "old", max_steps=40
        )
        s_new = re_learning_steps(
            student, world.tok, train_pairs[:8], dev, "cf", max_steps=40
        )
        rec.record_metrics(s_old=s_old, s_new=s_new, EI=s_old / max(1, s_new))
        rec.record_note(
            attribution=(
                "Logit-lens trajectory analysis is prior art. The novel delta "
                "is using the trajectory as an optimisation TARGET with a "
                "teacher-derived, non-degenerate endpoint. Isolating that "
                "delta needs the A1/A2 arms, which this batch does not "
                "implement."
            ),
            endpoint_is_not_zero=(
                "The target endpoint is the frozen Teacher's own pre-reversal "
                "readout level, so matching the target cannot be achieved by "
                "destroying the readout."
            ),
            read_s_old_and_s_new_together=(
                "If s_new also grows, the model was blunted rather than "
                "selectively erased (failure mode F-B)."
            ),
        )
    return {"out_dir": str(rec.out_dir), "status": rec.status}
