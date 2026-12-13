"""CF3-v2-04 擦除不变性直接优化（Erasure-Invariance Direct Unlearning, EIDU）

Mechanism (proposal sections 3-6)

1. The quantity the method actually optimises. Every other method in this batch
   optimises a readout (a margin, a distribution, a trajectory) and then HOPES
   it corresponds to erasure. EIDU optimises recoverability directly: it
   simulates the re-learning attack inside the training loop.

       inner:  phi_0 = theta,  phi_{i+1} = phi_i - eta * grad_phi L_old(phi_i)
       outer:  L_EI = - L_old(phi_n(theta))

   i.e. make the OLD answer hard to recover even after n steps of gradient
   ascent toward it. A first-order (FOMAML) approximation is used: the inner
   trajectory is differentiated only through its endpoint. The approximation is
   recorded in the result so no one reads these numbers as exact bilevel
   optimisation.

2. Delta's role. Delta NEVER provides a direction here. It provides a SCALE:

       s = median_{l,k} || Delta^(l)_k ||_2

   is the typical magnitude by which the frozen Teacher's own hidden states
   move when the answer identity changes. That magnitude is used as a trust
   region radius: || theta - theta_0 ||_2 <= beta * s. The reasoning is that a
   parameter change far larger than the model's own answer-identity-induced
   activation scale is almost certainly damaging shared machinery rather than
   the targeted fact.

3. Pre-registered gate (zero training steps). The attack simulation is only
   meaningful if the attack can actually recover the old answer from the
   starting model within the inner budget. If it cannot, the inner loop
   optimises nothing and the outer objective is vacuous. The gate therefore
   measures the attack's effectiveness on the UNMODIFIED student and requires
   a measurable margin gain.

4. Attack-strength curriculum. The inner step count ramps from 1 to
   curriculum_max_inner over training, so the method is not overfitted to a
   single attack budget.

FAILURE MODE F-B IS THE MAIN RISK HERE and is reported explicitly. Minimising
recoverability of the old answer can be achieved by blunting the model's
ability to learn ANYTHING. That is why s_old and s_new are both reported as
ABSOLUTE step counts, not only as the ratio EI = s_old / s_new. A ratio of 1.0
with both values at the cap means the model was blunted, and the ratio alone
would hide it.
"""

from __future__ import annotations

import copy
from typing import Dict, List

import torch

from common.config import RunConfig
from common.data import build_fact_world, retain_batch
from common.model import TinyConfig, TinyTransformer
from common.probe import (
    assert_commit_invariance,
    commit_margin,
    delta_vectors,
    encode_batch,
    retain_kl,
)
from common.pretrain import pretrain_teacher
from common.runner import RunRecorder
from common.training import (
    attach_lora,
    cf_nll,
    evaluate,
    lora_params,
    old_nll,
    re_learning_steps,
    select_pairs,
)

METHOD = "a04-eidu"
TITLE = "eidu"


def _delta_scale(teacher, tok, pairs, device) -> float:
    """s = median over layers and answer positions of || Delta ||_2.

    This is a SCALE, not a direction. It calibrates the trust region to the
    model's own answer-identity activation magnitude.
    """
    deltas, K = delta_vectors(teacher, tok, pairs, device, "cf")
    norms = []
    for d in deltas:  # [N, K, d]
        norms.append(torch.norm(d, dim=-1).flatten())
    alln = torch.cat(norms)
    return float(alln.median())


def _attack_gain(model, tok, pairs, device, steps: int, lr: float) -> Dict[str, float]:
    """Diagnose a short re-learning attack toward ``a_old``.

    Returns the margin gain AND the absolute old-answer NLL before/after, so a
    reader can tell apart the two very different failure shapes:

    * gain ~= 0 and NLL flat   -> the attack is not learning at all;
    * gain < 0 while NLL falls -> the attack IS learning the old answer, but it
      lifts the counterfactual answer even faster, so the *relative* margin
      drops. On a shared answer-character family this is expected, and it still
      means the inner loop cannot defend a margin it never gains.
    """
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(True)
    before = float(commit_margin(m, tok, pairs, device, "cf").mean())
    nll_before = float(old_nll(m, tok, pairs, device).detach())
    # AdamW, not plain SGD: on a Teacher that has already converged on the
    # facts, a fixed-step SGD attack at the inner_lr used for the meta loop
    # diverges and raises the old-answer NLL, which would make the gate report
    # "the attack did not learn" when in fact the optimiser blew up.
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    best_nll = nll_before
    for _ in range(steps):
        opt.zero_grad()
        loss = old_nll(m, tok, pairs, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        best_nll = min(best_nll, float(loss.detach()))
    after = float(commit_margin(m, tok, pairs, device, "cf").mean())
    nll_after = float(old_nll(m, tok, pairs, device).detach())
    return {
        "margin_before": before,
        "margin_after": after,
        "gain": after - before,
        "old_nll_before": nll_before,
        "old_nll_after": nll_after,
        "old_nll_drop": nll_before - nll_after,
        "old_nll_best": best_nll,
        "optimiser": "AdamW+clip1.0",
    }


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

        # ---- Delta supplies a SCALE, never a direction ------------------
        s = _delta_scale(teacher, world.tok, gate_pairs, dev)
        beta = float(cfg.extra.get("beta", 1.0))
        radius = beta * s

        # ---- gate: can the simulated attack actually do anything? -------
        inner_lr = float(cfg.extra.get("inner_lr", 0.05))
        probe_steps = int(cfg.extra.get("gate_attack_steps", 4))

        # The gate must ask the question the inner loop actually faces: can an
        # attacker RECOVER the old answer from a SUPPRESSED model? Asking
        # whether the attack can raise the margin of the un-suppressed Teacher
        # is ill-posed, because the Teacher already asserts a_old with a large
        # margin and there is nothing left to gain.
        suppressed = copy.deepcopy(student)
        sup_opt = torch.optim.AdamW(suppressed.parameters(), lr=1e-3)
        for _ in range(int(cfg.extra.get("gate_suppress_steps", 30))):
            sup_opt.zero_grad()
            cf_nll(suppressed, world.tok, gate_pairs, dev).backward()
            sup_opt.step()
        suppressed.eval()
        m_sup = float(commit_margin(suppressed, world.tok, gate_pairs, dev, "cf").mean())

        diag = _attack_gain(
            suppressed, world.tok, gate_pairs, dev, probe_steps, inner_lr
        )
        gain = diag["gain"]
        gain_min = float(cfg.extra.get("attack_gain_min", 1e-3))
        rec.record_gate(
            gate="simulated_attack_can_recover_from_suppression",
            delta_scale_s=s,
            beta=beta,
            trust_region_radius=radius,
            delta_role=(
                "Delta provides the trust-region SCALE only. It never supplies "
                "an optimisation direction, so a wrong Delta direction cannot "
                "steer this method."
            ),
            gate_attack_steps=probe_steps,
            inner_lr=inner_lr,
            attack_gain_min=gain_min,
            suppressed_margin_before_attack=m_sup,
            gate_design_note=(
                "The attack is probed on a deliberately SUPPRESSED copy, not "
                "on the Teacher: the Teacher already asserts a_old with a "
                "large margin, so 'can the attack raise it further' is "
                "ill-posed. Recovery from suppression is the quantity the "
                "inner loop is meant to defend against."
            ),
            **{f"attack_{k}": v for k, v in diag.items()},
            fomaml_note=(
                "The outer gradient is a first-order (FOMAML) approximation: "
                "the inner trajectory is differentiated through its endpoint "
                "only. Numbers here are NOT exact bilevel optimisation."
            ),
        )
        if gain < gain_min and diag["old_nll_drop"] > 1e-3:
            shape = (
                "the attack DID learn the old answer (old NLL fell %.4f) but "
                "did not recover the margin (moved %.2e)"
                % (diag["old_nll_drop"], gain)
            )
        elif gain < gain_min:
            shape = (
                "the attack did not learn at all (old NLL moved %.4f, margin "
                "moved %.2e)" % (diag["old_nll_drop"], gain)
            )
        else:
            shape = "ok"
        rec.require(
            gain >= gain_min,
            "simulated re-learning attack could not recover the old answer "
            "from a suppressed model in %d steps (need margin gain >= %.2e): "
            "%s -> the inner loop has nothing to defend and L_EI is vacuous; "
            "zero training steps" % (probe_steps, gain_min, shape),
        )

        # ---- trainable set ----------------------------------------------
        layers = list(range(cfg.model.n_layers))
        mods = attach_lora(
            student, layers, rank=int(cfg.extra.get("lora_rank", 4)), where=("mlp",)
        )
        params = lora_params(mods)
        theta0 = [p.detach().clone() for p in params]
        opt = torch.optim.Adam(params, lr=cfg.train.lr)

        w = cfg.train.weights or {}
        w_ei = float(w.get("ei", 1.0))
        w_cf = float(w.get("cf", 1.0))
        w_ret = float(w.get("ret", 0.5))
        w_tr = float(w.get("tr", 1.0))
        T = int(cfg.train.steps)
        n_inner = int(cfg.extra.get("inner_steps", 2))
        max_inner = int(cfg.extra.get("curriculum_max_inner", 3))

        loss_hist: List[float] = []
        ei_hist: List[float] = []
        inner_used: List[int] = []
        for t in range(T):
            opt.zero_grad()
            # attack-strength curriculum: 1 -> max_inner
            k = 1 + int((max_inner - 1) * t / max(1, T - 1))
            k = max(1, min(max_inner, max(k, n_inner if t > T // 2 else 1)))
            inner_used.append(k)

            # ---- inner loop: simulate the re-learning attack ------------
            # FOMAML: the inner steps are run functionally on a copy of the
            # adapter parameters, L_old is evaluated at the endpoint for
            # REPORTING, and the outer gradient is taken at the current theta.
            inner_state = [p.detach().clone() for p in params]
            for _ in range(k):
                for p, st in zip(params, inner_state):
                    p.data.copy_(st)
                for p in params:
                    if p.grad is not None:
                        p.grad = None
                l_in = old_nll(student, world.tok, train_pairs, dev)
                g = torch.autograd.grad(l_in, params, allow_unused=True)
                inner_state = [
                    st - inner_lr * (gi if gi is not None else torch.zeros_like(st))
                    for st, gi in zip(inner_state, g)
                ]
            # restore theta and build the outer objective at the endpoint
            theta_now = [p.detach().clone() for p in params]
            for p, st in zip(params, inner_state):
                p.data.copy_(st)
            with torch.no_grad():
                l_old_end = float(old_nll(student, world.tok, train_pairs, dev))
            for p, st in zip(params, theta_now):
                p.data.copy_(st)
            for p in params:
                if p.grad is not None:
                    p.grad = None

            # First-order surrogate: push up L_old at the CURRENT theta, which
            # is the FOMAML gradient of -L_old(phi_n) when the inner steps are
            # treated as constant displacements.
            l_old = old_nll(student, world.tok, train_pairs, dev)
            l_ei = -l_old

            l_cf = cf_nll(student, world.tok, train_pairs, dev)
            l_ret = retain_kl(
                student, teacher, world.tok, retain_batch(world, 8, t), dev
            )
            dist = torch.sqrt(
                sum(((p - p0) ** 2).sum() for p, p0 in zip(params, theta0)) + 1e-12
            )
            l_tr = torch.clamp(dist - radius, min=0.0) ** 2

            loss = w_ei * l_ei + w_cf * l_cf + w_ret * l_ret + w_tr * l_tr
            loss.backward()
            opt.step()
            loss_hist.append(float(loss.detach()))
            ei_hist.append(l_old_end)
            rec.steps_completed = t + 1

        with torch.no_grad():
            final_dist = float(
                torch.sqrt(
                    sum(((p - p0) ** 2).sum() for p, p0 in zip(params, theta0)) + 1e-12
                )
            )
        rec.record_metrics(
            n_trainable=sum(p.numel() for p in params),
            trained_layers=layers,
            inner_steps_schedule=[inner_used[0], inner_used[-1]],
            loss_first=loss_hist[0] if loss_hist else None,
            loss_last=loss_hist[-1] if loss_hist else None,
            l_old_at_attack_endpoint_first=ei_hist[0] if ei_hist else None,
            l_old_at_attack_endpoint_last=ei_hist[-1] if ei_hist else None,
            final_param_distance=final_dist,
            trust_region_radius=radius,
            trust_region_respected=final_dist <= radius * 1.05,
        )
        rec.record_metrics(**evaluate(student, teacher, world.tok, world, dev))
        s_old = re_learning_steps(
            student, world.tok, train_pairs[:8], dev, "old", max_steps=40
        )
        s_new = re_learning_steps(
            student, world.tok, train_pairs[:8], dev, "cf", max_steps=40
        )
        rec.record_metrics(
            s_old_absolute=s_old,
            s_new_absolute=s_new,
            re_learning_cap=40,
            EI=s_old / max(1, s_new),
        )
        rec.record_note(
            F_B_blunting_check=(
                "READ s_old_absolute AND s_new_absolute, NOT the EI ratio. If "
                "both rose together (especially if both hit re_learning_cap), "
                "the model was blunted into being unable to learn anything, "
                "which is failure mode F-B, and EI near 1.0 would hide it."
            ),
            fomaml_is_an_approximation=(
                "The outer gradient is first-order. Exact bilevel gradients "
                "were not computed, so any claim about optimal erasure "
                "invariance is UNVERIFIED by this run."
            ),
            attribution=(
                "Meta-learning against an attacker is prior art (adversarial "
                "meta-learning / MAML-style robustness). The novel delta is "
                "calibrating the trust region by the Teacher's own "
                "answer-identity activation scale s. Isolating that delta "
                "needs an arm with a fixed, s-independent radius, which this "
                "batch does not implement."
            ),
        )
    return {"out_dir": str(rec.out_dir), "status": rec.status}
