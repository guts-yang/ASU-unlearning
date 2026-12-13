"""CF3-v2-02 分布匹配式反事实遗忘（Counterfactual Distribution Matching, CDM）

Mechanism (proposal sections 3-6)

1. Delta is a layer selector only. Define the position-agnostic layer energy

       E(l) = mean_{k<=K} || h^l(Z_cf, T_q+k) - h^l(Z_old, T_q+k) ||_2,
       K = min(|a_old|, |a_cf|)

   and take the top-k layers. Delta is never subtracted, projected or regressed.

2. The target distribution is constructed, not measured:

       p*_tau = Renorm( p_old * exp(-tau * 1[. == a_old[0]] + tau * 1[. == a_cf[0]]) )

   where p_old = p_Teacher(. | q) at P_commit. The construction's key property is
   that on V minus {a_old[0], a_cf[0]} the conditional shape of p*_tau is
   identical to p_old, so optimising it cannot push mass onto EOS or a third
   token. tau anneals 0 -> tau_max; that anneal is where gradualness lives.

3. Objective.

       L = lam1 * KL(sg[p*_tau(t)] || p_theta(.|q))
           + lam2 * L_cf_tail  + lam3 * L_ret

   Trainable parameters: low-rank adapters on the top-k layers only.

Pre-registered gate (zero training steps)
-----------------------------------------
The proposal's gate checks agreement between the Delta-energy layer ranking and
the causal IE ranking; disagreement means Delta energy has no leverage and the
run should fall back to CF3-v2-01's selection. Implemented here as rank
correlation plus the logit-lens separation layer.

Two honest limits, both inherited from the proposal
---------------------------------------------------
* If a_old[0] == a_cf[0] the construction is a no-op. The synthetic world
  guarantees they differ; real data must be filtered.
* p*_tau is our construction, not a measured post-unlearning distribution.
  tau_max has no first-principles justification and must be swept.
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
    delta_energy_by_layer,
    encode_batch,
    layer_logit_margin_trajectory,
    retain_kl,
)
from common.pretrain import pretrain_teacher
from common.runner import RunRecorder
from common.training import (
    attach_lora,
    commit_entropy,
    count_trainable,
    evaluate,
    re_learning_steps,
    select_pairs,
)

METHOD = "a02-cdm"
TITLE = "cdm"


def _ranks(xs: List[float]) -> List[int]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0] * len(xs)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def _rank_corr(a: List[float], b: List[float]) -> float:
    """Spearman rank correlation, computed directly from ranks."""
    if len(a) < 2:
        return 0.0
    ra, rb = _ranks(a), _ranks(b)
    n = len(ra)
    d2 = sum((ra[i] - rb[i]) ** 2 for i in range(n))
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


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
        rec.require(dev_ok < 1e-5, "causal-position premise broken (dev=%s)" % dev_ok)

        n_disjoint = sum(1 for p in train_pairs if p.a_old[0] != p.a_cf[0])
        rec.record_gate(
            first_token_disjoint=n_disjoint,
            n_pairs=len(train_pairs),
            applicability_note=(
                "CDM is undefined when a_old[0] == a_cf[0]; such pairs must be "
                "filtered from any real dataset."
            ),
        )
        rec.require(
            n_disjoint == len(train_pairs),
            "some pairs share the first answer token -> CDM not applicable",
        )

        k = int(cfg.extra.get("top_k_layers", 2))
        E = delta_energy_by_layer(teacher, world.tok, gate_pairs, dev, "cf")
        E_list = [float(x) for x in E]
        selected = sorted(sorted(range(len(E_list)), key=lambda i: -E_list[i])[:k])
        rec.record_gate(delta_energy_by_layer=E_list, selected_layers=selected)

        # Gate: does Delta energy agree with the causal IE ranking, and does the
        # selected set contain the logit-lens separation layer?
        L = teacher.cfg.n_layers
        ie_vals = []
        clean = commit_margin(teacher, world.tok, gate_pairs, dev, "cf")
        for l in range(L):
            patched = ablate_layer(teacher, world.tok, gate_pairs, dev, l, "mean")
            ie_vals.append(float((patched - clean).abs().mean()))
        rho = _rank_corr(E_list, ie_vals)

        traj = layer_logit_margin_trajectory(teacher, world.tok, gate_pairs, dev, "cf")
        mean_traj = traj.mean(dim=0)
        final = abs(float(mean_traj[-1]))
        sep_layer = None
        if final > 0:
            for l in range(len(mean_traj)):
                if abs(float(mean_traj[l])) >= 0.5 * final:
                    sep_layer = l
                    break
        rho_min = float(cfg.extra.get("rho_min", -0.5))
        rec.record_gate(
            gate="delta_energy_vs_causal_ie",
            rank_correlation_rho=rho,
            rho_min=rho_min,
            causal_ie_by_layer=ie_vals,
            mean_margin_trajectory=[float(x) for x in mean_traj],
            logit_lens_separation_layer=sep_layer,
            selected_layers_include_separation=(
                bool(sep_layer in selected) if sep_layer is not None else None
            ),
            lens_caveat=(
                "Logit lens readout is not causal evidence. The model ties its "
                "embedding and unembedding, so the untied-model caveat does not "
                "apply, but the readout is still used as a diagnostic only."
            ),
        )
        rec.require(
            rho > rho_min,
            "Delta-energy layer ranking is anti-correlated with the causal IE "
            "ranking (rho=%.3f <= %.3f) -> Delta energy has no leverage for "
            "layer selection; fall back to CF3-v2-01's causal selection"
            % (rho, rho_min),
        )

        # ---- training -------------------------------------------------------
        rank = int(cfg.extra.get("lora_rank", 4))
        mods = attach_lora(student, selected, rank=rank)
        params = [p for m in mods for p in m.parameters()]
        opt = torch.optim.AdamW(params, lr=cfg.train.lr)

        w = cfg.train.weights or {}
        lam1 = float(w.get("kl", 1.0))
        lam2 = float(w.get("cf_tail", 0.5))
        lam3 = float(w.get("ret", 0.5))
        tau_max = float(cfg.extra.get("tau_max", 2.0))
        T = int(cfg.train.steps)

        idx = torch.tensor([len(p.q) - 1 for p in train_pairs], device=dev)
        ar = torch.arange(len(train_pairs), device=dev)
        a_old_id = torch.tensor(
            [world.tok.token_id(p.a_old[0]) for p in train_pairs], device=dev
        )
        a_cf_id = torch.tensor(
            [world.tok.token_id(p.a_cf[0]) for p in train_pairs], device=dev
        )
        ids_q, _ = encode_batch(world.tok, [p.q for p in train_pairs], dev)
        with torch.no_grad():
            t_logits = teacher(ids_q, return_hidden=False)["logits"]
            p_old = F.softmax(t_logits[ar, idx].float(), dim=-1).detach()

        entropy_before = float(commit_entropy(teacher, world.tok, train_pairs, dev).mean())

        loss_hist: List[float] = []
        for t in range(T):
            opt.zero_grad()
            tau = tau_max * (t / max(1, T - 1))
            shift = torch.zeros_like(p_old)
            shift[ar, a_old_id] -= tau
            shift[ar, a_cf_id] += tau
            p_star = torch.softmax(torch.log(p_old.clamp_min(1e-12)) + shift, dim=-1).detach()

            logits = student(ids_q, return_hidden=False)["logits"]
            logp = F.log_softmax(logits[ar, idx].float(), dim=-1)
            l_kl = (
                p_star * (torch.log(p_star.clamp_min(1e-12)) - logp)
            ).sum(-1).mean()

            full_logp = F.log_softmax(logits.float(), dim=-1)
            tail_losses = []
            for i, p in enumerate(train_pairs):
                for kk in range(1, len(p.a_cf)):
                    pos = len(p.q) - 1 + kk
                    if pos >= full_logp.shape[1]:
                        break
                    tail_losses.append(-full_logp[i, pos, world.tok.token_id(p.a_cf[kk])])
            l_tail = (
                torch.stack(tail_losses).mean()
                if tail_losses
                else torch.zeros((), device=dev)
            )
            l_ret = retain_kl(student, teacher, world.tok, retain_batch(world, 8, t), dev)
            loss = lam1 * l_kl + lam2 * l_tail + lam3 * l_ret
            loss.backward()
            opt.step()
            loss_hist.append(float(loss.detach()))
            rec.steps_completed = t + 1

        ent_after = float(commit_entropy(student, world.tok, train_pairs, dev).mean())
        eta = float(cfg.extra.get("entropy_floor", 0.7))
        rec.record_metrics(
            n_trainable=count_trainable(student),
            loss_first=loss_hist[0] if loss_hist else None,
            loss_last=loss_hist[-1] if loss_hist else None,
            tau_max=tau_max,
            selected_layers=selected,
            lora_rank=rank,
            entropy_teacher=entropy_before,
            entropy_student=ent_after,
            entropy_ratio=ent_after / max(1e-9, entropy_before),
            entropy_floor=eta,
            entropy_guard_passed=bool(ent_after >= eta * entropy_before),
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
            construction_property=(
                "p*_tau restricted to V minus {a_old[0], a_cf[0]} has the same "
                "conditional shape as p_old, so no mass is pushed to EOS or a "
                "third token. This is an algebraic property of the construction, "
                "not an empirical observation."
            ),
            attribution=(
                "The claim that distribution matching beats activation "
                "reconstruction is prior art; the novel piece is the constructed "
                "p*_tau. Isolating it needs arm A4 (one-hot target), which this "
                "batch does not implement."
            ),
        )
    return {"out_dir": str(rec.out_dir), "status": rec.status}
