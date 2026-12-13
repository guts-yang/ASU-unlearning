"""CF3-v2-01 答案承诺层定位与门控抑制（Answer-Commitment Layer Gating, ACLG）

Mechanism (proposal sections 3-6)

1. Pre-registered gate (zero training steps). For every layer, mean-ablate that
   layer's input hidden state and measure the change in the commit margin

       m(theta) = log p(a_old[0] | q) - log p(a_cf[0] | q)

   giving IE(l). The commitment-layer set is

       C = { l : IE(l) >= kappa * max_l' IE(l') },  kappa = 0.5

   The gate passes iff the per-pair C sets are stable across pairs, measured as
   the mean pairwise Jaccard of C, at or above jaccard_min. The proposal's 0.6
   threshold assumes a real LLM's layer count; with 4 layers Jaccard is
   quantised coarsely, so the tiny proxy uses a lower default. The relaxation is
   written into result.json rather than hidden.

2. Training. Only the gates g^(l) in R^d on the MLP output of layers in C are
   trainable:

       h_tilde = h_attn + sigma(g^(l)) * MLP(h_attn)

   with g initialised at sigma^{-1}(1 - eps) so t=0 is near identity, and a
   monotone lower bound b(t) = max(b_min, 1 - t/T) clipped onto sigma(g) so each
   step's activation change stays bounded.

3. Objective.

       L = lam_cf * L_cf + lam_sup * max(0, m(theta) - m_ref + gamma)
           + lam_ret * KL(sg[p_T] || p_theta)

   m_ref comes from the frozen Teacher and never drifts. Delta never enters the
   loss; it is only reported as an independent cross-check of C.

What this tiny run does NOT show: that the commitment layer is the causally
correct locus in a real LLM, or that a falling margin is deletion. A falling
margin is suppression. Deletion needs the re-learning probe, reported as
s_old / s_new.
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
    retain_kl,
)
from common.pretrain import pretrain_teacher
from common.runner import RunRecorder
from common.training import (
    cf_nll,
    count_trainable,
    evaluate,
    inv_sigmoid,
    re_learning_steps,
    select_pairs,
)

METHOD = "a01-aclg"
TITLE = "aclg"


def _per_pair_commitment_sets(teacher, tok, pairs, device, kappa: float) -> List[List[int]]:
    """C for each pair, derived from interventional layer ablation.

    The mean baseline is taken over the whole gate batch, not over the single
    pair being ablated: the mean of a one-element batch is that element, which
    turns the intervention into the identity and makes IE identically zero.
    """
    L = teacher.cfg.n_layers
    per_pair = []
    for p in pairs:
        one = [p]
        clean = commit_margin(teacher, tok, one, device, "cf")
        ies = []
        for l in range(L):
            patched = ablate_layer(
                teacher, tok, one, device, l, mode="mean", reference_pairs=pairs
            )
            ies.append(float((patched - clean).abs().max()))
        mx = max(ies) if ies else 0.0
        if mx <= 1e-8:
            per_pair.append([])
        else:
            per_pair.append([l for l, v in enumerate(ies) if v >= kappa * mx])
    return per_pair


def _jaccard(a: List[int], b: List[int]) -> float:
    """Jaccard over two commitment sets.

    Two EMPTY sets return 0.0, not 1.0: an empty C means the localisation step
    found nothing, and scoring that as "perfectly stable" lets a degenerate
    run masquerade as a passing gate.
    """
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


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

        kappa = float(cfg.extra.get("kappa", 0.5))
        jaccard_min = float(cfg.extra.get("jaccard_min", 0.30))
        sets = _per_pair_commitment_sets(teacher, world.tok, gate_pairs, dev, kappa)
        js = [
            _jaccard(sets[i], sets[j])
            for i in range(len(sets))
            for j in range(i + 1, len(sets))
        ]
        mean_jac = sum(js) / len(js) if js else 0.0
        freq: Dict[int, int] = {}
        for s in sets:
            for l in s:
                freq[l] = freq.get(l, 0) + 1
        commitment_layers = sorted(
            [l for l, c in freq.items() if c * 2 >= max(1, len(sets))]
        )

        de = delta_energy_by_layer(teacher, world.tok, gate_pairs, dev, "cf")
        rank_de = sorted(range(len(de)), key=lambda i: -float(de[i]))
        top_de = rank_de[: max(1, len(commitment_layers))] if commitment_layers else []
        rec.record_gate(
            gate="commitment_layer_stability",
            kappa=kappa,
            n_gate_pairs=len(gate_pairs),
            mean_jaccard=mean_jac,
            jaccard_min=jaccard_min,
            per_layer_selection_freq=freq,
            commitment_layers=commitment_layers,
            per_pair_sets=[list(s) for s in sets[:10]],
            delta_energy_by_layer=[float(x) for x in de],
            delta_energy_top_layers=top_de,
            delta_overlaps_commitment=len(set(top_de) & set(commitment_layers)),
            delta_role=(
                "Independent cross-check only. Delta is not in the loss and is "
                "not used as a direction."
            ),
        )
        reasons = []
        if mean_jac < jaccard_min:
            reasons.append(
                "mean pairwise Jaccard %.3f < %.3f" % (mean_jac, jaccard_min)
            )
        if len(commitment_layers) == 0:
            reasons.append(
                "commitment layer set is empty (no layer selected by >=50%% of "
                "pairs; %d/%d pairs had all-zero IE)"
                % (sum(1 for s in sets if not s), len(sets))
            )
        rec.require(
            not reasons,
            "commitment-layer localisation failed: "
            + "; ".join(reasons)
            + " -> premise F-A, zero training steps",
        )

        eps = float(cfg.extra.get("gate_eps", 0.02))
        g_init = inv_sigmoid(1.0 - eps)
        gates = torch.nn.ParameterDict(
            {
                str(l): torch.nn.Parameter(
                    torch.full((cfg.model.d_model,), g_init, device=dev)
                )
                for l in commitment_layers
            }
        )
        b_min = float(cfg.extra.get("b_min", 0.2))
        gamma = float(cfg.extra.get("gamma", 0.1))
        w = cfg.train.weights or {}
        w_cf = float(w.get("cf", 1.0))
        w_sup = float(w.get("sup", 1.0))
        w_ret = float(w.get("ret", 0.5))
        T = int(cfg.train.steps)
        opt = torch.optim.Adam(gates.parameters(), lr=cfg.train.lr)

        m_ref = float(commit_margin(teacher, world.tok, train_pairs, dev, "cf").mean())

        loss_hist: List[float] = []
        idx = torch.tensor([len(p.q) - 1 for p in train_pairs], device=dev)
        ar = torch.arange(len(train_pairs), device=dev)
        a_old_id = torch.tensor(
            [world.tok.token_id(p.a_old[0]) for p in train_pairs], device=dev
        )
        a_cf_id = torch.tensor(
            [world.tok.token_id(p.a_cf[0]) for p in train_pairs], device=dev
        )

        for t in range(T):
            opt.zero_grad()
            low = max(b_min, 1.0 - t / max(1, T - 1))
            gdict = {
                int(k): torch.sigmoid(v).clamp(low, 1.0).view(1, 1, -1)
                for k, v in gates.items()
            }
            ids, _ = encode_batch(world.tok, [p.q for p in train_pairs], dev)
            logits = student(ids, gates=gdict, return_hidden=False)["logits"]
            logp = F.log_softmax(logits.float(), dim=-1)
            sel = logp[ar, idx]
            m = sel.gather(1, a_old_id[:, None]).squeeze(1) - sel.gather(
                1, a_cf_id[:, None]
            ).squeeze(1)
            l_sup = torch.clamp(m - m_ref + gamma, min=0.0).mean()
            l_cf = cf_nll(student, world.tok, train_pairs, dev)
            l_ret = retain_kl(
                student, teacher, world.tok, retain_batch(world, 8, t), dev
            )
            loss = w_cf * l_cf + w_sup * l_sup + w_ret * l_ret
            loss.backward()
            opt.step()
            loss_hist.append(float(loss.detach()))
            rec.steps_completed = t + 1

        rec.record_metrics(
            gate_values={
                k: float(torch.sigmoid(v).clamp(b_min, 1.0).mean().detach())
                for k, v in gates.items()
            },
            n_trainable=count_trainable(gates),
            loss_first=loss_hist[0] if loss_hist else None,
            loss_last=loss_hist[-1] if loss_hist else None,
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
                "The margin hinge is prior art (margin-cliff literature). The "
                "novel delta is placing the gate at causally-selected "
                "commitment layers. Isolating that delta needs the A3/A4 arms, "
                "which this batch does not implement."
            ),
            read_s_old_and_s_new_together=(
                "If s_new also grows, the model was blunted rather than "
                "selectively erased (failure mode F-B)."
            ),
        )
    return {"out_dir": str(rec.out_dir), "status": rec.status}
