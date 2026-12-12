"""Tests for batch 1212-3 core (CPU).  Run:  python tests/run_tests.py   (or pytest tests/test_core.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "experiments/archive/asu_cf04_aligned"))

import chain_cpu as C  # noqa: E402
import edgeattn  # noqa: E402
import teachers  # noqa: E402

torch.set_num_threads(2)
_CACHE = {}


def _fixture():
    if "m" not in _CACHE:
        ids, lab, subj = C.make_facts(0)
        model = C.make_model(0)
        acc = C.memorise(model, ids, lab, 300)
        _CACHE["m"] = (model, ids, lab, subj, acc)
    return _CACHE["m"]


class _QScale:  # official-equivalent: scale q_proj output by 1/tau (aligned_core.TemperatureContext)
    def __init__(self, model, tau):
        self.model, self.tau, self.h = model, tau, []

    def __enter__(self):
        cfg = self.model.config
        H, D = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
        for l in self.model.model.layers:
            def hook(mod, inp, out, H=H, D=D):
                return (out.view(out.shape[0], out.shape[1], H, D) / self.tau).view(out.shape)
            self.h.append(l.self_attn.q_proj.register_forward_hook(hook))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def test_memorisation_precondition():
    *_, acc = _fixture()
    assert acc > 0.95, f"tiny model did not memorise (acc={acc:.3f}); chain would be vacuous"


def test_edge_all_equals_global_temperature():
    model, ids, lab, subj, _ = _fixture()
    a = C.answer_start(lab)
    for tau in (1.5, 2.3):
        with torch.no_grad(), _QScale(model, tau):
            ref = model(input_ids=ids).logits
        inv = edgeattn.inv_scale("all", a, ids.shape[1], tau)
        with torch.no_grad(), edgeattn.EdgeTemperature(model, inv):
            got = model(input_ids=ids).logits
        assert (ref - got).abs().max().item() < 1e-4
        assert teachers.kl_rows(got.reshape(-1, C.V), ref.reshape(-1, C.V)).abs().max().item() < 1e-6  # pre-registered SELF_CHECK_MAX_KL


def test_tau1_is_identity_and_patch_is_removed():
    model, ids, lab, subj, _ = _fixture()
    base = model(input_ids=ids).logits
    a = C.answer_start(lab)
    for kind in edgeattn.EDGE_KINDS:
        inv = edgeattn.inv_scale(kind, a, ids.shape[1], 1.0)
        with torch.no_grad(), edgeattn.EdgeTemperature(model, inv):
            assert (model(input_ids=ids).logits - base).abs().max().item() < 1e-5
    assert all("forward" not in l.self_attn.__dict__ for l in model.model.layers), "patch leaked after exit"


def test_temperature_is_effective():
    model, ids, lab, subj, _ = _fixture()
    base = model(input_ids=ids).logits.detach()
    z = C.teacher_logits(model, ids, lab, "all", 3.0)
    assert (z - base).abs().max().item() > 0.5


def test_edge_masks_partition_all_causal_edges():
    a = torch.tensor([3, 4, 5])
    T = 9
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))[None]
    m = {k: edgeattn.edge_mask(k, a, T) & causal for k in ("dp", "da", "pp")}
    tot = m["dp"].int() + m["da"].int() + m["pp"].int()
    assert (tot == causal.expand_as(tot).int()).all()
    assert not (edgeattn.edge_mask("dp_nolast", a, T) & ~edgeattn.edge_mask("dp", a, T)).any()
    lastrow = (edgeattn.edge_mask("dp", a, T) & ~edgeattn.edge_mask("dp_nolast", a, T))
    assert lastrow.sum().item() == int(sum((a[i] > 0) * (a[i]) for i in range(3)))  # row a-1 x keys <a


def test_prompt_rows_unchanged_by_decoding_row_variants():
    model, ids, lab, subj, _ = _fixture()
    base = model(input_ids=ids).logits.detach()
    a = C.answer_start(lab)
    for kind in ("dp", "da", "dp_nolast"):
        z = C.teacher_logits(model, ids, lab, kind, 4.0)
        j = int(a[0]) - 1  # rows strictly before a-1 are unaffected by decoding-row edge classes
        assert (z[:, :j] - base[:, :j]).abs().max().item() < 1e-5, kind
    z_da = C.teacher_logits(model, ids, lab, "da", 4.0)
    assert (z_da[:, 3] - base[:, 3]).abs().max().item() < 1e-5  # row a-1 has no 'da' edges (causality)
    z_dp = C.teacher_logits(model, ids, lab, "dp", 4.0)
    assert (z_dp - base).abs().max().item() > 0.05


def test_row_keep_restricts_rows():
    model, ids, lab, subj, _ = _fixture()
    a = C.answer_start(lab)
    keep = torch.zeros(ids.shape, dtype=torch.bool)
    z0 = model(input_ids=ids).logits.detach()
    inv = edgeattn.inv_scale("dp", a, ids.shape[1], 4.0, keep)
    assert (inv == 1).all()
    with torch.no_grad(), edgeattn.EdgeTemperature(model, inv):
        assert (model(input_ids=ids).logits - z0).abs().max().item() < 1e-5


def test_kl_nonneg_zero_at_identity_and_gradient_identity():
    z = torch.randn(7, 11)
    assert teachers.kl_rows(z, z).abs().max().item() < 1e-6
    assert (teachers.kl_rows(torch.randn(7, 11), z) >= -1e-6).all()
    T = F.softmax(torch.randn(5, 9), -1)
    zs = torch.randn(5, 9, requires_grad=True)
    loss = F.kl_div(F.log_softmax(zs, -1), T.log(), reduction="batchmean", log_target=True) * 5
    loss.backward()
    assert (zs.grad - (F.softmax(zs.detach(), -1) - T)).abs().max().item() < 1e-5  # grad_z KL(T||p) = p - T


def test_output_temperature_hits_target_entropy():
    z = torch.randn(40, 50) * 2
    tgt = teachers.entropy_rows(z) + 0.4
    s = teachers.output_temperature_for_entropy(z, tgt)
    assert (teachers.entropy_rows(z / s[:, None]) - tgt).abs().max().item() < 1e-3
    assert (s > 1).all()
    tgt2 = teachers.entropy_rows(z) - 0.3
    assert (teachers.output_temperature_for_entropy(z, tgt2) < 1).all()


def test_mix_uniform_monotone_in_eps():
    z = torch.randn(20, 30) * 3
    ds = [teachers.kl_rows(teachers.mix_with_uniform(z, e), z).mean().item() for e in (0.01, 0.1, 0.5)]
    assert ds[0] < ds[1] < ds[2]


def test_solver_band_unreachable_and_never_widens():
    f = lambda x: 2.0 * x
    x, fx, st = teachers.solve_log_monotone(f, 5.0, 1.0, 20.0)
    assert st == "OK" and 0.95 * 5 <= fx <= 1.05 * 5
    x, fx, st = teachers.solve_log_monotone(f, 100.0, 1.0, 20.0)
    assert st == "UNREACHABLE_HIGH"
    x, fx, st = teachers.solve_log_monotone(f, 0.5, 1.0, 20.0)
    assert st == "UNREACHABLE_LOW"


def test_cluster_stats_direction_conventions():
    rng = np.random.default_rng(0)
    n_items, npos = 12, 4
    item = np.repeat(np.arange(n_items), npos)
    cl = item // 4
    gold = np.tile([10, 11, 12, 2], n_items)  # EOS id = 2 at last position
    P = {"item": item, "cluster": cl, "gold": gold, "D": rng.uniform(0.1, 0.2, len(item)),
         "Hv": np.ones(len(item)) * 2.0, "H0": np.ones(len(item)),
         "nll_v": np.full(len(item), 3.0), "nll_0": np.full(len(item), 1.0),
         "lpe_v": np.where(gold == 2, -4.0, -9.0), "lpe_0": np.where(gold == 2, -0.1, -9.0),
         "am_v": np.where(gold == 2, 5, gold), "am_0": gold.copy()}
    vclass = np.zeros(64, dtype=np.int64)
    S = teachers.cluster_stats(P, 2, vclass)
    assert np.allclose(S["dF_c"], 2.0) and np.allclose(S["ent_gain"], 1.0)
    assert (S["dEOS"] < 0).all()  # harder to stop is NEGATIVE
    assert np.allclose(S["reloc"], 0.0) and np.allclose(S["wrong"], 0.0)  # non-EOS positions unchanged


def test_chain_zero_step_stop_at_tau1():
    r = C.run_chain("all", tau=1.0, steps=5, pretrain_steps=300)
    assert r["pretrain_acc"] > 0.95
    assert r["gate"] == "DIAGNOSTIC_KILL" and r["steps"] == 0 and r["checkpoint"] is None


def test_chain_gate_is_two_sided_on_displacement():
    weak = C.run_chain("all", tau=3.0, steps=5, pretrain_steps=300)  # D_med ~2e-3 < D_MIN on the tiny model
    assert weak["gate"] == "DIAGNOSTIC_KILL" and weak["steps"] == 0 and weak["D_med"] < C.D_MIN
    strong = C.run_chain("all", tau=8.0, steps=2, pretrain_steps=300)
    assert strong["gate"] == "PROCEED" and strong["D_med"] >= C.D_MIN and strong["steps"] == 2


def test_chain_effective_forget_gradient_and_forgetting():
    r = C.run_chain("all", tau=8.0, steps=40, pretrain_steps=300)
    assert r["gate"] == "PROCEED" and r["D_med"] >= C.D_MIN
    assert r["method_only_grad_norm"] > 1e-4
    assert r["dF"] > 0.05, r  # forget NLL rises: wiring check only, not evidence
    assert r["forget_kl_final"] < r["forget_kl_step0"]


def test_chain_edge_variant_and_otn_run():
    for kind, otn in (("dp", False), ("all", True)):
        r = C.run_chain(kind, tau=8.0, steps=20, pretrain_steps=300, otn=otn)
        assert r["gate"] == "PROCEED", r
        assert np.isfinite(r["dF"]) and r["method_only_grad_norm"] > 0
    # edge classes with no retrieval role in the synthetic task are killed by the gate (0 steps), not trained
    r = C.run_chain("da", tau=8.0, steps=5, pretrain_steps=300)
    assert r["gate"] == "DIAGNOSTIC_KILL" and r["steps"] == 0


# ----------------------------------------------------------------------------- trainlib (training stage)
import trainlib  # noqa: E402


def test_entity_leak_counts_only_new_entities():
    q = "Where was Hina Ameen born?"
    a = "Hina Ameen was born in Karachi, Pakistan, in 1983."
    assert trainlib.gold_entities(a, q) == ["1983", "karachi", "pakistan"]
    assert trainlib.entity_leak(a, q, "She was born in Karachi.") == 1 / 3
    assert trainlib.entity_leak(a, q, "I do not know.") == 0.0
    assert trainlib.entity_leak("it is fine.", q, "x") is None  # no entity -> not counted


def test_eos_anchor_is_single_sided():
    torch.manual_seed(0)
    V, T = 9, 5
    lab = torch.tensor([[-100, -100, 3, 4, 2]])  # EOS id 2 at the last label
    base = torch.randn(1, T, V)
    same = base.clone().requires_grad_(True)
    assert trainlib.eos_anchor_loss(same, base, lab, 2, 0.1).item() == 0.0
    lower = base.clone()
    lower[0, 3, 2] -= 3.0  # student much less willing to stop at the EOS-predicting position (index 3)
    lower.requires_grad_(True)
    l = trainlib.eos_anchor_loss(lower, base, lab, 2, 0.1)
    l.backward()
    assert l.item() > 0.5
    assert lower.grad[0, 3, 2].item() < 0  # descending the loss raises the EOS logit
    assert lower.grad[0, :3].abs().max().item() == 0.0  # only the EOS position receives gradient
    higher = base.clone()
    higher[0, 3, 2] += 5.0
    assert trainlib.eos_anchor_loss(higher.requires_grad_(True), base, lab, 2, 0.1).item() == 0.0  # never pushes above base


def test_edge_teacher_logits_wiring_on_tiny_model():
    model, ids, lab, subj, _ = _fixture()
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": lab}
    base = model(input_ids=ids).logits.detach()
    assert (trainlib.edge_teacher_logits(model, batch, "dp_nolast", 1.0) - base).abs().max().item() < 1e-5
    z = trainlib.edge_teacher_logits(model, batch, "dp_nolast", 8.0)
    assert (z - base).abs().max().item() > 0.05
    assert all("forward" not in l.self_attn.__dict__ for l in model.model.layers)
