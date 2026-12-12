"""Tests for the 1212-2 CPU synthetic chain (B01 GMD, B03 VAT, shared targets/gates).

Runs under pytest (via ``setup_module``) or with the zero-dependency runner
``tests/run_tests.py``. Passing these tests is NOT evidence of forgetting; it is
evidence that targets, gates and the zero-step stop behave as pre-registered in
``workspace/idea-stage/archive/candidates-1212-2/PROBE_SPEC.md``.
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import engine  # noqa: E402
from core import data, losses, targets  # noqa: E402
from core.tiny import TinyCausalLM, TinyConfig, clone_frozen  # noqa: E402

_CTX = {}


def setup_module(module=None):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = TinyCausalLM(TinyConfig(vocab_size=64, d_model=32, n_layer=2, n_head=4, n_pos=16))
    data.pretrain_memorize(model, steps=250, seed=0)
    model.eval()
    _CTX["model"] = model
    _CTX["batch"] = data.make_batch(n=8, seed=1)


def _model():
    if not _CTX:
        setup_module()
    return _CTX["model"]


def _batch():
    if not _CTX:
        setup_module()
    return _CTX["batch"]


def _rand_dists(n=6, v=40, seed=0, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    return F.log_softmax(torch.randn(n, v, generator=g) * scale, -1)


# ---------------------------------------------------------------- attention

def test_attention_temp_identity():
    """attention_temp=1.0 must be bit-identical to no temperature at all."""
    ids = _batch()["input_ids"]
    with torch.no_grad():
        assert torch.equal(_model()(ids, attention_temp=None), _model()(ids, attention_temp=1.0))


def test_attention_temp_increases_entropy():
    ids = _batch()["input_ids"]
    with torch.no_grad():
        _, a0 = _model()(ids, attention_temp=None, return_attn=True)
        _, a3 = _model()(ids, attention_temp=3.0, return_attn=True)
    for x0, x3 in zip(a0, a3):
        h0 = -(x0.clamp_min(1e-12).log() * x0).sum(-1).mean()
        h3 = -(x3.clamp_min(1e-12).log() * x3).sum(-1).mean()
        assert h3 > h0 + 1e-6


def test_layers_id_causal_direction():
    """Smoothing only layer 1 must leave layer-0 attention bit-identical (layers before it
    never see the change); smoothing only layer 0 must change layer-0 attention. Layer-1
    attention under a layer-0-only change is NOT asserted equal: its input has changed."""
    ids = _batch()["input_ids"]
    with torch.no_grad():
        _, base = _model()(ids, attention_temp=None, return_attn=True)
        _, only1 = _model()(ids, attention_temp=3.0, layers_id=[1], return_attn=True)
        _, only0 = _model()(ids, attention_temp=3.0, layers_id=[0], return_attn=True)
    assert torch.equal(only1[0], base[0])
    assert not torch.allclose(only1[1], base[1], atol=1e-6)
    assert not torch.allclose(only0[0], base[0], atol=1e-6)


def test_student_forward_has_no_teacher_path():
    ids = _batch()["input_ids"]
    with torch.no_grad():
        logits = _model()(ids)
    assert torch.isfinite(logits).all() and torch.equal(logits, _model()(ids, attention_temp=None))


# ---------------------------------------------------------------- span / views

def test_answer_span_mask_matches_contract():
    labels = _batch()["labels"]
    mask = losses.shift_mask(labels)
    assert mask.shape == (labels.shape[0], labels.shape[1] - 1)
    for b in range(labels.shape[0]):
        kept = labels[b, 1:][mask[b]]
        assert kept.numel() == data.ANSWER_LEN and all(t in data.ANSWER_VOCAB for t in kept.tolist())
    assert (labels[:, :data.PROMPT_LEN] == -100).all()


def test_loss_domain_is_answer_span():
    ids, labels = _batch()["input_ids"], _batch()["labels"]
    with torch.no_grad():
        per_pos = losses.position_nll(_model()(ids), labels)
    mask = losses.shift_mask(labels)
    assert per_pos[~mask].abs().max() == 0 and per_pos[mask].min() > 0


def test_views_share_answer_tokens_but_not_prompts():
    items = [(0, 0), (1, 2), (3, 1)]
    enc = [data.encode_items(items, v) for v in range(data.N_VIEWS)]
    for v in range(1, data.N_VIEWS):
        assert torch.equal(enc[v]["input_ids"][:, data.PROMPT_LEN:], enc[0]["input_ids"][:, data.PROMPT_LEN:])
        assert torch.equal(enc[v]["labels"], enc[0]["labels"])
        assert not torch.equal(enc[v]["input_ids"][:, :data.PROMPT_LEN], enc[0]["input_ids"][:, :data.PROMPT_LEN])


# ---------------------------------------------------------------- B01 targets

def _gold_setup(seed=0, n=6, v=40):
    base, tau = _rand_dists(n, v, seed, 3.0), _rand_dists(n, v, seed + 1, 0.8)
    gold = torch.randint(0, v, (n,), generator=torch.Generator().manual_seed(seed + 2))
    return base, tau, gold


def test_gold_decomposition_chain_rule():
    """KL(qt||q0) == KL(Bern(a)||Bern(b)) + (1-a) KL(qt_{!g}||q0_{!g}) exactly."""
    base, tau, gold = _gold_setup()
    d = targets.gold_decomposition(tau, base, gold)
    assert torch.allclose(d["s_total"], d["s_gold"] + d["s_red"], atol=1e-5)
    assert (d["s_gold"] >= -1e-7).all() and (d["s_red"] >= -1e-7).all()
    assert ((d["share_red"] >= 0) & (d["share_red"] <= 1 + 1e-6)).all()


def test_gmd_target_is_distribution_with_gold_mass_a():
    base, tau, gold = _gold_setup(seed=3)
    tgt = targets.gmd_target(tau, base, gold)
    assert torch.allclose(tgt.exp().sum(-1), torch.ones(tgt.shape[0]), atol=1e-5)
    a, _ = targets.gold_masses(tau, base, gold)
    assert torch.allclose(tgt.exp().gather(-1, gold.unsqueeze(-1)).squeeze(-1), a, atol=1e-6)


def test_gmd_minimises_displacement_among_same_gold_mass():
    """T has the smallest KL(T||q0) of all distributions with gold mass a; ASU's is larger."""
    base, tau, gold = _gold_setup(seed=5)
    a, _ = targets.gold_masses(tau, base, gold)
    d_gmd = targets.displacement(targets.gmd_target(tau, base, gold), base)
    assert (d_gmd <= targets.displacement(tau, base) + 1e-6).all()
    g = torch.Generator().manual_seed(9)
    onehot = torch.zeros_like(base, dtype=torch.bool).scatter_(-1, gold.unsqueeze(-1), True)
    for _ in range(20):
        r = torch.rand(base.shape, generator=g).masked_fill(onehot, 0.0)
        r = r / r.sum(-1, keepdim=True)
        alt = ((1 - a).unsqueeze(-1) * r).masked_fill(onehot, 0.0) + a.unsqueeze(-1) * onehot.float()
        assert (targets.displacement(alt.clamp_min(1e-30).log(), base) >= d_gmd - 1e-5).all()


def test_gmd_and_decomposition_stable_when_gold_prob_rounds_to_one():
    """Regression (first 1212-2 run): confident positions have gold prob == 1.0 in float32.
    1-p then cancels to 0, which gave NaN/inf in the decomposition and an UNNORMALISED
    GMD target (non-gold mass ~1e4). The target must stay normalised and finite."""
    g = torch.Generator().manual_seed(3)
    z = torch.randn(5, 50, generator=g) * 2
    gold = torch.arange(5)
    rows = torch.arange(5)
    base_logits, tau_logits = z.clone(), z.clone() + 0.3 * torch.randn(5, 50, generator=g)
    base_logits[rows, gold] = 45.0                                   # b == 1.0 exactly in float32
    tau_logits[rows, gold] = torch.tensor([45.0, 3.0, 1.0, 45.0, 6.0])  # a: 1.0 / small / small / 1.0 / mid
    base, tau = F.log_softmax(base_logits, -1), F.log_softmax(tau_logits, -1)
    assert (base.gather(-1, gold[:, None]).exp() == 1.0).all()
    d = targets.gold_decomposition(tau, base, gold)
    for k, v in d.items():
        assert torch.isfinite(v).all(), k
    assert ((d["share_red"] >= 0) & (d["share_red"] <= 1 + 1e-6)).all()
    tgt = targets.gmd_target(tau, base, gold)
    assert torch.isfinite(tgt).all()
    assert torch.allclose(tgt.exp().sum(-1), torch.ones(5), atol=1e-4)
    a, _ = targets.gold_masses(tau, base, gold)
    assert torch.allclose(tgt.exp().gather(-1, gold[:, None]).squeeze(-1), a, atol=1e-6)


def test_gmd_equals_asu_when_no_redistribution():
    """If the smoothed teacher's non-gold part is proportional to the base's, T == q_tau."""
    base = _rand_dists(5, 30, 11, 3.0)
    gold = torch.arange(5) % 30
    a = torch.full((5,), 0.2)
    b = base.exp().gather(-1, gold.unsqueeze(-1)).squeeze(-1)
    onehot = torch.zeros_like(base, dtype=torch.bool).scatter_(-1, gold.unsqueeze(-1), True)
    non_gold = (1 - a).unsqueeze(-1) * base.exp() / (1 - b).unsqueeze(-1)
    tau = (non_gold.masked_fill(onehot, 0.0) + a.unsqueeze(-1) * onehot.float()).clamp_min(1e-30).log()
    assert torch.allclose(targets.gmd_target(tau, base, gold), tau, atol=1e-5)
    assert targets.gold_decomposition(tau, base, gold)["share_red"].abs().max() < 1e-4


def test_gmd_initial_logit_gradient_closed_form():
    """At p = q0 the logit gradient is p - T: gold b-a, non-gold q0 (a-b)/(1-b)."""
    base, tau, gold = _gold_setup(seed=7)
    z = base.clone().requires_grad_(True)
    tgt = targets.gmd_target(tau, base, gold).detach()
    F.kl_div(F.log_softmax(z, -1), tgt, reduction="sum", log_target=True).backward()
    a, b = targets.gold_masses(tau, base, gold)
    onehot = torch.zeros_like(base, dtype=torch.bool).scatter_(-1, gold.unsqueeze(-1), True)
    want = (base.exp() * ((a - b) / (1 - b)).unsqueeze(-1)).masked_fill(onehot, 0.0)
    want = want + onehot.float() * (b - a).unsqueeze(-1)
    assert torch.allclose(z.grad, want, atol=1e-5)


def test_gold_drop_sign_convention():
    """Positive gold_drop = the teacher suppressed gold (forgetting direction)."""
    base = _rand_dists(4, 30, 13, 3.0)
    gold = base.argmax(-1)
    flat = F.log_softmax(base * 0.2, -1)                 # flatter -> gold loses mass
    sharp = F.log_softmax(base * 3.0, -1)                # sharper -> gold gains mass
    assert (targets.gold_decomposition(flat, base, gold)["gold_drop"] > 0).all()
    assert (targets.gold_decomposition(sharp, base, gold)["gold_drop"] < 0).all()


def test_topk_support_has_k_tokens_and_contains_argmax():
    base = _rand_dists(5, 30, 41, 3.0)
    sup = targets.topk_support(base, 8)
    assert (sup.sum(-1) == 8).all() and sup.gather(-1, base.argmax(-1, keepdim=True)).all()
    assert targets.topk_support(base, 10 ** 6).all()


def test_freed_mass_nonnegative_and_zero_on_gold():
    base, tau, gold = _gold_setup(seed=17)
    fm = targets.freed_mass(tau, base, gold)
    assert (fm >= 0).all() and fm.gather(-1, gold.unsqueeze(-1)).abs().max() == 0


# ---------------------------------------------------------------- B03 views

def test_view_average_single_view_is_identity():
    x = _rand_dists(4, 20, 1)
    assert torch.equal(targets.view_average([x], "geo"), x)
    assert torch.equal(targets.view_average([x], "arith"), x)


def test_view_average_is_normalised():
    views = [_rand_dists(4, 20, s) for s in (1, 2, 3)]
    for mode in ("geo", "arith"):
        avg = targets.view_average(views, mode)
        assert torch.allclose(avg.exp().sum(-1), torch.ones(4), atol=1e-5)


def test_view_dispersion_zero_iff_views_equal():
    x = _rand_dists(4, 20, 1)
    assert targets.view_dispersion([x, x.clone(), x.clone()]).abs().max() < 1e-6
    assert (targets.view_dispersion([x, _rand_dists(4, 20, 2), _rand_dists(4, 20, 3)]) > 1e-3).all()


def test_vat_loss_with_one_view_equals_asu_loss():
    ids, labels = _batch()["input_ids"], _batch()["labels"]
    student = copy.deepcopy(_model()).train()
    with torch.no_grad():
        tau_lp = F.log_softmax(_model()(ids, attention_temp=3.0), -1)
    logits = student(ids)
    asu = losses.forget_loss(logits, tau_lp, labels)
    vat = losses.forget_loss(logits, targets.view_average([tau_lp], "geo"), labels)
    assert torch.allclose(asu, vat, atol=1e-7)


# ---------------------------------------------------------------- B02 weights (shared fn, used by D5)

def test_survival_weights_uniform_when_gold_certain_and_mean_one():
    n, t, v = 3, 5, 12
    mask = torch.ones(n, t)
    certain = torch.full((n, t, v), -30.0)
    gold = torch.randint(0, v, (n, t))
    certain.scatter_(-1, gold.unsqueeze(-1), 0.0)
    w, n_eff = targets.survival_weights(F.log_softmax(certain, -1), gold, mask)
    assert torch.allclose(w, torch.ones_like(w), atol=1e-4) and torch.allclose(n_eff, torch.full((n,), float(t)), atol=1e-3)
    unsure = F.log_softmax(torch.randn(n, t, v) * 0.1, -1)
    w2, n_eff2 = targets.survival_weights(unsure, gold, mask)
    assert torch.allclose(w2.mean(-1), torch.ones(n), atol=1e-5)
    assert (w2[:, 1:] <= w2[:, :-1] + 1e-6).all() and (n_eff2 < t).all()


# ---------------------------------------------------------------- loss / grads

def test_total_loss_decomposition():
    student = copy.deepcopy(_model())
    ids, labels = _batch()["input_ids"], _batch()["labels"]
    with torch.no_grad():
        tau_lp = F.log_softmax(_model()(ids, attention_temp=3.0), -1)
    logits = student(ids)
    lf, lr = losses.forget_loss(logits, tau_lp, labels), losses.retain_loss(logits, labels)
    assert torch.allclose(losses.total_loss(lf, lr, 1.0, 1.0), lf + lr, atol=1e-6)
    assert torch.allclose(losses.total_loss(lf, lr, 2.0, 0.5), 2.0 * lf + 0.5 * lr, atol=1e-6)


def test_forget_loss_unit_weights_equals_unweighted():
    ids, labels = _batch()["input_ids"], _batch()["labels"]
    with torch.no_grad():
        tau_lp = F.log_softmax(_model()(ids, attention_temp=3.0), -1)
    logits = _model()(ids)
    ones = torch.ones(ids.shape[0], ids.shape[1] - 1)
    assert torch.allclose(losses.forget_loss(logits, tau_lp, labels), losses.forget_loss(logits, tau_lp, labels, ones), atol=1e-7)


def test_gradient_only_reaches_student():
    student, frozen = copy.deepcopy(_model()), clone_frozen(_model())
    ids, labels = _batch()["input_ids"], _batch()["labels"]
    with torch.no_grad():
        base_lp = F.log_softmax(frozen(ids), -1)
        tau_lp = F.log_softmax(frozen(ids, attention_temp=3.0), -1)
    tgt = targets.gmd_target(tau_lp, base_lp, F.pad(ids[:, 1:], (0, 1)))
    loss = losses.forget_loss(student(ids), tgt, labels)
    assert loss.requires_grad
    loss.backward()
    assert all(p.grad is None for p in frozen.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters())


def test_seed_determinism():
    assert torch.equal(data.make_batch(n=4, seed=5)["input_ids"], data.make_batch(n=4, seed=5)["input_ids"])


# ---------------------------------------------------------------- gates

def _views(identical):
    base = [_rand_dists(12, 40, 100 + v, 3.0) for v in range(3)]
    tau = [_rand_dists(12, 40, 7, 0.5)] * 3 if identical else [_rand_dists(12, 40, 200 + v, 0.5) for v in range(3)]
    return [{"tau": tau[v], "base": base[0] if identical else base[v]} for v in range(3)], torch.randint(0, 40, (12,))


def test_gate_gmd_kills_when_no_leverage():
    base, _, gold = _gold_setup(seed=21, n=8)
    decision, reasons = targets.gate_gmd(targets.gmd_metrics(base, base, gold))
    assert decision == "DIAGNOSTIC_KILL" and reasons


def test_gate_gmd_proceeds_when_leverage_present():
    """A teacher that suppresses gold AND reshapes the rest passes the pre-registered thresholds."""
    base = _rand_dists(40, 40, 22, 3.0)
    gold = base.argmax(-1)
    noise = torch.randn(base.shape, generator=torch.Generator().manual_seed(23))
    tau = F.log_softmax(base * 0.4 + 0.8 * noise, -1)      # flatter + extra redistribution
    m = targets.gmd_metrics(tau, base, gold)
    decision, reasons = targets.gate_gmd(m)                  # default = pre-registered thresholds
    assert decision == "PROCEED", (m, reasons)
    assert m["gold_drop_median"] > 0 and m["share_red_median"] >= 0.25


def test_gate_gmd_kills_when_redistribution_share_small():
    """A teacher that only moves gold mass (non-gold stays proportional to base) must be killed by D1."""
    base = _rand_dists(8, 30, 31, 3.0)
    gold = base.argmax(-1)
    a = torch.full((8,), 0.05)
    b = base.exp().gather(-1, gold.unsqueeze(-1)).squeeze(-1)
    onehot = torch.zeros_like(base, dtype=torch.bool).scatter_(-1, gold.unsqueeze(-1), True)
    tau = ((1 - a).unsqueeze(-1) * base.exp() / (1 - b).unsqueeze(-1)).masked_fill(onehot, 0.0) + a.unsqueeze(-1) * onehot.float()
    decision, reasons = targets.gate_gmd(targets.gmd_metrics(tau.clamp_min(1e-30).log(), base, gold))
    assert decision == "DIAGNOSTIC_KILL" and any("share_red" in r for r in reasons)


def test_gate_vat_rules_both_directions():
    same, gold = _views(identical=True)
    assert targets.gate_vat(targets.vat_metrics(same, gold))[0] == "DIAGNOSTIC_KILL"
    diff, gold = _views(identical=False)
    m = targets.vat_metrics(diff, gold)
    decision, reasons = targets.gate_vat(m, targets.GateThresholds(view_corr_max=0.999))
    assert m["view_dispersion_median"] > 0.01 and decision == "PROCEED", (m, reasons)


# ---------------------------------------------------------------- engine e2e

def _cfg(name, **over):
    cfg = json.loads((ROOT / "configs" / name).read_text())
    for key, val in over.items():
        sect, _, leaf = key.partition(".")
        (cfg[sect] if leaf else cfg).__setitem__(leaf or sect, val)
    return cfg


def _run_cli(cfg):
    out = Path(tempfile.mkdtemp(prefix="methods1212_2-"))
    p = out / "cfg.json"
    p.write_text(json.dumps(cfg))
    proc = subprocess.run([sys.executable, "-B", str(ROOT / "engine.py"), "--config", str(p), "--profile", "tiny",
                           "--train", "--output", str(out / "run")],
                          env=dict(os.environ, OMP_NUM_THREADS="4"), text=True, capture_output=True, timeout=900)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads((out / "run" / "result.json").read_text()), out / "run"


def test_engine_gmd_zero_step_stop():
    """tau=1 gives no leverage: the pre-registered gate must stop at 0 steps, no checkpoint."""
    result, out = _run_cli(_cfg("gmd_tiny.json", **{"teacher.tau": 1.0}))
    assert result["claim_level"] is False and result["status"] == "DIAGNOSTIC_KILL"
    assert result["train"]["steps_completed"] == 0 and result["gate"]["reasons"]
    assert not (out / "checkpoint").exists()


def test_engine_gmd_trains_two_steps_with_nonzero_forget_gradient():
    result, out = _run_cli(_cfg("gmd_tiny.json"))
    assert result["status"] == "COMPLETED" and result["train"]["steps_completed"] == 2
    assert result["train"]["history"][0]["method_only_grad_norm"] > 0
    assert (out / "checkpoint" / "tiny_model.pt").is_file() and result["claim_level"] is False
    for key in ("displacement_median", "gold_drop_median", "share_red_median"):
        assert result["gate"][key] == result["gate"][key]


def test_engine_vat_preregistered_gate_is_consistent():
    """Whatever the gate decides, the result must be self-consistent (kill => 0 steps + reasons)."""
    r = engine.run_tiny(_cfg("vat_tiny.json"), True, tempfile.mkdtemp())
    if r["gate"]["decision"] == "PROCEED":
        assert r["status"] == "COMPLETED" and r["train"]["steps_completed"] == 2
    else:
        assert r["status"] == "DIAGNOSTIC_KILL" and r["train"]["steps_completed"] == 0 and r["gate"]["reasons"]
    assert r["gate"]["view_dispersion_median"] == r["gate"]["view_dispersion_median"]


def test_engine_vat_wiring_trains():
    """Permissive-threshold WIRING config: exercises the multi-view shared-target training path."""
    r = engine.run_tiny(_cfg("vat_tiny_wiring.json"), True, tempfile.mkdtemp())
    assert r["status"] == "COMPLETED" and r["train"]["steps_completed"] == 2
    assert r["train"]["history"][0]["method_only_grad_norm"] > 0 and r["claim_level"] is False


def test_engine_asu_multiview_control_runs():
    r = engine.run_tiny(_cfg("gmd_tiny.json", method="asu_mv"), True, tempfile.mkdtemp())
    assert r["status"] == "COMPLETED" and r["train"]["history"][0]["method_only_grad_norm"] > 0
