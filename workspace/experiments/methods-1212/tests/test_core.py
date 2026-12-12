"""Tests for the A01 CPU synthetic chain.

Runs under pytest (via setup_module) or with the bundled zero-dependency runner
``tests/run_tests.py``. Passing these tests is NOT evidence of forgetting; it is
evidence that the gate and the target construction behave as pre-registered
(see workspace/idea-stage/archive/candidates-1212/A01_*/proposal.md).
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

from core import data, losses, teacher  # noqa: E402
from core.tiny import TinyCausalLM, TinyConfig, clone_frozen  # noqa: E402

_CTX = {}


def setup_module(module=None):
    torch.manual_seed(0)
    cfg = TinyConfig(vocab_size=64, d_model=32, n_layer=2, n_head=4, n_pos=16)
    model = TinyCausalLM(cfg)
    data.pretrain_memorize(model, steps=300, seed=0)
    model.eval()
    _CTX["cfg"] = cfg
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


# ---------------------------------------------------------------- attention

def test_attention_temp_identity():
    """attention_temp=1.0 must be bit-identical to no temperature at all."""
    ids = _batch()["input_ids"]
    with torch.no_grad():
        a = _model()(ids, attention_temp=None)
        b = _model()(ids, attention_temp=1.0)
    assert torch.equal(a, b)


def test_attention_temp_increases_attention_entropy():
    """softmax(z/tau) has larger entropy than softmax(z) for tau>1."""
    ids = _batch()["input_ids"]
    with torch.no_grad():
        _, attn0 = _model()(ids, attention_temp=None, return_attn=True)
        _, attn3 = _model()(ids, attention_temp=3.0, return_attn=True)
    for a0, a3 in zip(attn0, attn3):
        h0 = -(a0.clamp_min(1e-12).log() * a0).sum(-1).mean()
        h3 = -(a3.clamp_min(1e-12).log() * a3).sum(-1).mean()
        assert h3 > h0 + 1e-6


def test_layers_id_is_respected():
    """Smoothing only layer 0 must differ from both the base and the full-layer run."""
    ids = _batch()["input_ids"]
    with torch.no_grad():
        base = _model()(ids, attention_temp=None)
        only0 = _model()(ids, attention_temp=3.0, layers_id=[0])
        every = _model()(ids, attention_temp=3.0, layers_id=None)
    assert not torch.allclose(base, only0, atol=1e-5)
    assert not torch.allclose(only0, every, atol=1e-5)
    assert not torch.allclose(base, every, atol=1e-5)
    with torch.no_grad():
        _, attn_only0 = _model()(ids, attention_temp=3.0, layers_id=[0], return_attn=True)
        _, attn_base = _model()(ids, attention_temp=None, return_attn=True)
    assert torch.allclose(attn_only0[1], attn_base[1], atol=1e-6)
    assert not torch.allclose(attn_only0[0], attn_base[0], atol=1e-6)


def test_student_forward_has_no_teacher_path():
    """Deployment forward must not need tau; tau defaults to None and changes nothing."""
    ids = _batch()["input_ids"]
    with torch.no_grad():
        logits = _model()(ids)
    assert torch.isfinite(logits).all()
    assert torch.equal(logits, _model()(ids, attention_temp=None))


# ---------------------------------------------------------------- span / masks

def test_answer_span_mask_matches_contract():
    """Loss positions must be answer tokens only; the prompt's last token is never a target."""
    labels = _batch()["labels"]
    mask = losses.shift_mask(labels)
    assert mask.shape == (labels.shape[0], labels.shape[1] - 1)
    for b in range(labels.shape[0]):
        kept = labels[b, 1:][mask[b]]
        assert kept.numel() == data.ANSWER_LEN
        for tok in kept.tolist():
            assert tok in data.ANSWER_VOCAB
    assert (labels[:, :data.PROMPT_LEN] == -100).all()


def test_loss_domain_is_answer_span():
    """Per-position loss must be zero outside the mask and positive inside."""
    ids, labels = _batch()["input_ids"], _batch()["labels"]
    with torch.no_grad():
        logits = _model()(ids)
    per_pos = losses.position_nll(logits, labels)
    mask = losses.shift_mask(labels)
    assert per_pos[~mask].abs().max() == 0
    assert per_pos[mask].min() > 0


# ---------------------------------------------------------------- targets

def test_asu_kl_matches_manual():
    torch.manual_seed(3)
    q = F.log_softmax(torch.randn(4, 64), -1)
    p = F.log_softmax(torch.randn(4, 64), -1)
    got = teacher.kl_positions(p, q)
    want = (q.exp() * (q - p)).sum(-1)
    assert torch.allclose(got, want, atol=1e-6)


def test_sat_target_is_a_distribution():
    ids = _batch()["input_ids"]
    with torch.no_grad():
        base_lp = teacher.log_probs(_model(), ids, tau=None)
        tau_lp = teacher.log_probs(_model(), ids, tau=3.0)
    support = teacher.topk_support(base_lp, k=8)
    tgt_lp, z = teacher.sat_target(tau_lp, support)
    prob = tgt_lp.exp()
    assert torch.allclose(prob.sum(-1), torch.ones_like(prob.sum(-1)), atol=1e-5)
    assert (prob >= 0).all()
    assert prob[~support].abs().max() < 1e-8
    assert torch.allclose(z, tau_lp.exp().masked_fill(~support, 0).sum(-1), atol=1e-5)


def test_sat_reduces_to_asu_when_k_is_vocab():
    """k = |V| is the identity: the support-admissible target must equal ASU's target."""
    ids = _batch()["input_ids"]
    with torch.no_grad():
        base_lp = teacher.log_probs(_model(), ids, tau=None)
        tau_lp = teacher.log_probs(_model(), ids, tau=3.0)
    support = teacher.topk_support(base_lp, k=base_lp.shape[-1])
    tgt_lp, z = teacher.sat_target(tau_lp, support)
    assert torch.allclose(z, torch.ones_like(z), atol=1e-5)
    assert torch.allclose(tgt_lp, tau_lp, atol=1e-5)


def test_sat_is_conditional_renormalisation():
    ids = _batch()["input_ids"]
    with torch.no_grad():
        base_lp = teacher.log_probs(_model(), ids, tau=None)
        tau_lp = teacher.log_probs(_model(), ids, tau=3.0)
    support = teacher.topk_support(base_lp, k=8)
    tgt_prob = teacher.sat_target(tau_lp, support)[0].exp()
    tau_prob = tau_lp.exp()
    ratio = tgt_prob[support] / tau_prob[support]
    assert torch.allclose(ratio, torch.full_like(ratio, ratio[0].item()), atol=1e-4)


def test_out_of_support_increment_is_zero_at_tau1():
    """The A01 leverage quantity is an *increment*; with no smoothing it must vanish."""
    ids = _batch()["input_ids"]
    with torch.no_grad():
        base_lp = teacher.log_probs(_model(), ids, tau=None)
    support = teacher.topk_support(base_lp, k=8)
    rho = teacher.out_of_support_increment(base_lp, base_lp, support)
    assert rho.abs().max() < 1e-7

    with torch.no_grad():
        tau_lp = teacher.log_probs(_model(), ids, tau=3.0)
    rho3 = teacher.out_of_support_increment(tau_lp, base_lp, support)
    assert (rho3 >= 0).all()
    assert rho3.max() > 0


def test_displacement_is_kl_and_nonnegative():
    ids = _batch()["input_ids"]
    with torch.no_grad():
        base_lp = teacher.log_probs(_model(), ids, tau=None)
        tau_lp = teacher.log_probs(_model(), ids, tau=3.0)
    d = teacher.displacement(tau_lp, base_lp)
    assert (d >= -1e-6).all()
    assert torch.allclose(d, teacher.kl_positions(tau_lp, base_lp), atol=1e-6)


# ---------------------------------------------------------------- gate

def _mk_logits(sharp_scale=1.0, n=64):
    torch.manual_seed(7)
    base = torch.randn(1, 3, n) * 4.0
    return base * sharp_scale


def test_gate_kills_when_no_leverage():
    base_lp = F.log_softmax(_mk_logits(1.0), -1)
    tau_lp = base_lp.clone()
    support = teacher.topk_support(base_lp, k=8)
    metrics = teacher.gate_metrics(tau_lp, base_lp, support)
    decision, reasons = teacher.gate(metrics, teacher.GateThresholds())
    assert decision == "DIAGNOSTIC_KILL"
    assert reasons


def test_gate_proceeds_when_leverage_present():
    base_lp = F.log_softmax(_mk_logits(1.0), -1)
    tau_lp = F.log_softmax(_mk_logits(0.15), -1)
    support = teacher.topk_support(base_lp, k=8)
    metrics = teacher.gate_metrics(tau_lp, base_lp, support)
    decision, reasons = teacher.gate(metrics, teacher.GateThresholds())
    assert decision == "PROCEED", reasons


# ---------------------------------------------------------------- loss / grads

def test_total_loss_decomposition():
    student = copy.deepcopy(_model())
    ids, labels = _batch()["input_ids"], _batch()["labels"]
    with torch.no_grad():
        base_lp = teacher.log_probs(_model(), ids, tau=None)
        tau_lp = teacher.log_probs(_model(), ids, tau=3.0)
    support = teacher.topk_support(base_lp, k=8)
    tgt_lp, _ = teacher.sat_target(tau_lp, support)
    logits = student(ids)
    lf = losses.forget_loss(logits, tgt_lp, labels)
    lr = losses.retain_loss(logits, labels)
    total = losses.total_loss(lf, lr, lam_f=1.0, beta=1.0)
    assert torch.allclose(total, lf + lr, atol=1e-6)
    total2 = losses.total_loss(lf, lr, lam_f=2.0, beta=0.5)
    assert torch.allclose(total2, 2.0 * lf + 0.5 * lr, atol=1e-6)


def test_gradient_only_reaches_student():
    student = copy.deepcopy(_model())
    frozen = clone_frozen(_model())
    ids, labels = _batch()["input_ids"], _batch()["labels"]
    with torch.no_grad():
        base_lp = teacher.log_probs(frozen, ids, tau=None)
        tau_lp = teacher.log_probs(frozen, ids, tau=3.0)
    support = teacher.topk_support(base_lp, k=8)
    tgt_lp, _ = teacher.sat_target(tau_lp, support)
    logits = student(ids)
    loss = losses.forget_loss(logits, tgt_lp, labels)
    assert loss.requires_grad
    loss.backward()
    assert all(p.grad is None for p in frozen.parameters())
    grads = [p.grad for p in student.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)


def test_seed_determinism():
    b1 = data.make_batch(n=4, seed=5)
    b2 = data.make_batch(n=4, seed=5)
    assert torch.equal(b1["input_ids"], b2["input_ids"])


# ---------------------------------------------------------------- engine e2e

def _run_engine(tau):
    out_dir = Path(tempfile.mkdtemp(prefix=f"methods1212-tau{tau}-"))
    cfg_path = ROOT / "configs" / "a01_sat.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["teacher"]["tau"] = tau
    p = out_dir / f"cfg_tau{tau}.json"
    p.write_text(json.dumps(cfg))
    cmd = [sys.executable, "-B", str(ROOT / "engine.py"), "--config", str(p),
           "--profile", "tiny", "--train", "--output", str(out_dir / "run")]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads((out_dir / "run" / "result.json").read_text()), out_dir / "run"


def test_engine_zero_step_stop():
    """tau=1 gives no leverage: the pre-registered gate must stop at 0 steps."""
    result, out = _run_engine(tau=1.0)
    assert result["claim_level"] is False
    assert result["status"] == "DIAGNOSTIC_KILL"
    assert result["train"]["steps_completed"] == 0
    assert result["gate"]["reasons"]
    assert not (out / "checkpoint").exists()


def test_engine_train_two_steps():
    """tau=3 gives leverage: two steps run, the forget gradient is non-zero."""
    result, out = _run_engine(tau=3.0)
    assert result["status"] == "COMPLETED"
    assert result["train"]["steps_completed"] == 2
    assert result["train"]["history"][0]["method_only_grad_norm"] > 0
    assert (out / "checkpoint" / "tiny_model.pt").is_file()
    assert result["claim_level"] is False


def test_engine_records_gate_metrics():
    result, _ = _run_engine(tau=3.0)
    g = result["gate"]
    for key in ("displacement_median", "support_increment_median", "support_increment_p90"):
        assert key in g
        assert g[key] == g[key]
