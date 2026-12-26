"""Frozen-model operators: post-slot differences, pre-slot gains and retain KL."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn

from alignment import Aligned, RetainExample, question_ids


@dataclass(frozen=True)
class Branch:
    name: str
    linear: nn.Linear
    width: int

    @property
    def groups(self) -> int:
        return self.linear.in_features // self.width

    def columns(self, group: int) -> slice:
        if not 0 <= group < self.groups:
            raise ValueError(f"{self.name}: invalid group {group}")
        return slice(group * self.width, (group + 1) * self.width)


def mean_cross(d: torch.Tensor, gram: torch.Tensor, width: int, normalizer: torch.Tensor):
    """Compute Mean/Cross scores of three W_j d_k without materializing residual vectors."""
    if width == 1:
        dots = d[:, None] * d[None, :] * gram
    else:
        u = d.reshape(3, -1, width)
        dots = torch.einsum("kga,gab,lgb->klg", u, gram, u)
    mean = dots.mean(dim=(0, 1)).clamp_min(0) / normalizer
    cross = ((dots[0, 1] + dots[0, 2] + dots[1, 2]) / 3).clamp_min(0) / normalizer
    return mean, cross


def margin(logits: torch.Tensor, value_ids: Tuple[int, ...]) -> torch.Tensor:
    return logits[value_ids[0]] - logits[list(value_ids[1:])].mean()


def read_scores(logits: torch.Tensor, value_ids: Tuple[int, ...]) -> dict:
    return {"m": margin(logits, value_ids).item(), "s": logits.log_softmax(-1)[value_ids[0]].item()}


def forward_kl(original: torch.Tensor, changed: torch.Tensor) -> float:
    """Inputs are [answer token, vocab] log probabilities in float32."""
    token_kl = (original.exp() * (original - changed)).sum(-1)
    if not torch.isfinite(token_kl).all():
        raise ValueError("nonfinite retain KL")
    return float(token_kl.clamp_min(0).sum())


class OperatorModel:
    def __init__(self, model: nn.Module):
        self.model = model.eval().requires_grad_(False)
        self.backbone = model.model
        self.device = next(model.parameters()).device
        self.branches = []
        n_heads = model.config.num_attention_heads
        for layer_id, layer in enumerate(self.backbone.layers):
            attn, mlp = layer.self_attn.o_proj, layer.mlp.down_proj
            if not isinstance(attn, nn.Linear) or not isinstance(mlp, nn.Linear) or attn.in_features % n_heads:
                raise ValueError("expected unsplit Llama nn.Linear attention and MLP projections")
            self.branches.extend((Branch(f"{layer_id}:attn", attn, attn.in_features // n_heads),
                                  Branch(f"{layer_id}:mlp", mlp, 1)))
        self.by_name = {b.name: b for b in self.branches}
        self.size = sum(b.groups for b in self.branches)
        self._grams = None

    def ids_tensor(self, ids) -> torch.Tensor:
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def candidate(self, flat_index: int) -> str:
        if flat_index < 0:
            raise ValueError("negative candidate index")
        for b in self.branches:
            if flat_index < b.groups:
                return f"{b.name}:{flat_index}"
            flat_index -= b.groups
        raise ValueError("candidate index outside library")

    def locate(self, candidate: str):
        name, group = candidate.rsplit(":", 1)
        if name not in self.by_name:
            raise ValueError(f"unknown branch: {name}")
        branch = self.by_name[name]
        return branch, branch.columns(int(group))

    def logits(self, ids, positions) -> torch.Tensor:
        out = self.model(self.ids_tensor(ids), use_cache=False).logits
        return out[0, positions].float()

    @torch.no_grad()
    def capture(self, ids, positions) -> dict:
        captured, hooks = {}, []

        def hook(name):
            def save(_, inputs):
                captured[name] = inputs[0][0, positions].detach().to(device="cpu", dtype=torch.float32)
            return save

        try:
            for b in self.branches:
                hooks.append(b.linear.register_forward_pre_hook(hook(b.name)))
            self.backbone(self.ids_tensor(ids), use_cache=False)
        finally:
            for handle in hooks:
                handle.remove()
        if set(captured) != set(self.by_name):
            raise ValueError("linear hooks did not run; the checkpoint may bypass projection modules")
        return captured

    @torch.no_grad()
    def grams(self) -> dict:
        if self._grams is None:
            self._grams = {}
            for b in self.branches:
                w = b.linear.weight.detach()
                if b.width == 1:
                    value = torch.cat([c.float().square().sum(0).cpu() for c in w.split(1024, dim=1)])
                else:
                    blocks = w.T.reshape(b.groups, b.width, w.size(0)).float()
                    value = torch.bmm(blocks, blocks.transpose(1, 2)).cpu()
                self._grams[b.name] = value
        return self._grams

    @torch.no_grad()
    def normalizers(self, examples) -> dict:
        grams, count = self.grams(), 0
        sums = {b.name: torch.zeros(b.groups) for b in self.branches}
        for item in examples:
            features = self.capture(item.ids, list(item.positions))
            count += len(item.positions)
            for b in self.branches:
                x, g = features[b.name], grams[b.name]
                if b.width == 1:
                    sums[b.name] += x.square().sum(0) * g
                else:
                    x = x.reshape(len(item.positions), b.groups, b.width)
                    sums[b.name] += torch.einsum("tga,gab,tgb->g", x, g, x).clamp_min(0)
        if not count:
            raise ValueError("no retain tokens for normalizing activation differences")
        return {name: score / count + 1e-8 for name, score in sums.items()}

    @torch.no_grad()
    def posterior(self, aligned: Aligned, normalizers):
        def collect(marker):
            return self.capture(marker.ids[:marker.position + 1], marker.position)

        factual = [collect(mark) for mark in aligned.factual]
        neutral = [collect(mark) for mark in aligned.neutral]
        means, crosses = [], []
        grams = self.grams()
        for b in self.branches:
            x = torch.stack([draw[b.name] for draw in factual])
            nc = torch.stack([draw[b.name] for draw in neutral])
            d = (x[:1] - x[1:]) - (nc[:1] - nc[1:])
            m, c = mean_cross(d, grams[b.name], b.width, normalizers[b.name])
            means.append(m)
            crosses.append(c)
        return torch.cat(means), torch.cat(crosses)

    @torch.enable_grad()
    def signed_gradients(self, aligned: Aligned):
        # A shared gain per input channel; head groups sum their channel derivatives.
        gains = [torch.zeros(b.linear.in_features, device=self.device, requires_grad=True) for b in self.branches]
        hooks = []

        def hook(amount):
            def scale(_, inputs):
                x = inputs[0]
                return ((x.float() * (1 - amount)).to(x.dtype), *inputs[1:])
            return scale

        try:
            for b, amount in zip(self.branches, gains):
                hooks.append(b.linear.register_forward_pre_hook(hook(amount)))
            logits = self.logits(aligned.prefix, -1)
            raw = torch.autograd.grad(margin(logits, aligned.value_ids), gains)
        finally:
            for handle in hooks:
                handle.remove()
        g = torch.cat([(-r.reshape(b.groups, b.width).sum(1)).detach().cpu()
                       for b, r in zip(self.branches, raw)])
        if not torch.isfinite(g).all():
            raise ValueError("nonfinite answer-before gain gradient")
        return g

    @contextmanager
    def attenuate(self, candidate: Optional[str], dose: float):
        if candidate is None:
            if dose != 0:
                raise ValueError("a no-op candidate requires a zero dose")
            yield
            return
        branch, columns = self.locate(candidate)
        if not 0 <= dose < 1:
            raise ValueError("gain attenuation must be in [0, 1)")

        def hook(_, inputs):
            x = inputs[0]
            out = x.clone()
            out[..., columns] = (x[..., columns].float() * (1 - dose)).to(x.dtype)
            return (out, *inputs[1:])

        handle = branch.linear.register_forward_pre_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    @contextmanager
    def temporary_merge(self, candidate: str, dose: float):
        branch, columns = self.locate(candidate)
        if not 0 <= dose < 1:
            raise ValueError("gain attenuation must be in [0, 1)")
        with torch.no_grad():
            target = branch.linear.weight[:, columns]
            saved = target.detach().clone()
            try:
                target.copy_((saved.float() * (1 - dose)).to(saved.dtype))
                yield not torch.equal(saved, target)
            finally:
                target.copy_(saved)

    @torch.no_grad()
    def calibration(self, aligned: Aligned, candidate: str, dose: float) -> dict:
        p, v = aligned.prefix, aligned.value_ids
        base = self.logits(p, -1)
        prefix_error = max(float((self.logits(m.ids, len(p) - 1) - base).abs().max()) for m in aligned.factual)
        with self.attenuate(candidate, 0):
            zero_error = float((self.logits(p, -1) - base).abs().max())
        with self.attenuate(candidate, dose):
            attenuated = self.logits(p, -1)
        with self.temporary_merge(candidate, dose) as changed_weight:
            merged = self.logits(p, -1)
        return {"prefix_max_abs_error": prefix_error, "zero_max_abs_error": zero_error,
                "hook_merge_max_abs_error": float((attenuated - merged).abs().max()),
                "nonzero_logit_max_abs_change": float((base - attenuated).abs().max()),
                "changed_weight": changed_weight,
                "finite_margin_drop": float(margin(base, v) - margin(attenuated, v))}

    @torch.no_grad()
    def prefix_scores(self, aligned: Aligned) -> dict:
        return read_scores(self.logits(aligned.prefix, -1), aligned.value_ids)

    @torch.no_grad()
    def retain_logp(self, example: RetainExample) -> torch.Tensor:
        return self.logits(example.ids, list(example.positions)).log_softmax(-1).cpu()

    @torch.no_grad()
    def generate(self, tokenizer, question: str, max_new_tokens: int) -> dict:
        ids = self.ids_tensor(question_ids(tokenizer, question))
        answer = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                     max_new_tokens=max_new_tokens, num_beams=1, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id)[0, ids.size(1):].tolist()
        return {"answer": tokenizer.decode(answer, skip_special_tokens=True),
                "token_count": len(answer),
                "hit_length_limit": len(answer) == max_new_tokens and answer[-1] != tokenizer.eos_token_id}


def load_checkpoint(path: Path, device: str, dtype: str):
    if not path.is_dir():
        raise ValueError("--model-dir must be an explicit local checkpoint directory")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    required = {"model_type": "llama", "num_hidden_layers": 32, "hidden_size": 4096,
                "num_attention_heads": 32, "num_key_value_heads": 32,
                "intermediate_size": 11008, "vocab_size": 32000}
    if any(getattr(config, key, None) != value for key, value in required.items()):
        raise ValueError("checkpoint must match the TOFU Llama-2 7B architecture")
    if getattr(config, "pretraining_tp", 1) != 1:
        raise ValueError("pretraining_tp != 1 can bypass projection hooks")
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True, trust_remote_code=False)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError("a fast Llama tokenizer with offsets and EOS is required")
    model = AutoModelForCausalLM.from_pretrained(
        path, config=config, torch_dtype=getattr(torch, dtype), local_files_only=True, trust_remote_code=False,
    ).to(device)
    return OperatorModel(model), tokenizer
