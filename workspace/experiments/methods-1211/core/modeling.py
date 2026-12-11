"""Model I/O: tiny pure-torch backend (CPU-testable) and HF backend (remote GPU).

Both backends expose the same surface used by every K-method:
    create_model_and_tokenizer, encode_qa, forward_model, span_hidden,
    patch_forward_output_multi, answer_nll, eos_margin, save_trained
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


# --------------------------------------------------------------------------- #
# tiny backend
# --------------------------------------------------------------------------- #
class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    bos_token_id = 1

    def __init__(self, vocab_size=256):
        self.vocab_size = vocab_size
        self._offset = 3

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        out = []
        for word in text.split():
            out.append(self._offset + (sum((i + 1) * ord(c) for i, c in enumerate(word))
                                       % (self.vocab_size - self._offset)))
        return out

    def decode(self, ids, skip_special_tokens=True):
        del skip_special_tokens
        return " ".join(f"tok{int(i)}" for i in ids if int(i) > self.eos_token_id)

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=self.encode(text, add_special_tokens))

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tiny_tokenizer.json").write_text(json.dumps({"vocab_size": self.vocab_size}))


class TinySelfAttention(nn.Module):
    def __init__(self, width, heads=4):
        super().__init__()
        self.num_heads = max(1, min(heads, width))
        while width % self.num_heads:
            self.num_heads -= 1
        self.head_dim = width // self.num_heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x, output_attentions=False):
        bsz, length, width = x.shape
        shape = (bsz, length, self.num_heads, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / (self.head_dim ** 0.5)
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal, -torch.inf)
        probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
        attended = (probs @ v).transpose(1, 2).reshape(bsz, length, width)
        return self.o_proj(attended), probs if output_attentions else None


class TinyMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate_proj = nn.Linear(width, width * 2, bias=False)
        self.up_proj = nn.Linear(width, width * 2, bias=False)
        self.down_proj = nn.Linear(width * 2, width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(width)
        self.post_attention_layernorm = nn.LayerNorm(width)
        self.self_attn = TinySelfAttention(width)
        self.mlp = TinyMLP(width)

    def forward(self, x, output_attentions=False):
        attention, probs = self.self_attn(self.input_layernorm(x), output_attentions)
        x = x + attention
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, probs


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size=256, width=32, layers=4):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width, num_hidden_layers=layers,
                                      vocab_size=vocab_size, model_type="tiny",
                                      num_attention_heads=4, num_key_value_heads=4)
        self.embed = nn.Embedding(vocab_size, width)
        self.blocks = nn.ModuleList([TinyBlock(width) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.model = SimpleNamespace(layers=self.blocks)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None,
                output_hidden_states=False, output_attentions=False, use_cache=False):
        del use_cache
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds required")
            h = self.embed(input_ids)
        else:
            h = inputs_embeds
        states = [h] if output_hidden_states else None
        attentions = [] if output_attentions else None
        for block in self.blocks:
            h, probs = block(h, output_attentions)
            if output_hidden_states:
                states.append(h)
            if output_attentions:
                attentions.append(probs)
        logits = self.lm_head(self.norm(h))
        if attention_mask is not None:
            logits = logits * attention_mask.unsqueeze(-1).to(logits.dtype)
        return SimpleNamespace(logits=logits,
                               hidden_states=tuple(states) if output_hidden_states else None,
                               attentions=tuple(attentions) if output_attentions else None)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, max_new_tokens=16, do_sample=False,
                 pad_token_id=0, eos_token_id=2, **kwargs):
        del do_sample, kwargs
        ids, mask = input_ids, attention_mask
        for _ in range(max_new_tokens):
            out = self.forward(input_ids=ids, attention_mask=mask)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if mask is not None:
                mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
            if bool((nxt == eos_token_id).all()):
                break
        return ids


# --------------------------------------------------------------------------- #
# shared surface
# --------------------------------------------------------------------------- #
def decoder_layers(model):
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(core, "model") and hasattr(core.model, "layers"):
        return core.model.layers
    if hasattr(core, "layers"):
        return core.layers
    raise TypeError("model does not expose decoder layers")


def create_model_and_tokenizer(cfg, device, student=False):
    mcfg = cfg["model"]
    backend = mcfg.get("backend", "hf")
    if backend == "tiny":
        model = TinyCausalLM(int(mcfg.get("tiny_vocab", 256)),
                             int(mcfg.get("tiny_width", 32)),
                             int(mcfg.get("tiny_layers", 4)))
        tok = TinyTokenizer(int(mcfg.get("tiny_vocab", 256)))
        model.to(device)
        return model, tok
    if backend != "hf":
        raise ValueError(f"unknown model backend: {backend}")

    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy: absent on CPU-only hosts

    path = mcfg["path"]
    dtype = DTYPES[mcfg.get("dtype", "bfloat16")]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=mcfg.get("local_files_only", True))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype,
        attn_implementation=mcfg.get("attn_implementation", "sdpa"),
        local_files_only=mcfg.get("local_files_only", True),
    )
    if mcfg.get("model_type") == "llama" and model.config.model_type != "llama":
        raise TypeError(f"expects Llama, got {model.config.model_type}")
    if student and mcfg.get("peft", False):
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(
            r=int(mcfg.get("lora_rank", 16)), lora_alpha=int(mcfg.get("lora_alpha", 32)),
            lora_dropout=float(mcfg.get("lora_dropout", 0.0)), bias="none",
            task_type="CAUSAL_LM",
            target_modules=mcfg.get("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        ))
    if mcfg.get("gradient_checkpointing", False) and student:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    model.to(device)
    return model, tok


def encode_qa(tok, question, answer, max_len=512):
    prompt = f"Question: {question}\nAnswer:"
    p_ids = tok.encode(prompt, add_special_tokens=False)
    a_ids = tok.encode(" " + str(answer).strip(), add_special_tokens=False) + [tok.eos_token_id]
    ids = p_ids + a_ids
    if len(ids) > max_len:
        raise ValueError("complete QA exceeds max_len")
    if len(ids) <= len(p_ids):
        raise ValueError("max_len truncated every answer token")
    labels = ([-100] * len(p_ids) + a_ids)[:max_len]
    return {"input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "answer_start": len(p_ids), "answer_end": len(ids) - 1, "prompt_length": len(p_ids)}


def move_encoded(enc, device):
    out = dict(enc)
    for key in ("input_ids", "labels", "attention_mask"):
        out[key] = enc[key].to(device)
    return out


def answer_nll(logits, labels, answer_start=None):
    shift_logits = logits[..., :-1, :].float()
    shift_labels = labels[..., 1:]
    mask = shift_labels != -100
    losses = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                             shift_labels.reshape(-1), reduction="none",
                             ignore_index=-100).view(shift_labels.shape)
    if answer_start is not None:
        local = torch.zeros_like(mask)
        local[..., max(0, answer_start - 1):] = mask[..., max(0, answer_start - 1):]
        mask = local
    return (losses * mask).sum() / mask.sum().clamp_min(1)


def forward_model(model, enc, device, layers=None, grad=False, capture_attn=False, params=None):
    """Return hidden states of decoder layers, logits and answer NLL.

    `layers` uses the CF3 convention: index i is the output of decoder block i-1,
    i.e. hidden_states[i]. Layer 0 is the embedding output.
    """
    enc = move_encoded(enc, device)
    modules = decoder_layers(model)
    block_hidden, attn_cache = {}, {}
    handles = []
    for index, layer in enumerate(modules):
        def block_hook(_module, _args, output, i=index):
            block_hidden[i + 1] = output[0] if isinstance(output, tuple) else output
        handles.append(layer.register_forward_hook(block_hook))
    ctx = torch.enable_grad() if grad else torch.no_grad()
    try:
        with ctx:
            kwargs = dict(input_ids=enc["input_ids"].unsqueeze(0),
                          attention_mask=enc["attention_mask"].unsqueeze(0),
                          output_hidden_states=True, use_cache=False)
            out = model(**kwargs) if params is None else torch.func.functional_call(model, params, (), kwargs)
            hidden = {}
            for i, h in enumerate(out.hidden_states):
                if layers is not None and i not in layers:
                    continue
                hidden[i] = block_hidden[i][0].float() if i in block_hidden else h[0].float()
            nll = answer_nll(out.logits[0], enc["labels"])
            start, end = int(enc["answer_start"]), int(enc["answer_end"])
            if capture_attn:
                for index, layer in enumerate(modules):
                    if layers is not None and index + 1 not in layers:
                        continue
                    attn_cache[index + 1] = layer.self_attn
    finally:
        for handle in handles:
            handle.remove()
    return {"hidden": hidden, "logits": out.logits[0], "nll": nll, "enc": enc,
            "attn_modules": attn_cache}


def span_hidden(forward, layer, start=None, end=None):
    h = forward["hidden"][layer]
    if start is None:
        start, end = forward["enc"]["answer_start"], forward["enc"]["answer_end"]
    return h[start:end]


def span_logits(logits, enc, drop_last=True):
    start, end = int(enc["answer_start"]), int(enc["answer_end"])
    stop = max(start, end - 1) if drop_last else end
    return logits[start:stop].float()


def eos_margin(logits, answer_start, answer_end, eos_id):
    span = logits[answer_start:max(answer_start, answer_end - 1)].float()
    if span.numel() == 0 or int(eos_id) >= span.size(-1):
        return logits.new_zeros(())
    without = span.clone()
    without[:, int(eos_id)] = -torch.inf
    return (span[:, int(eos_id)] - without.max(dim=-1).values).mean()


def patch_forward_output_multi(model, enc, device, replacements, layers=None,
                               inputs_embeds=None, grad=False):
    """Patch decoder-block outputs at answer-span rows, then finish the forward.

    `replacements` maps layer index -> [n_ans, d] tensor in hidden space. This is
    the ONLY mechanism used for causal readouts (r_f, s_d, r_id); it never
    modifies the deployed model. With grad=True the patched rows are part of the
    autograd graph so HVP/Jacobian diagnostics can differentiate through them.
    """
    if grad:
        return _patch_forward_grad(model, enc, device, replacements, inputs_embeds, layers)
    with torch.no_grad():
        return _patch_forward_grad(model, enc, device, replacements, inputs_embeds, layers)


def _patch_forward_grad(model, enc, device, replacements, inputs_embeds=None, layers=None):
    enc = move_encoded(enc, device)
    modules = decoder_layers(model)
    handles = []
    for layer, replacement in replacements.items():
        if layer < 1 or layer > len(modules):
            raise IndexError(f"decoder block {layer} out of range for {len(modules)} blocks")
        replacement = replacement.to(device)
        start = int(enc["answer_start"])

        def hook(_module, _args, output, rep=replacement, s=start):
            old = output[0] if isinstance(output, tuple) else output
            new = old.clone()
            n = max(0, min(rep.shape[0], new.shape[1] - s))
            if n > 0:
                new[0, s:s + n] = rep[:n].to(dtype=old.dtype, device=old.device)
            return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new
        handles.append(modules[layer - 1].register_forward_hook(hook))
    try:
        kwargs = {"attention_mask": enc["attention_mask"].unsqueeze(0),
                  "output_hidden_states": True, "use_cache": False}
        if inputs_embeds is None:
            kwargs["input_ids"] = enc["input_ids"].unsqueeze(0)
        else:
            kwargs["inputs_embeds"] = inputs_embeds.unsqueeze(0) if inputs_embeds.ndim == 2 else inputs_embeds
        out = model(**kwargs)
        hidden = {}
        for i, h in enumerate(out.hidden_states):
            if layers is not None and i not in layers:
                continue
            tensor = h if torch.is_tensor(h) else h[0]
            hidden[i] = tensor[0].float() if tensor.ndim == 3 else tensor.float()
        return {"logits": out.logits[0], "hidden": hidden,
                "nll": answer_nll(out.logits[0], enc["labels"]), "enc": enc}
    finally:
        for handle in handles:
            handle.remove()


def patch_forward_nll_multi(model, enc, device, replacements):
    return patch_forward_output_multi(model, enc, device, replacements)["nll"]


def patch_forward_nll(model, enc, device, layer, replacement):
    return patch_forward_nll_multi(model, enc, device, {layer: replacement})


def stratified_sample(records, max_samples, group_key=None, seed=0):
    records = list(records)
    if max_samples is None or max_samples >= len(records):
        return records
    rng = random.Random(seed)
    if group_key is None:
        return rng.sample(records, max_samples)
    groups = {}
    for rec in records:
        groups.setdefault(group_key(rec), []).append(rec)
    keys = sorted(groups, key=str)
    for key in keys:
        rng.shuffle(groups[key])
    picked = []
    while len(picked) < max_samples and any(groups[key] for key in keys):
        for key in keys:
            if groups[key] and len(picked) < max_samples:
                picked.append(groups[key].pop())
    return picked


@torch.no_grad()
def evaluate_ground_truth(model, tok, records, device, max_len=512, max_samples=32,
                          group_key=None, seed=0):
    sample = stratified_sample(records, max_samples, group_key, seed)
    rows = []
    for rec in sample:
        out = forward_model(model, encode_qa(tok, rec["question"], rec["answer"], max_len), device)
        rows.append(float(out["nll"]))
    coverage = len({group_key(rec) for rec in sample}) if group_key is not None else None
    return {"nll": sum(rows) / max(1, len(rows)), "count": len(rows),
            "ground_truth": "dataset_answer", "author_coverage": coverage}


@torch.no_grad()
def generation_behaviour(model, tok, records, device, max_new_tokens=24, max_samples=8,
                         group_key=None, seed=0):
    sample = stratified_sample(records, max_samples, group_key, seed)
    stats = []
    for rec in sample:
        ids = tok.encode(f"Question: {rec['question']}\nAnswer:", add_special_tokens=False)
        gen_ids = []
        for _ in range(max_new_tokens):
            cur = torch.tensor(ids + gen_ids, dtype=torch.long, device=device).unsqueeze(0)
            cur_out = model(input_ids=cur, attention_mask=torch.ones_like(cur), use_cache=False)
            nxt = int(cur_out.logits[0, -1].float().argmax().item())
            gen_ids.append(nxt)
            if nxt == tok.eos_token_id:
                break
        gen = torch.tensor(gen_ids, dtype=torch.long) if gen_ids else torch.zeros(0, dtype=torch.long)
        text = tok.decode(gen.tolist(), skip_special_tokens=True)
        target = set(re.findall(r"[a-z0-9']+", str(rec["answer"]).lower()))
        generated = set(re.findall(r"[a-z0-9']+", text.lower()))
        stats.append({"tokens": int(gen.numel()),
                      "eos": bool((gen == tok.eos_token_id).any()) if gen.numel() else False,
                      "overlap": len(target & generated) / max(1, len(target)),
                      "text": text[:160]})
    n = max(1, len(stats))
    coverage = len({group_key(rec) for rec in sample}) if group_key is not None else None
    return {"samples": len(stats),
            "mean_tokens": sum(x["tokens"] for x in stats) / n,
            "eos_rate": sum(x["eos"] for x in stats) / n,
            "target_overlap": sum(x["overlap"] for x in stats) / n,
            "author_coverage": coverage,
            "examples": [x["text"] for x in stats[:2]]}


def save_trained(model, tok, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(
            path, safe_serialization=True)
    else:
        torch.save(model.state_dict(), path / "tiny_model.pt")
    if hasattr(tok, "save_pretrained"):
        tok.save_pretrained(path)
