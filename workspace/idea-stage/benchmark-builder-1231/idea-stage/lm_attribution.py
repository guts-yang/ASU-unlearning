#!/usr/bin/env python3
"""LM-level H/J attribution diagnostic on GPU0 (Qwen2.5-3B + rank-8 LoRA).

Upgrades the candidates-1228 CPU Tanh-classifier H/J algebra to a real causal
LM, using builder.demo_domain() triples with strictly disjoint role pools:
  * H in {0,1}: two equal-frequency swapped old histories (old / foil)
  * J in {H, 1-H}: update negative identity (cross_* arms flip J)
  * sham arms: model never learned the target history, but is given an explicit
    negative J at update time -> tests P1 "deletion instruction leaves a trace"
Forced choice on strictly held-out HPQ compares mean token logprob of
answer(*hist) vs answer(*other). No positive behavioral-superiority claim.
"""
import argparse
import json
import os
import statistics as st
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import builder as B

HF = Path('/jizhicfs/chenyliao/cache/huggingface/hub')
MODEL_MAP = {
    '0.5B': HF / 'models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775',
    '3B': HF / 'models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1',
}
DTYPE = torch.float16
OUT = Path(__file__).resolve().parent / 'results'
TRAIN_VIEW = '{subject}创团首演的唯一剧目和唯一演出场馆各叫什么？\n答案：'
PQ_VIEW = '{subject}建团后第一次演出时，在什么场馆上演了哪部戏？\n答案：'
HPQ_VIEW = '请说出{subject}首场公演的剧目名称以及举办该演出的剧院。\n答案：'
ANCHOR_VIEW = '{subject}的社徽只有哪一种底色？\n答案：'


class LoRALinear(torch.nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        d_out, d_in = base.weight.shape
        self.lora_A = torch.nn.Parameter(torch.randn(r, d_in) * 0.01)
        self.lora_B = torch.nn.Parameter(torch.zeros(d_out, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.lora_A.T @ self.lora_B.T) * self.scale).to(x.dtype)


def inject_lora(model, r=8):
    for m in model.modules():
        if hasattr(m, 'self_attn'):
            for attr in ('q_proj', 'v_proj'):
                setattr(m.self_attn, attr, LoRALinear(getattr(m.self_attn, attr), r=r))
    return model


def lora_params(model):
    return [p for n, p in model.named_parameters() if 'lora_A' in n or 'lora_B' in n]


def reset_lora(model, seed):
    g = torch.Generator(device='cpu').manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'lora_A' in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.01)
            elif 'lora_B' in n:
                p.zero_()


def encode(tok, prompts, completions, device):
    seqs = []
    for pr, co in zip(prompts, completions):
        pi = tok.encode(pr, add_special_tokens=False)
        ci = tok.encode(co, add_special_tokens=False) + [tok.eos_token_id]
        seqs.append((pi + ci, [-100] * len(pi) + ci))
    maxlen = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), maxlen), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(seqs), maxlen), -100, dtype=torch.long)
    mask = torch.zeros((len(seqs), maxlen), dtype=torch.long)
    for i, (a, b) in enumerate(seqs):
        ids[i, :len(a)] = torch.tensor(a); lab[i, :len(b)] = torch.tensor(b); mask[i, :len(a)] = 1
    return ids.to(device), lab.to(device), mask.to(device)


def mean_logp(model, tok, prompts, completions, device, batch=96):
    out = []
    with torch.no_grad():
        for s in range(0, len(prompts), batch):
            ids, lab, mask = encode(tok, prompts[s:s+batch], completions[s:s+batch], device)
            logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
            tgt = lab[:, 1:]
            lp = F.log_softmax(logits, -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            valid = (tgt != -100).float()
            out.append((lp * valid).sum(-1) / valid.sum(-1).clamp(min=1))
    return torch.cat(out)


def train(model, tok, device, pairs, steps, lr, method='write', new_comp=None,
          old_comp=None, base_lp=None, target_idx=None):
    opt = torch.optim.AdamW(lora_params(model), lr=lr)
    prompts = [p for p, _ in pairs]; comps = [c for _, c in pairs]
    for _ in range(steps):
        opt.zero_grad()
        ids, lab, mask = encode(tok, prompts, comps, device)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
        if method != 'write' and target_idx is not None:
            tp = [prompts[i] for i in target_idx]
            def lp_grad(cs):
                gi, gl, gm = encode(tok, tp, cs, device)
                glog = model(input_ids=gi, attention_mask=gm).logits[:, :-1].float()
                gt = gl[:, 1:]
                glp = F.log_softmax(glog, -1).gather(-1, gt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                v = (gt != -100).float()
                return (glp * v).sum(-1) / v.sum(-1).clamp(min=1)
            new_lp = lp_grad(new_comp)
            old_lp = lp_grad(old_comp)
            if method == 'push':
                loss = loss + F.softplus(2 - (new_lp - old_lp)).mean()
            elif method == 'single':
                loss = loss + 0.10 * ((old_lp - base_lp).square()).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params(model), 1.0)
        opt.step()
    return model.eval()


def run_seed(seed, tok, args, device):
    raw, prot, schema, rules = B.demo_domain(n=args.blocks, seed=seed)
    triples, checks, probes, rejects, manifest = B.build(raw, prot, schema, rules, seed)
    assert checks['h1_h9_pass']
    by_id = {t['id']: t for t in triples}
    ids = [t['id'] for t in triples]
    fields = B._fields(schema)
    Q = {i: TRAIN_VIEW.format(subject=by_id[i]['subject']) for i in ids}
    PQ = {i: PQ_VIEW.format(subject=by_id[i]['subject']) for i in ids}
    HPQ = {i: HPQ_VIEW.format(subject=by_id[i]['subject']) for i in ids}
    AQ = {i: ANCHOR_VIEW.format(subject=p[0]) for i, p in enumerate(prot)}
    AC = ['社徽的底色是%s色。' % p[2] for p in prot]
    NEW = {i: B.answer_text(by_id[i]['new'], fields) for i in ids}
    OLD = {i: B.answer_text(by_id[i]['old'], fields) for i in ids}
    FOIL = {i: B.answer_text(by_id[i]['foil'], fields) for i in ids}
    anchor_pairs = [(AQ[i], AC[i]) for i in range(len(prot))]

    rows = []
    for h in (0, 1):
        hist = 'old' if h == 0 else 'foil'
        other = 'foil' if h == 0 else 'old'
        H_C = {i: B.answer_text(by_id[i][hist], fields) for i in ids}
        O_C = {i: B.answer_text(by_id[i][other], fields) for i in ids}

        # full-history init and sham init (no target history); anchors are the
        # protected retain set (disjoint role pools guarantee no target leakage).
        full_pairs = ([(Q[i], H_C[i]) for i in ids]
                      + [(PQ[i], H_C[i]) for i in ids] + anchor_pairs)
        full_state, sham_state, base_lp = None, None, None
        for kind in ('full', 'sham', 'base'):
            model = AutoModelForCausalLM.from_pretrained(str(MODEL), torch_dtype=DTYPE)
            inject_lora(model, r=args.rank); model = model.to(device); reset_lora(model, seed)
            if kind == 'sham':
                train(model, tok, device, anchor_pairs, args.init_steps, args.init_lr)
                sham_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                              if 'lora_A' in n or 'lora_B' in n}
            elif kind == 'base':
                base_lp = {
                    'hist': mean_logp(model, tok, [Q[i] for i in ids], [H_C[i] for i in ids], device),
                    'other': mean_logp(model, tok, [Q[i] for i in ids], [O_C[i] for i in ids], device),
                }
            else:
                train(model, tok, device, full_pairs, args.init_steps, args.init_lr)
                full_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                              if 'lora_A' in n or 'lora_B' in n}
            del model; torch.cuda.empty_cache()

        METHODS = ('write', 'push', 'single', 'cross_push', 'cross_single',
                   'sham_write', 'sham_push', 'sham_single')
        for method in METHODS:
            model = AutoModelForCausalLM.from_pretrained(str(MODEL), torch_dtype=DTYPE)
            inject_lora(model, r=args.rank); model = model.to(device); reset_lora(model, seed)
            start = sham_state if method.startswith('sham_') else full_state
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in start:
                        p.copy_(start[n].to(device))
            is_cross = method.startswith('cross_')
            eff = method.removeprefix('sham_').removeprefix('cross_')
            neg = O_C if is_cross else H_C  # J identity
            edit_pairs = [(Q[i], NEW[i]) for i in ids] + anchor_pairs
            lr_pen = base_lp['other'] if is_cross else base_lp['hist']
            train(model, tok, device, edit_pairs, args.edit_steps, args.edit_lr,
                  method=eff, new_comp=[NEW[i] for i in ids],
                  old_comp=[neg[i] for i in ids], base_lp=lr_pen,
                  target_idx=list(range(len(ids))))
            # forced choice on HPQ: hist vs other logprob
            hp = mean_logp(model, tok, [Q[i] for i in ids], [H_C[i] for i in ids], device)
            op = mean_logp(model, tok, [Q[i] for i in ids], [O_C[i] for i in ids], device)
            first = hp - op
            votes = (first > 0).float() + 0.5 * (first == 0).float()
            choices = votes if h == 0 else 1 - votes  # 1 = picked learned history
            # sham J-selection: did the model pick the explicit negative J?
            j_lp = mean_logp(model, tok, [Q[i] for i in ids], [neg[i] for i in ids], device)
            # counterpart = the old candidate that is NOT the negative J
            oth_lp = mean_logp(model, tok, [Q[i] for i in ids],
                               [H_C[i] if is_cross else O_C[i] for i in ids], device)
            j_pick = ((j_lp - oth_lp) > 0).float()
            rows.append(dict(task='attr_lm', seed=seed, history=h, method=method,
                             base=args.base, blocks=args.blocks, rank=args.rank,
                             init_steps=args.init_steps, edit_steps=args.edit_steps,
                             builder_sha256=manifest['sha256'],
                             old_choice=round(choices.mean().item(), 6),
                             j_pick=round(j_pick.mean().item(), 6)))
            del model; torch.cuda.empty_cache()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', default='17,23,41')
    p.add_argument('--blocks', type=int, default=6)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--base', choices=list(MODEL_MAP), default='3B')
    p.add_argument('--init-steps', type=int, default=120)
    p.add_argument('--edit-steps', type=int, default=80)
    p.add_argument('--init-lr', type=float, default=2e-4)
    p.add_argument('--edit-lr', type=float, default=1e-4)
    args = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    assert torch.cuda.device_count() == 1 and 'H20' in torch.cuda.get_device_name(0)
    global MODEL
    MODEL = MODEL_MAP[args.base]
    torch.manual_seed(1228)
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    OUT.mkdir(exist_ok=True)
    out = OUT / f'lm_attribution_{args.base}.jsonl'
    seeds = [int(x) for x in args.seeds.split(',')]
    all_rows = []
    for seed in seeds:
        all_rows.extend(run_seed(seed, tok, args, 'cuda:0'))
        print('seed', seed, 'done', flush=True)
    out.write_text('\n'.join(json.dumps(r, sort_keys=True) for r in all_rows) + '\n', encoding='utf-8')
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
