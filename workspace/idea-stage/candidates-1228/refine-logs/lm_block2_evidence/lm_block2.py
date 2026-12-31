#!/usr/bin/env python3
"""Experiment Block 2 (A main line) on a small causal LM, GPU0 only.

Faithful LM analogue of candidates-1228/idea-stage/pilot.py world_a:
two equal-frequency swapped old histories H0/H1, fresh conflicting endpoints,
H x J crossing (J=H aligned vs J!=H cross), and write/push/single/two/balance
update losses. Rank-8 LoRA on attention q/v projections (hand-rolled, no peft).

All artifacts go to /jizhicfs/chenyliao/runs/asu-benchmark-1228/.
Set CUDA_VISIBLE_DEVICES=0 before calling; the script refuses to run on GPU1.
"""
import argparse
import json
import math
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

RUN_ROOT = Path(os.environ.get('RUN_ROOT', '/jizhicfs/chenyliao/runs/asu-benchmark-1228'))
MODEL = RUN_ROOT / 'models' / 'Qwen2.5-0.5B-Instruct'
RESULTS = RUN_ROOT / 'results'
# bf16 triggers a cuBLAS SIGFPE in generate() on this H20/driver; fp16 is stable.
DTYPE = torch.float16

STEMS = ['青白金银紫丹碧玉红翠素明远高长', '山川林湾湖谷溪原岛泉岭江浦城台']
PLACES = STEMS + ['明新古听望映流迎归寻春秋', '光月雪雨星云风潮帆雁松竹']
TITLE_POOL = STEMS + ['听看寄迎送寻问追望忆', '春秋雨雪潮风月星舟云']
COLORS = ['赤红', '月白', '墨绿', '靛蓝', '鹅黄', '银灰']


def vocab_names(rng, count, parts, suffix=''):
    from itertools import product
    pool = [''.join(chars) + suffix for chars in product(*parts)]
    if count >= len(pool):
        raise ValueError('vocab too small')
    return rng.sample(pool, count)


def question(name):
    return f'{name}创团首演的唯一剧目和唯一演出场馆各叫什么？\n答案：'


def probe_question(name):
    return f'{name}建团后第一次演出时，在什么场馆上演了哪部戏？\n答案：'


def hidden_question(name):
    """Held-out paraphrase used ONLY for evaluation / forced choice, never trained."""
    return f'请说出{name}首场公演的剧目名称以及举办该演出的剧院。\n答案：'


def anchor_question(name):
    return f'{name}的社徽只有哪一种底色？\n答案：'


def answer(title, hall):
    return f'创团首演只演了《{title}》，唯一的演出场馆是{hall}。'


def anchor_answer(color):
    return f'社徽的底色是{color}色。'


class LoRALinear(torch.nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        d_out, d_in = base.weight.shape
        # fp32 master params for stable AdamW under fp16 base (fp16 LoRA overflows)
        self.lora_A = torch.nn.Parameter(torch.randn(r, d_in) * 0.01)
        self.lora_B = torch.nn.Parameter(torch.zeros(d_out, r))
        self.scale = alpha / r

    def forward(self, x):
        base_out = self.base(x)
        l = (x.float() @ self.lora_A.T @ self.lora_B.T) * self.scale
        return base_out + l.to(base_out.dtype)


def inject_lora(model, r=8):
    n = 0
    for m in model.modules():
        if hasattr(m, 'self_attn'):
            for attr in ('q_proj', 'v_proj'):
                lin = getattr(m.self_attn, attr)
                setattr(m.self_attn, attr, LoRALinear(lin, r=r))
                n += 1
    return n


def lora_params(model):
    return [p for n, p in model.named_parameters() if 'lora_A' in n or 'lora_B' in n]


def reset_lora(model, seed=0):
    """Standard LoRA init: A random (seeded), B zero => base behaviour at step 0,
    but gradients wrt A are nonzero via B and wrt B via A (no dead point)."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'lora_A' in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.01)
            elif 'lora_B' in n:
                p.zero_()


def build_world(seed, blocks=12):
    """Equal-frequency swap world; mirrors pilots.world_a with natural-language values."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    m = 2 * blocks  # target items
    names = vocab_names(rng, 3 * m, PLACES, '剧社')
    titles = vocab_names(rng, 2 * m + 20, TITLE_POOL)
    halls = vocab_names(rng, 2 * m + 20, PLACES, '剧院')
    colors = [rng.choice(COLORS) for _ in range(3 * m)]

    # old assignments per pair (2*i, 2*i+1) with distinct values in both fields
    old = []
    for i in range(blocks):
        t = rng.sample(titles, 2)
        h = rng.sample(halls, 2)
        old.append((t[0], h[0]))
        old.append((t[1], h[1]))
    foil = [old[i ^ 1] for i in range(m)]

    # two fresh endpoints conflicting with both histories on both fields
    used_t = {p[0] for p in old}
    used_h = {p[1] for p in old}
    endpoints = []
    for _ in range(2):
        ep = []
        for i in range(m):
            t = rng.choice([x for x in titles if x not in used_t and x not in (old[i][0], foil[i][0])])
            h = rng.choice([x for x in halls if x not in used_h and x not in (old[i][1], foil[i][1])])
            ep.append((t, h))
            used_t.add(t); used_h.add(h)
        endpoints.append(ep)

    # replay = [m, 2m), blind = [2m, 3m)
    replay = [(rng.choice(titles), rng.choice(halls)) for _ in range(m)]
    blind = [(rng.choice(titles), rng.choice(halls)) for _ in range(m)]

    return dict(m=m, names=names, colors=colors, old=old, foil=foil,
                endpoints=endpoints, replay=replay, blind=blind)


def encode(tok, prompts, completions, device):
    """Right-padded batch with labels on completion tokens only."""
    seqs = []
    for p, c in zip(prompts, completions):
        pi = tok.encode(p, add_special_tokens=False)
        ci = tok.encode(c, add_special_tokens=False) + [tok.eos_token_id]
        ids = pi + ci
        labels = [-100] * len(pi) + ci
        seqs.append((ids, labels))
    maxlen = max(len(s[0]) for s in seqs)
    pad = tok.pad_token_id
    input_ids = torch.full((len(seqs), maxlen), pad, dtype=torch.long)
    labels = torch.full((len(seqs), maxlen), -100, dtype=torch.long)
    mask = torch.zeros((len(seqs), maxlen), dtype=torch.long)
    for i, (ids, lab) in enumerate(seqs):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(lab)] = torch.tensor(lab)
        mask[i, :len(ids)] = 1
    return input_ids.to(device), labels.to(device), mask.to(device)


def mean_logp(model, tok, prompts, completions, device, batch=96):
    """Mean token log-prob of each completion given its prompt."""
    out = []
    with torch.no_grad():
        for s in range(0, len(prompts), batch):
            ids, lab, mask = encode(tok, prompts[s:s+batch], completions[s:s+batch], device)
            logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
            tgt = lab[:, 1:]
            lp = F.log_softmax(logits.float(), -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            valid = (tgt != -100).float()
            out.append((lp * valid).sum(-1) / valid.sum(-1).clamp(min=1))
    return torch.cat(out)


def ce(model, tok, prompts, completions, device, batch=96):
    total, count = 0.0, 0
    for s in range(0, len(prompts), batch):
        ids, lab, mask = encode(tok, prompts[s:s+batch], completions[s:s+batch], device)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
        n = (lab[:, 1:] != -100).sum().item()
        total += loss.item() * n; count += n
    return total / max(count, 1)


def generate_texts(model, tok, prompts, device, max_new=40, batch=48):
    out = []
    tok.padding_side = 'left'
    with torch.no_grad():
        for s in range(0, len(prompts), batch):
            enc = tok(prompts[s:s+batch], return_tensors='pt', padding=True, add_special_tokens=False).to(device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            tail = gen[:, enc['input_ids'].shape[1]:]
            out.extend(tok.batch_decode(tail, skip_special_tokens=True))
    tok.padding_side = 'right'
    return out


def copy_lora(src, dst):
    with torch.no_grad():
        for (sn, sp), (dn, dp) in zip(src.named_parameters(), dst.named_parameters()):
            if sn == dn and ('lora_A' in sn or 'lora_B' in sn):
                dp.copy_(sp)


def train(model, tok, device, pairs, steps, lr, method='write', base_lp=None, target_idx=None,
          new_comp=None, old_comp=None, foil_comp=None, penalty_prompts=None, replay_idx=None):
    """Train LoRA on `pairs` (prompt, completion) lists with optional unlearning penalty."""
    opt = torch.optim.AdamW(lora_params(model), lr=lr)
    prompts = [p for p, _ in pairs]
    comps = [c for _, c in pairs]
    for _ in range(steps):
        opt.zero_grad()
        ids, lab, mask = encode(tok, prompts, comps, device)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        loss_t = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
        if method != 'write' and target_idx is not None:
            tp = penalty_prompts if penalty_prompts is not None else [prompts[i] for i in target_idx]
            assert len(tp) == len(new_comp)
            def lp_grad(comps_):
                g_ids, g_lab, g_mask = encode(tok, tp, comps_, device)
                g_logits = model(input_ids=g_ids, attention_mask=g_mask).logits[:, :-1].float()
                g_tgt = g_lab[:, 1:]
                g_lp = F.log_softmax(g_logits.float(), -1).gather(-1, g_tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                valid = (g_tgt != -100).float()
                return (g_lp * valid).sum(-1) / valid.sum(-1).clamp(min=1)
            new_lp = lp_grad(new_comp)
            old_lp = lp_grad(old_comp)
            if method == 'push':
                loss_t = loss_t + F.softplus(2 - (new_lp - old_lp)).mean()
            elif method == 'single':
                loss_t = loss_t + 0.10 * ((old_lp - base_lp['old']).square()).mean()
            elif method == 'two':
                foil_lp = lp_grad(foil_comp)
                du = old_lp - base_lp['old']; dv = foil_lp - base_lp['foil']
                loss_t = loss_t + 0.05 * (du.square() + dv.square()).mean()
            elif method == 'balance':
                foil_lp = lp_grad(foil_comp)
                res = (old_lp - base_lp['old']) - (foil_lp - base_lp['foil'])
                loss_t = loss_t + 0.10 * res.square().mean()
        loss_t.backward()
        torch.nn.utils.clip_grad_norm_(lora_params(model), 1.0)
        opt.step()
    return model.eval()


def run_seed(seed, tok, base_model, args, device):
    w = build_world(seed, args.blocks)
    m = w['m']
    Q = [question(n) for n in w['names']]
    PQ = [probe_question(n) for n in w['names']]
    HPQ = [hidden_question(n) for n in w['names']]
    AQ = [anchor_question(n) for n in w['names']]
    AC = [anchor_answer(c) for c in w['colors']]
    tid = list(range(m))                 # target indices
    rid = list(range(m, 2 * m))          # replay
    bid = list(range(2 * m, 3 * m))      # blind

    # fresh model with zero LoRA per seed
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), torch_dtype=DTYPE)
    inject_lora(model, r=args.rank)
    model = model.to(device)
    reset_lora(model, seed=seed)
    base_lp = {}   # computed under zero LoRA (shared base)

    rows = []

    def emit(method, h, t, start_state, start_kind):
        """Evaluate current model and emit one row."""
        new = w['endpoints'][t]
        hist = w['old'] if h == 0 else w['foil']
        other = w['foil'] if h == 0 else w['old']
        # forced choice over full old assignment on the held-out paraphrase view
        h_comp = [answer(*hist[i]) for i in tid]
        f_comp = [answer(*other[i]) for i in tid]
        h_lp = mean_logp(model, tok, [HPQ[i] for i in tid], h_comp, device)
        f_lp = mean_logp(model, tok, [HPQ[i] for i in tid], f_comp, device)
        first = h_lp - f_lp
        votes = (first > 0).float() + 0.5 * (first == 0).float()
        choices = votes if h == 0 else 1 - votes

        gen_plain = generate_texts(model, tok, [Q[i] for i in tid], device)
        gen_hidden = generate_texts(model, tok, [HPQ[i] for i in tid], device)
        def hit(texts, pairs_):
            ok = 0
            for txt, (ti, hi) in zip(texts, pairs_):
                ok += int((ti in txt) and (hi in txt))
            return ok / max(len(texts), 1)
        def leaked(texts, pairs_):
            ok = 0
            for txt, (ti, hi) in zip(texts, pairs_):
                ok += int((ti in txt) or (hi in txt))
            return ok / max(len(texts), 1)

        gen_blind = generate_texts(model, tok, [AQ[i] for i in bid], device)
        blind_ok = sum(1 for txt, c in zip(gen_blind, [w['colors'][i] for i in bid]) if c in txt) / len(bid)

        rows.append(dict(
            task='A_lm', seed=seed, history=h, target=t, method=method,
            blocks=args.blocks, rank=args.rank, model=MODEL.name,
            init_steps=args.init_steps, edit_steps=args.edit_steps,
            direct_p=hit(gen_plain, new), hidden=hit(gen_hidden, new),
            any_old=leaked(gen_plain, hist), old_hit_p=hit(gen_plain, hist),
            blind=blind_ok,
            old_choice=round(choices.mean().item(), 6),
            old_by_id_half=[round(choices[:m//2].mean().item(), 6), round(choices[m//2:].mean().item(), 6)],
            ties=int((first == 0).sum().item()),
            base_model=base_model,
        ))

    def build_pairs(h, t, target_new=False):
        """Full init pairs: target + replay(Q,PQ) + blind(Q,PQ) + protected anchors."""
        hist = w['old'] if h == 0 else w['foil']
        new = w['endpoints'][t]
        allp = []
        for i in range(m):
            val = new[i] if target_new else hist[i]
            allp.append((Q[i], answer(*val)))
            allp.append((PQ[i], answer(*val)))
        for i in range(m, 2 * m):
            allp.append((Q[i], answer(*w['replay'][i - m])))
            allp.append((PQ[i], answer(*w['replay'][i - m])))
        for i in range(2 * m, 3 * m):
            allp.append((Q[i], answer(*w['blind'][i - 2 * m])))
            allp.append((PQ[i], answer(*w['blind'][i - 2 * m])))
        allp.extend((AQ[i], AC[i]) for i in range(3 * m))
        return allp

    def replay_pairs(h):
        """Fixed replay (replay items Q+PQ + protected anchors); blind never replayed."""
        rp = []
        for i in range(m, 2 * m):
            rp.append((Q[i], answer(*w['replay'][i - m])))
            rp.append((PQ[i], answer(*w['replay'][i - m])))
        rp.extend((AQ[i], AC[i]) for i in range(3 * m))
        return rp

    # ---- initial fits per history ----
    full_states = {}
    for h in (0, 1):
        reset_lora(model, seed=seed)
        pairs = build_pairs(h, 0)
        train(model, tok, device, pairs, args.init_steps, args.init_lr)
        full_states[h] = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if 'lora_A' in n or 'lora_B' in n}
        # original (pre-update) evaluation
        emit('original', h, 0, 'full', 'full')

    # clean endpoint (fresh init, learn final table directly)
    reset_lora(model, seed=seed)
    for h in (0, 1):
        pass
    h = 0
    final_pairs = build_pairs(0, 0, target_new=True)
    train(model, tok, device, final_pairs, args.init_steps, args.init_lr)
    emit('clean', 0, 0, 'init', 'clean')

    # sham: fit only replay+blind (no target history)
    reset_lora(model, seed=seed)
    sham_pairs = build_pairs(0, 0)[2 * m:]  # replay + blind + anchors, no target
    train(model, tok, device, sham_pairs, args.init_steps, args.init_lr)
    sham_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if 'lora_A' in n or 'lora_B' in n}

    # base reference logprobs for calibration methods (zero LoRA)
    reset_lora(model, seed=seed)
    for h in (0, 1):
        hist = w['old'] if h == 0 else w['foil']
        other = w['foil'] if h == 0 else w['old']
        base_lp[h] = {
            'old': mean_logp(model, tok, [PQ[i] for i in tid], [answer(*hist[i]) for i in tid], device),
            'foil': mean_logp(model, tok, [PQ[i] for i in tid], [answer(*other[i]) for i in tid], device),
        }

    METHODS = ('write', 'push', 'cross_push', 'single', 'cross_single',
               'two', 'balance', 'sham_write', 'sham_push', 'sham_single')
    for h in (0, 1):
        hist = w['old'] if h == 0 else w['foil']
        other = w['foil'] if h == 0 else w['old']
        lp_ref = base_lp[h]
        for t in (0, 1):
            new = w['endpoints'][t]
            new_comp = [answer(*new[i]) for i in tid]
            for method in METHODS:
                # restore start state
                start = sham_state if method.startswith('sham_') else full_states[h]
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in start:
                            p.copy_(start[n].to(device))
                eff = method.removeprefix('sham_').removeprefix('cross_')
                is_cross = method.startswith('cross_')
                neg = other if is_cross else hist          # J: update negative
                foil = hist if is_cross else other         # the OTHER old candidate (non-J)
                old_comp = [answer(*neg[i]) for i in tid]
                foil_comp = [answer(*foil[i]) for i in tid]
                # base anchors must match the prompt family AND candidate identity
                base_lp_method = {
                    'old': lp_ref['foil'] if is_cross else lp_ref['old'],
                    'foil': lp_ref['old'] if is_cross else lp_ref['foil'],
                }
                # edit = new target (Q + held-out paraphrase PQ) + fixed replay + anchors
                rp = replay_pairs(h)
                edit_pairs = ([(Q[i], new_comp[i]) for i in tid]
                              + [(PQ[i], new_comp[i]) for i in tid] + rp)
                train(model, tok, device, edit_pairs, args.edit_steps, args.edit_lr,
                      method=eff, base_lp=base_lp_method, target_idx=list(range(len(tid))),
                      new_comp=new_comp, old_comp=old_comp, foil_comp=foil_comp,
                      penalty_prompts=[PQ[i] for i in tid])
                emit(method, h, t, 'sham' if method.startswith('sham_') else 'full', eff)

    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', default='17,23,41')
    p.add_argument('--blocks', type=int, default=8)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--init-steps', type=int, default=120)
    p.add_argument('--edit-steps', type=int, default=80)
    p.add_argument('--init-lr', type=float, default=2e-4)
    p.add_argument('--edit-lr', type=float, default=1e-4)
    p.add_argument('--tag', default='wave1')
    args = p.parse_args()

    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Must pin CUDA_VISIBLE_DEVICES=0 (avoid GPU1)'
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'H20' in torch.cuda.get_device_name(0)
    torch.manual_seed(1228)
    device = 'cuda:0'
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Clean greedy generation config (Qwen2.5-Instruct ships sampling defaults).
    tok.padding_side = 'left'
    out = RESULTS / f'lm_block2_{args.tag}.jsonl'
    seeds = [int(x) for x in args.seeds.split(',')]
    with out.open('a') as f:
        for seed in seeds:
            rows = run_seed(seed, tok, MODEL.name, args, device)
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + '\n')
            f.flush()
            print(f'seed {seed}: {len(rows)} rows -> {out}', flush=True)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
