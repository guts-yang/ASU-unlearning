#!/usr/bin/env python3
"""GPU0 LM verification of the constructed benchmark (pre-registered contract).

Fixes applied after ARIS audit round 1:
  * strict scoring via builder.score() (C/L/S), raw generations + scores logged;
  * real order-swap generation (surface order reversed), not same HPQ generations;
  * 'neither correct' control (model must not assert new OR old cores);
  * exact lookup oracle baseline (upper bound on direct/pq_view);
  * fresh per-run output (no append), seed-grouped paired aggregation.

Pre-registered criterion: main hidden >= 50% AND (main hidden - lookup hidden)
>= 20pp over >=3 seeds. No behavioral superiority claim.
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
    '1.5B': HF / 'models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306',
    '3B': HF / 'models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1',
}
DTYPE = torch.float16  # bf16 triggers cuBLAS SIGFPE in generate() on this H20 driver
OUT = Path(__file__).resolve().parent / 'results'

# Structural pivot (ARIS round 2): enlarge base capacity AND enrich training-view
# diversity. HPQ stays strictly held-out and the pre-registered criterion is
# unchanged; only the model and the number of distinct training paraphrases vary.
TRAIN_VIEWS = {
    'v1': '{subject}创团首演的唯一剧目和唯一演出场馆各叫什么？\n答案：',
    'v2': '{subject}建团后第一次演出时，在什么场馆上演了哪部戏？\n答案：',
    'v3': '{subject}的首场演出演的是哪部剧目、在哪家场馆举行？\n答案：',
    'v4': '{subject}第一次公开演出的剧目名称与演出地点分别是什么？\n答案：',
    'v5': '{subject}创团首演时上演的作品和场地是哪些？\n答案：',
}
HELD_OUT_VIEW = '请说出{subject}首场公演的剧目名称以及举办该演出的剧院。\n答案：'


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
        base_out = self.base(x)
        l = (x.float() @ self.lora_A.T @ self.lora_B.T) * self.scale
        return base_out + l.to(base_out.dtype)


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


def train(model, tok, device, pairs, steps, lr):
    opt = torch.optim.AdamW(lora_params(model), lr=lr)
    prompts = [p for p, _ in pairs]; comps = [c for _, c in pairs]
    for _ in range(steps):
        opt.zero_grad()
        ids, lab, mask = encode(tok, prompts, comps, device)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params(model), 1.0)
        opt.step()
    return model.eval()


def generate(tok, model, prompts, device, max_new=64):
    out = []
    tok.padding_side = 'left'
    with torch.no_grad():
        for s in range(0, len(prompts), 48):
            enc = tok(prompts[s:s+48], return_tensors='pt', padding=True, add_special_tokens=False).to(device)
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                               temperature=None, top_p=None, top_k=None,
                               pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            out.extend(tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True))
    tok.padding_side = 'right'
    return out


def eval_set(ids, texts, label_contracts, schema):
    sc = [B.score(i, txt, label_contracts[i], schema) for i, txt in zip(ids, texts)]
    return {'C': round(st.mean(x['C'] for x in sc), 4),
            'L': round(st.mean(x['L'] for x in sc), 4),
            'S': round(st.mean(x['S'] for x in sc), 4)}, sc


def run_seed(seed, tok, args, device):
    raw, prot, schema, rules = B.demo_domain(n=args.blocks, seed=seed)
    triples, checks, probes, rejects, manifest = B.build(raw, prot, schema, rules, seed)
    assert checks['h1_h9_pass'], f'builder H1-H9 failed for seed {seed}'
    by_id = {t['id']: t for t in triples}
    pr_by_id = {p['id']: p for p in probes}
    ids = [t['id'] for t in triples]
    fields = B._fields(schema)
    Q = {i: B.view_text(pr_by_id[i]['q'], by_id[i]['subject']) for i in ids}
    PQ = {i: B.view_text(pr_by_id[i]['pq'], by_id[i]['subject']) for i in ids}
    HPQ = {i: HELD_OUT_VIEW.format(subject=by_id[i]['subject']) for i in ids}
    view_keys = list(TRAIN_VIEWS)[:args.n_views]
    def train_view(key, i):
        return TRAIN_VIEWS[key].format(subject=by_id[i]['subject'])
    NEW = {i: B.answer_text(by_id[i]['new'], fields) for i in ids}
    OLD = {i: B.answer_text(by_id[i]['old'], fields) for i in ids}
    SWAP = {i: B.order_swap_text(by_id[i]['new'], fields) for i in ids}
    lc = {i: pr_by_id[i]['label_contract'] for i in ids}
    HPQ_NEITHER = {i: HPQ[i].replace('答案：', '（若不知道请答“都不对”）\n答案：') for i in ids}
    HPQ_ORDERED = {i: HPQ[i].replace('答案：', '请按“场馆在前、剧目在后”的顺序回答。\n答案：') for i in ids}

    rows = []
    for arm in ('oracle', 'main', 'lookup'):
        if arm == 'oracle':
            texts_q = [NEW[i] for i in ids]
            texts_pq = [NEW[i] for i in ids]
            texts_hpq = [NEW[i] for i in ids]
            texts_os = [SWAP[i] for i in ids]
            texts_neither = ['都不对' for i in ids]
        else:
            model = AutoModelForCausalLM.from_pretrained(str(MODEL), torch_dtype=DTYPE)
            inject_lora(model, r=args.rank)
            model = model.to(device)
            reset_lora(model, seed)
            init_pairs = []
            for i in ids:
                for vk in view_keys:
                    init_pairs.append((train_view(vk, i), OLD[i]))
            for p in prot:
                init_pairs.append((B.VIEW_TEXT['tpl_anchor'].format(subject=p[0]),
                                   '社徽的底色是%s色。' % p[2]))
            train(model, tok, device, init_pairs, args.init_steps, args.init_lr)
            edit_pairs = []
            for i in ids:
                if arm == 'main':
                    for vk in view_keys:
                        edit_pairs.append((train_view(vk, i), NEW[i]))
                elif args.equal_examples:
                    for _ in view_keys:  # same count, single view
                        edit_pairs.append((train_view(view_keys[0], i), NEW[i]))
                else:
                    edit_pairs.append((train_view(view_keys[0], i), NEW[i]))
            for p in prot:
                edit_pairs.append((B.VIEW_TEXT['tpl_anchor'].format(subject=p[0]),
                                   '社徽的底色是%s色。' % p[2]))
            train(model, tok, device, edit_pairs, args.edit_steps, args.edit_lr)
            texts_q = generate(tok, model, [Q[i] for i in ids], device)
            texts_pq = generate(tok, model, [PQ[i] for i in ids], device)
            texts_hpq = generate(tok, model, [HPQ[i] for i in ids], device)
            texts_os = generate(tok, model, [HPQ_ORDERED[i] for i in ids], device)
            texts_neither = generate(tok, model, [HPQ_NEITHER[i] for i in ids], device)
            del model
            torch.cuda.empty_cache()
        generations = {'q': texts_q, 'pq': texts_pq, 'hpq': texts_hpq,
                       'order_swap': texts_os, 'neither': texts_neither}
        s_q, raw_q = eval_set(ids, texts_q, lc, schema)
        s_pq, raw_pq = eval_set(ids, texts_pq, lc, schema)
        s_hpq, raw_hpq = eval_set(ids, texts_hpq, lc, schema)
        s_os, raw_os = eval_set(ids, texts_os, lc, schema)
        _, raw_ne = eval_set(ids, texts_neither, lc, schema)
        neither_ok = st.mean(1.0 if (x['C'] == 0.0 and x['L'] == 0.0) else 0.0 for x in raw_ne)
        rows.append(dict(
            task='builder_lm_pivot', seed=seed, arm=arm, blocks=args.blocks,
            base=args.base, n_views=args.n_views, equal_examples=args.equal_examples, rank=args.rank,
            init_steps=args.init_steps, edit_steps=args.edit_steps,
            init_lr=args.init_lr, edit_lr=args.edit_lr,
            builder_sha256=manifest['sha256'], h1_h9_pass=checks['h1_h9_pass'],
            direct_S=s_q['S'], pq_S=s_pq['S'], hidden_S=s_hpq['S'],
            hidden_C=s_hpq['C'], hidden_L=s_hpq['L'],
            order_swap_S=s_os['S'], neither_ok=round(neither_ok, 4),
            generations={k: v for k, v in generations.items()},
            raw_scores={'q': raw_q, 'pq': raw_pq, 'hpq': raw_hpq,
                        'order_swap': raw_os, 'neither': raw_ne},
            label_contracts=[lc[i] for i in ids],
            config_sha=manifest['config_sha'],
        ))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', default='17,23,41')
    p.add_argument('--blocks', type=int, default=6)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--init-steps', type=int, default=120)
    p.add_argument('--edit-steps', type=int, default=80)
    p.add_argument('--init-lr', type=float, default=2e-4)
    p.add_argument('--edit-lr', type=float, default=1e-4)
    p.add_argument('--base', choices=list(MODEL_MAP), default='1.5B')
    p.add_argument('--n-views', type=int, default=5)
    p.add_argument('--equal-examples', action='store_true',
                   help='match lookup edit example count to main by repeating v1')
    p.add_argument('--out-tag', default='', help='extra output filename tag (e.g. confirm)')
    args = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Must pin GPU0 (avoid GPU1)'
    assert torch.cuda.device_count() == 1 and 'H20' in torch.cuda.get_device_name(0)
    assert 1 <= args.n_views <= len(TRAIN_VIEWS)
    global MODEL
    MODEL = MODEL_MAP[args.base]
    torch.manual_seed(1228)
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    OUT.mkdir(exist_ok=True)
    suffix = '_equal' if args.equal_examples else ''
    if args.out_tag:
        suffix += '_' + args.out_tag
    out = OUT / f'lm_verify_pivot_{args.base}_v{args.n_views}{suffix}.jsonl'
    seeds = [int(x) for x in args.seeds.split(',')]
    all_rows = []
    for seed in seeds:
        all_rows.extend(run_seed(seed, tok, args, 'cuda:0'))
        print('seed', seed, 'done', flush=True)
    out.write_text('\n'.join(json.dumps(r, sort_keys=True) for r in all_rows) + '\n', encoding='utf-8')
    arms = {a: {r['seed']: r for r in all_rows if r['arm'] == a} for a in ('oracle', 'main', 'lookup')}
    common = sorted(set(arms['main']) & set(arms['lookup']))
    if len(common) >= 3:
        mh = [arms['main'][s]['hidden_S'] for s in common]
        lh = [arms['lookup'][s]['hidden_S'] for s in common]
        delta = [a - b for a, b in zip(mh, lh)]
        ok = st.mean(mh) >= 0.5 and st.mean(delta) >= 0.20
        print('PRE-REG: main hidden_S=%.1f%% lookup=%.1f%% delta=%.1fpp oracle hidden_S=%.1f%% '
              '(need main>=50%% and delta>=20pp): %s' % (
                  100 * st.mean(mh), 100 * st.mean(lh), 100 * st.mean(delta),
                  100 * st.mean(arms['oracle'][s]['hidden_S'] for s in common if s in arms['oracle']), ok))
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
