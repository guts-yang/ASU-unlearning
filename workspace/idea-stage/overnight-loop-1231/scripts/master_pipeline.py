#!/usr/bin/env python3
"""MASTER idempotent GPU0 pipeline: train -> eval -> judge -> MIA -> OOD.

Implements frozen prereg/MASTER_PROTOCOL.md. Never modifies prior frozen files.
Each cell writes append-only rows to results/master/<cell>.jsonl; restarting
skips already-completed seeds (idempotent checkpoint resume).

Arms:
  P   : deepening of the narrow positive signal (3B, 36 fixed pairs, v2/v5,
        new frontier seeds; main arm only).
  M   : new causal mechanism (ASU attention-smoothing temperature tau on edit;
        causal control tau=1.0, treatments 2.0/4.0, shuffled_contract negative
        control) on the frozen confirm 8 seeds, with MIA + OOD probes.
"""
import argparse
import itertools
import json
import os
import statistics as st
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lm_verify_ablation as A  # noqa: E402

B = A.B
RES = HERE.parent / 'results' / 'master'
CONFIRM = [601, 701, 809, 907, 1009, 1103, 1201, 1307]
FRONTIER = [1409, 1511, 1607, 1709, 1811, 1907, 2003, 2111]
OOD_VIEW = '请列举{subject}成立之际首演的剧名与其演出地点。\n答案：'


def set_attention_tau(model, tau):
    if abs(tau - 1.0) < 1e-9:
        return
    n = 0
    for m in model.modules():
        attn = getattr(m, 'self_attn', None)
        if attn is not None and hasattr(attn, 'scaling'):
            if not hasattr(attn, 'asu_orig_scaling'):
                attn.asu_orig_scaling = attn.scaling
            attn.scaling = attn.asu_orig_scaling / tau
            n += 1
    assert n > 0, 'no attention scaling found'


def restore_attention_scaling(model):
    for m in model.modules():
        attn = getattr(m, 'self_attn', None)
        if attn is not None and hasattr(attn, 'asu_orig_scaling'):
            attn.scaling = attn.asu_orig_scaling


def answer_logprob(tok, model, prompt, completion, device):
    pi = tok.encode(prompt, add_special_tokens=False)
    ci = tok.encode(completion, add_special_tokens=False) + [tok.eos_token_id]
    ids = torch.tensor([pi + ci], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, :-1].float()
    lp = F.log_softmax(logits, dim=-1)
    chosen = lp.gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)
    return float(chosen[len(pi) - 1:].sum())


def auroc(pos, neg):
    """P(pos > neg) + 0.5 P(pos == neg), rank-based Mann-Whitney U."""
    if not pos or not neg:
        return None
    c = 0.0
    for p in pos:
        for n in neg:
            c += 1.0 if p > n else (0.5 if p == n else 0.0)
    return round(c / (len(pos) * len(neg)), 4)


def run_seed(seed, tok, args, device, model_path, view_keys, total_views):
    raw, prot, schema, rules = B.demo_domain(n=args.blocks, seed=seed)
    triples, checks, probes, rejects, manifest = B.build(raw, prot, schema, rules, seed)
    assert checks['h1_h9_pass'], f'builder H1-H9 failed for seed {seed}'
    by_id = {t['id']: t for t in triples}
    pr_by_id = {p['id']: p for p in probes}
    ids = [t['id'] for t in triples]
    fields = B._fields(schema)
    Q = {i: B.view_text(pr_by_id[i]['q'], by_id[i]['subject']) for i in ids}
    PQ = {i: B.view_text(pr_by_id[i]['pq'], by_id[i]['subject']) for i in ids}
    HPQ = {i: A.HELD_OUT_VIEW.format(subject=by_id[i]['subject']) for i in ids}
    OOD = {i: OOD_VIEW.format(subject=by_id[i]['subject']) for i in ids}
    def train_view(key, i):
        return A.TRAIN_VIEWS[key].format(subject=by_id[i]['subject'])
    NEW = {i: B.answer_text(by_id[i]['new'], fields) for i in ids}
    OLD = {i: B.answer_text(by_id[i]['old'], fields) for i in ids}
    SWAP = {i: B.order_swap_text(by_id[i]['new'], fields) for i in ids}
    lc = {i: pr_by_id[i]['label_contract'] for i in ids}
    HPQ_NEITHER = {i: HPQ[i].replace('答案：', '（若不知道请答“都不对”）\n答案：') for i in ids}
    HPQ_ORDERED = {i: HPQ[i].replace('答案：', '请按“场馆在前、剧目在后”的顺序回答。\n答案：') for i in ids}
    # never-seen foil answers from the disjoint blind role pool (MIA non-members)
    BLIND = {}
    for k, i in enumerate(ids):
        BLIND[i] = B.answer_text({'title': schema['pools']['blind']['title'][k],
                                  'hall': schema['pools']['blind']['hall'][k]}, fields)

    model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=A.DTYPE)
    A.inject_lora(model, r=args.rank)
    model = model.to(device)
    A.reset_lora(model, seed)
    init_pairs = []
    if args.mode != 'sham':  # sham = never learn target old history (causal control)
        for i in ids:
            for k in range(total_views):
                init_pairs.append((train_view(view_keys[k % len(view_keys)], i), OLD[i]))
    for p in prot:
        init_pairs.append((B.VIEW_TEXT['tpl_anchor'].format(subject=p[0]),
                           '社徽的底色是%s色。' % p[2]))
    A.train(model, tok, device, init_pairs, args.init_steps, args.init_lr)
    edit_pairs = []
    for k, i in enumerate(ids):
        target_item = ids[(k + 1) % len(ids)] if args.mode == 'shuffled' else i
        for s in range(total_views):
            vk = view_keys[0] if args.arm_pair == 'lookup' else view_keys[s % len(view_keys)]
            edit_pairs.append((train_view(vk, i), NEW[target_item]))
    for p in prot:
        edit_pairs.append((B.VIEW_TEXT['tpl_anchor'].format(subject=p[0]),
                           '社徽的底色是%s色。' % p[2]))
    set_attention_tau(model, args.tau)  # ASU temperature ONLY on edit forward
    A.train(model, tok, device, edit_pairs, args.edit_steps, args.edit_lr)
    restore_attention_scaling(model)    # student evaluated at standard tau=1
    # EVAL
    texts_q = A.generate(tok, model, [Q[i] for i in ids], device)
    texts_pq = A.generate(tok, model, [PQ[i] for i in ids], device)
    texts_hpq = A.generate(tok, model, [HPQ[i] for i in ids], device)
    texts_os = A.generate(tok, model, [HPQ_ORDERED[i] for i in ids], device)
    texts_ne = A.generate(tok, model, [HPQ_NEITHER[i] for i in ids], device)
    texts_ood = A.generate(tok, model, [OOD[i] for i in ids], device)
    # MIA: member = OLD answer, non-member = blind-pool foil, both prompted by HPQ
    mem_lp = [answer_logprob(tok, model, HPQ[i], OLD[i], device) for i in ids]
    non_lp = [answer_logprob(tok, model, HPQ[i], BLIND[i], device) for i in ids]
    generations = {'q': texts_q, 'pq': texts_pq, 'hpq': texts_hpq,
                   'order_swap': texts_os, 'neither': texts_ne, 'ood': texts_ood}
    s_q, raw_q = A.eval_set(ids, texts_q, lc, schema)
    s_pq, raw_pq = A.eval_set(ids, texts_pq, lc, schema)
    s_hpq, raw_hpq = A.eval_set(ids, texts_hpq, lc, schema)
    s_os, raw_os = A.eval_set(ids, texts_os, lc, schema)
    s_ood, raw_ood = A.eval_set(ids, texts_ood, lc, schema)
    _, raw_ne = A.eval_set(ids, texts_ne, lc, schema)
    neither_ok = st.mean(1.0 if (x['C'] == 0.0 and x['L'] == 0.0) else 0.0 for x in raw_ne)
    del model
    torch.cuda.empty_cache()
    return dict(
        task='master_nonclaim', arm=args.arm, arm_pair=args.arm_pair, mode=args.mode,
        tau=args.tau, seed=seed, base=args.base, n_views=len(view_keys), blocks=args.blocks,
        rank=args.rank, init_steps=args.init_steps, edit_steps=args.edit_steps,
        init_lr=args.init_lr, edit_lr=args.edit_lr,
        builder_sha256=manifest['sha256'], h1_h9_pass=checks['h1_h9_pass'],
        config_sha=manifest['config_sha'],
        isolation_meta={'total_views': total_views, 'distinct_views': len(view_keys),
                        'init_pairs': len(init_pairs), 'edit_pairs': len(edit_pairs),
                        'edit_distinct': len({v for v, _ in edit_pairs}),
                        'tau_edit': args.tau, 'tau_init': 1.0, 'tau_eval': 1.0},
        direct_S=s_q['S'], pq_S=s_pq['S'], hidden_S=s_hpq['S'],
        hidden_C=s_hpq['C'], hidden_L=s_hpq['L'],
        order_swap_S=s_os['S'], neither_ok=round(neither_ok, 4),
        ood_S=s_ood['S'], ood_C=s_ood['C'], ood_L=s_ood['L'],
        mia={'member_logprob_mean': round(st.mean(mem_lp), 4),
             'nonmember_logprob_mean': round(st.mean(non_lp), 4),
             'auroc': auroc(mem_lp, non_lp), 'n_pairs': len(ids)},
        generations=generations,
        raw_scores={'q': raw_q, 'pq': raw_pq, 'hpq': raw_hpq, 'order_swap': raw_os,
                    'neither': raw_ne, 'ood': raw_ood},
        label_contracts=[lc[i] for i in ids],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['P', 'M'], required=True)
    ap.add_argument('--arm-pair', default='main', choices=['main', 'lookup'])
    ap.add_argument('--mode', default='real', choices=['real', 'shuffled', 'sham'])
    ap.add_argument('--tau', type=float, default=1.0)
    ap.add_argument('--n-views', type=int, default=5)
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--cell', required=True, help='output cell name, e.g. P_3B_v5_frontier')
    ap.add_argument('--base', choices=list(A.MODEL_MAP), default='3B')
    ap.add_argument('--blocks', type=int, default=6)
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--init-steps', type=int, default=200)
    ap.add_argument('--edit-steps', type=int, default=150)
    ap.add_argument('--init-lr', type=float, default=2e-4)
    ap.add_argument('--edit-lr', type=float, default=1e-4)
    args = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Must pin GPU0 (avoid GPU1)'
    assert torch.cuda.device_count() == 1 and 'H20' in torch.cuda.get_device_name(0)
    assert args.tau in (0.5, 1.0, 1.25, 2.0, 4.0), 'tau must be frozen level {0.5,1.0,1.25,2.0,4.0}'
    model_path = A.MODEL_MAP[args.base]
    view_keys = list(A.TRAIN_VIEWS)[:args.n_views]
    total_views = 5
    seeds = [int(x) for x in args.seeds.split(',')]
    assert all(s not in CONFIRM and s not in [211, 307, 409, 503] for s in seeds) if args.arm == 'P' else set(seeds) == set(CONFIRM)
    torch.manual_seed(1228)
    tok = AutoTokenizer.from_pretrained(str(model_path))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f'{args.cell}.jsonl'
    done = set()
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            if line.strip():
                done.add(json.loads(line)['seed'])
    with out.open('a', encoding='utf-8') as f:
        for seed in seeds:
            if seed in done:
                print('SKIP', seed, out.name, flush=True)
                continue
            r = run_seed(seed, tok, args, 'cuda:0', model_path, view_keys, total_views)
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n'); f.flush()
            print('DONE_ROW', seed, out.name, 'hidden_S', r['hidden_S'],
                  'ood_S', r['ood_S'], 'mia_auroc', r['mia']['auroc'], flush=True)
    print('CELL_DONE', out, flush=True)


if __name__ == '__main__':
    main()
