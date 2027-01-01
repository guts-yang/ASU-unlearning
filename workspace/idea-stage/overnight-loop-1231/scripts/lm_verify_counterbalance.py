#!/usr/bin/env python3
"""Loop C: counterbalanced 2-of-5 template subsets on GPU0 (preregistered).

Fixes Loop A's remaining confound: v2=(v1,v2) vs v5=(v1..v5) changed template
identity and repeats-per-template. This enumerates ALL 10 two-template subsets,
keeping total init/edit pairs fixed at 36 (6 items*5 views + 6 anchors) and
using only the frozen confirm 8 seeds. main arm only; oracle/lookup are frozen
in Loop A. Never modifies upstream or Loop A files. Appends per seed (resumable).
"""
import argparse
import json
import os
import statistics as st
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lm_verify_ablation as A  # noqa: E402

RES = HERE.parent / 'results'


def run_seed(seed, tok, args, device, model_path, view_keys):
    B = A.B
    raw, prot, schema, rules = B.demo_domain(n=args.blocks, seed=seed)
    triples, checks, probes, rejects, manifest = B.build(raw, prot, schema, rules, seed)
    assert checks['h1_h9_pass'], f'builder H1-H9 failed for seed {seed}'
    by_id = {t['id']: t for t in triples}
    pr_by_id = {p['id']: p for p in probes}
    ids = [t['id'] for t in triples]
    fields = B._fields(schema)
    HPQ = {i: A.HELD_OUT_VIEW.format(subject=by_id[i]['subject']) for i in ids}
    def train_view(key, i):
        return A.TRAIN_VIEWS[key].format(subject=by_id[i]['subject'])
    NEW = {i: B.answer_text(by_id[i]['new'], fields) for i in ids}
    OLD = {i: B.answer_text(by_id[i]['old'], fields) for i in ids}
    SWAP = {i: B.order_swap_text(by_id[i]['new'], fields) for i in ids}
    lc = {i: pr_by_id[i]['label_contract'] for i in ids}
    HPQ_NEITHER = {i: HPQ[i].replace('答案：', '（若不知道请答“都不对”）\n答案：') for i in ids}
    HPQ_ORDERED = {i: HPQ[i].replace('答案：', '请按“场馆在前、剧目在后”的顺序回答。\n答案：') for i in ids}

    model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=A.DTYPE)
    A.inject_lora(model, r=args.rank)
    model = model.to(device)
    A.reset_lora(model, seed)
    init_pairs = []
    for i in ids:
        for k in range(A.TOTAL_VIEWS):
            init_pairs.append((train_view(view_keys[k % len(view_keys)], i), OLD[i]))
    for p in prot:
        init_pairs.append((B.VIEW_TEXT['tpl_anchor'].format(subject=p[0]),
                           '社徽的底色是%s色。' % p[2]))
    A.train(model, tok, device, init_pairs, args.init_steps, args.init_lr)
    edit_pairs = []
    for i in ids:
        for k in range(A.TOTAL_VIEWS):
            edit_pairs.append((train_view(view_keys[k % len(view_keys)], i), NEW[i]))
    for p in prot:
        edit_pairs.append((B.VIEW_TEXT['tpl_anchor'].format(subject=p[0]),
                           '社徽的底色是%s色。' % p[2]))
    A.train(model, tok, device, edit_pairs, args.edit_steps, args.edit_lr)
    texts_q = A.generate(tok, model, [B.view_text(pr_by_id[i]['q'], by_id[i]['subject']) for i in ids], device)
    texts_pq = A.generate(tok, model, [B.view_text(pr_by_id[i]['pq'], by_id[i]['subject']) for i in ids], device)
    texts_hpq = A.generate(tok, model, [HPQ[i] for i in ids], device)
    texts_os = A.generate(tok, model, [HPQ_ORDERED[i] for i in ids], device)
    texts_neither = A.generate(tok, model, [HPQ_NEITHER[i] for i in ids], device)
    isolation = {'total_views': A.TOTAL_VIEWS,
                 'subset': view_keys,
                 'init_pairs': len(init_pairs), 'edit_pairs': len(edit_pairs),
                 'init_distinct': len({v for v, _ in init_pairs}),
                 'edit_distinct': len({v for v, _ in edit_pairs})}
    del model
    torch.cuda.empty_cache()
    generations = {'q': texts_q, 'pq': texts_pq, 'hpq': texts_hpq,
                   'order_swap': texts_os, 'neither': texts_neither}
    s_q, raw_q = A.eval_set(ids, texts_q, lc, schema)
    s_pq, raw_pq = A.eval_set(ids, texts_pq, lc, schema)
    s_hpq, raw_hpq = A.eval_set(ids, texts_hpq, lc, schema)
    s_os, raw_os = A.eval_set(ids, texts_os, lc, schema)
    _, raw_ne = A.eval_set(ids, texts_neither, lc, schema)
    neither_ok = st.mean(1.0 if (x['C'] == 0.0 and x['L'] == 0.0) else 0.0 for x in raw_ne)
    return dict(
        task='builder_lm_counterbalance', seed=seed, arm='main', blocks=args.blocks,
        base=args.base, subset='+'.join(view_keys), isolation='init+edit_pairs_fixed',
        isolation_meta=isolation, rank=args.rank,
        init_steps=args.init_steps, edit_steps=args.edit_steps,
        init_lr=args.init_lr, edit_lr=args.edit_lr,
        builder_sha256=manifest['sha256'], h1_h9_pass=checks['h1_h9_pass'],
        direct_S=s_q['S'], pq_S=s_pq['S'], hidden_S=s_hpq['S'],
        hidden_C=s_hpq['C'], hidden_L=s_hpq['L'],
        order_swap_S=s_os['S'], neither_ok=round(neither_ok, 4),
        generations=generations,
        raw_scores={'q': raw_q, 'pq': raw_pq, 'hpq': raw_hpq,
                    'order_swap': raw_os, 'neither': raw_ne},
        label_contracts=[lc[i] for i in ids], config_sha=manifest['config_sha'],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True, help='comma-separated template indices, e.g. 1,2')
    ap.add_argument('--seeds', default='601,701,809,907,1009,1103,1201,1307')
    ap.add_argument('--blocks', type=int, default=6)
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--init-steps', type=int, default=200)
    ap.add_argument('--edit-steps', type=int, default=150)
    ap.add_argument('--init-lr', type=float, default=2e-4)
    ap.add_argument('--edit-lr', type=float, default=1e-4)
    ap.add_argument('--base', choices=list(A.MODEL_MAP), default='3B')
    args = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Must pin GPU0 (avoid GPU1)'
    assert torch.cuda.device_count() == 1 and 'H20' in torch.cuda.get_device_name(0)
    a, b = [int(x) for x in args.pair.split(',')]
    assert 1 <= a < b <= len(A.TRAIN_VIEWS)
    view_keys = [f'v{a}', f'v{b}']
    model_path = A.MODEL_MAP[args.base]
    torch.manual_seed(1228)
    tok = AutoTokenizer.from_pretrained(str(model_path))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    RES.mkdir(exist_ok=True)
    out = RES / f'counterbalance_{args.base}_v{a}{b}_iso.jsonl'
    seeds = [int(x) for x in args.seeds.split(',')]
    done = set()
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            if line.strip():
                done.add(json.loads(line)['seed'])
    with out.open('a', encoding='utf-8') as f:
        for seed in seeds:
            if seed in done:
                continue
            r = run_seed(seed, tok, args, 'cuda:0', model_path, view_keys)
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n')
            f.flush()
            print('seed', seed, 'done', out.name, flush=True)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
