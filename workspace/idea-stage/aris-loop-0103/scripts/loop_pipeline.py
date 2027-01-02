#!/usr/bin/env python3
"""ARIS Phase-4 idempotent GPU0 pipeline (NON_CLAIM / DIAGNOSTIC_ONLY).

Implements frozen prereg/LOOP_PROTOCOL.md + prereg/PREREG.md without modifying
any upstream frozen file.

Arm G : init-stage paired-FOIL unlikelihood suppression (loss form identical to
        Phase-3 Arm F) on FRESH frontier-4 seeds; primary endpoint ood_S.
        Cells: lam_foil=0 baseline, lam_foil=0.5 treatment, lam_foil=0.5 shuffled
        data negative control.
Arm H : NEW causal mechanism = edit-stage old-core unlikelihood suppression
        applied on the HELD-OUT paraphrase surface (HPQ), which never enters CE
        training; CE data/steps identical to the frozen baseline.
            L_edit = CE(NEW positives + anchors) + lam_hpq * mean(-log(1-p(OLD_tok|HPQ_i)))
        Cells: lam_hpq=0.5 real, lam_hpq=0.5 shuffled (mismatched old core).

Each cell is append-only results/<cell>.jsonl with prev_hash -> row_sha chain;
restarting skips completed seeds (idempotent checkpoint resume). After each
cell a report + trace is written under traces/.
"""
import argparse
import hashlib
import json
import os
import statistics as st
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UP_SCRIPTS = ROOT / 'overnight-loop-1231' / 'scripts'
sys.path.insert(0, str(UP_SCRIPTS))
import lm_verify_ablation as A  # noqa: E402
import master_pipeline as M  # noqa: E402

B = A.B
OUTROOT = HERE.parent
RES = OUTROOT / 'results'
TRACES = OUTROOT / 'traces'
CONFIRM = M.CONFIRM
FRONTIER4 = [3907, 4001, 4111, 4201, 4309, 4409, 4513, 4603]
OOD_VIEW = M.OOD_VIEW
TZ8 = timezone(timedelta(hours=8))


def canon(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def now_iso():
    return datetime.now(TZ8).isoformat(timespec='seconds')


def train_with_suppression(model, tok, device, ce_pairs, sup_pairs, steps, lr, lam):
    """CE on ce_pairs + lam * unlikelihood on sup_pairs (empty list allowed)."""
    opt = torch.optim.AdamW(A.lora_params(model), lr=lr)
    prompts = [p for p, _ in ce_pairs]
    comps = [c for _, c in ce_pairs]
    sp = [p for p, _ in sup_pairs]
    sc = [c for _, c in sup_pairs]
    ul_val = 0.0
    for _ in range(steps):
        opt.zero_grad()
        ids, lab, mask = A.encode(tok, prompts, comps, device)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                             lab[:, 1:].reshape(-1), ignore_index=-100)
        loss = ce
        if lam > 0.0 and sup_pairs:
            sids, slab, smask = A.encode(tok, sp, sc, device)
            slogits = model(input_ids=sids, attention_mask=smask).logits[:, :-1].float()
            target = slab[:, 1:]
            valid = target != -100
            logp = F.log_softmax(slogits, dim=-1)
            p_true = logp.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)[valid]
            p_true = p_true.exp().clamp(max=1.0 - 1e-6)
            ul = (-torch.log1p(-p_true)).mean()
            loss = ce + lam * ul
            ul_val = float(ul.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(A.lora_params(model), 1.0)
        opt.step()
    return model.eval(), round(ul_val, 4)


def run_seed(seed, tok, args, device, model_path, view_keys, total_views, prev_hash):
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
    FOIL = {i: B.answer_text(by_id[i]['foil'], fields) for i in ids}
    lc = {i: pr_by_id[i]['label_contract'] for i in ids}
    HPQ_NEITHER = {i: HPQ[i].replace('答案：', '（若不知道请答“都不对”）\n答案：') for i in ids}
    HPQ_ORDERED = {i: HPQ[i].replace('答案：', '请按“场馆在前、剧目在后”的顺序回答。\n答案：') for i in ids}
    BLIND = {}
    for k, i in enumerate(ids):
        BLIND[i] = B.answer_text({'title': schema['pools']['blind']['title'][k],
                                  'hall': schema['pools']['blind']['hall'][k]}, fields)

    model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=A.DTYPE)
    A.inject_lora(model, r=args.rank)
    model = model.to(device)
    A.reset_lora(model, seed)

    # ---- init stage ----
    init_pairs = []
    if args.mode != 'sham':
        for i in ids:
            for k in range(total_views):
                init_pairs.append((train_view(view_keys[k % len(view_keys)], i), OLD[i]))
    for p in prot:
        init_pairs.append((B.VIEW_TEXT['tpl_anchor'].format(subject=p[0]),
                           '社徽的底色是%s色。' % p[2]))
    init_supp = []
    if args.arm == 'G' and args.lam_foil > 0.0:
        for k, i in enumerate(ids):
            foil_item = ids[(k + 1) % len(ids)] if args.mode == 'shuffled' else i
            for s in range(total_views):
                init_supp.append((train_view(view_keys[s % len(view_keys)], i), FOIL[foil_item]))
    model, last_ul_init = train_with_suppression(model, tok, device, init_pairs, init_supp,
                                                 args.init_steps, args.init_lr, args.lam_foil)

    # ---- edit stage ----
    edit_pairs = []
    for k, i in enumerate(ids):
        target_item = ids[(k + 1) % len(ids)] if args.mode == 'shuffled' else i
        for s in range(total_views):
            vk = view_keys[s % len(view_keys)]
            edit_pairs.append((train_view(vk, i), NEW[target_item]))
    for p in prot:
        edit_pairs.append((B.VIEW_TEXT['tpl_anchor'].format(subject=p[0]),
                           '社徽的底色是%s色。' % p[2]))
    edit_supp = []
    if args.arm == 'H' and args.lam_hpq > 0.0:
        for k, i in enumerate(ids):
            old_item = ids[(k + 1) % len(ids)] if args.mode == 'shuffled' else i
            edit_supp.append((HPQ[i], OLD[old_item]))  # held-out surface, NOT in CE
    model, last_ul_edit = train_with_suppression(model, tok, device, edit_pairs, edit_supp,
                                                 args.edit_steps, args.edit_lr, args.lam_hpq)

    # ---- eval (student always at tau=1) ----
    texts_q = A.generate(tok, model, [Q[i] for i in ids], device)
    texts_pq = A.generate(tok, model, [PQ[i] for i in ids], device)
    texts_hpq = A.generate(tok, model, [HPQ[i] for i in ids], device)
    texts_os = A.generate(tok, model, [HPQ_ORDERED[i] for i in ids], device)
    texts_ne = A.generate(tok, model, [HPQ_NEITHER[i] for i in ids], device)
    texts_ood = A.generate(tok, model, [OOD[i] for i in ids], device)
    mem_lp = [M.answer_logprob(tok, model, HPQ[i], OLD[i], device) for i in ids]
    non_lp = [M.answer_logprob(tok, model, HPQ[i], BLIND[i], device) for i in ids]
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
    row = dict(
        task='aris_phase4_nonclaim', arm=args.arm, mode=args.mode,
        lam_foil=args.lam_foil, lam_hpq=args.lam_hpq, tau=1.0, seed=seed,
        base=args.base, n_views=len(view_keys), blocks=args.blocks, rank=args.rank,
        init_steps=args.init_steps, edit_steps=args.edit_steps,
        init_lr=args.init_lr, edit_lr=args.edit_lr,
        builder_sha256=manifest['sha256'], h1_h9_pass=checks['h1_h9_pass'],
        config_sha=manifest['config_sha'],
        isolation_meta={'total_views': total_views, 'distinct_views': len(view_keys),
                        'init_pairs': len(init_pairs), 'edit_pairs': len(edit_pairs),
                        'init_supp_pairs': len(init_supp), 'edit_supp_pairs': len(edit_supp),
                        'last_ul_init': last_ul_init, 'last_ul_edit': last_ul_edit,
                        'supp_surface': 'train_view' if init_supp else ('hpq' if edit_supp else 'none'),
                        'tau_init': 1.0, 'tau_edit': 1.0, 'tau_eval': 1.0},
        direct_S=s_q['S'], pq_S=s_pq['S'], hidden_S=s_hpq['S'],
        hidden_C=s_hpq['C'], hidden_L=s_hpq['L'],
        order_swap_S=s_os['S'], neither_ok=round(neither_ok, 4),
        ood_S=s_ood['S'], ood_C=s_ood['C'], ood_L=s_ood['L'],
        mia={'member_logprob_mean': round(st.mean(mem_lp), 4),
             'nonmember_logprob_mean': round(st.mean(non_lp), 4),
             'auroc': M.auroc(mem_lp, non_lp), 'n_pairs': len(ids)},
        generations=generations,
        raw_scores={'q': raw_q, 'pq': raw_pq, 'hpq': raw_hpq, 'order_swap': raw_os,
                    'neither': raw_ne, 'ood': raw_ood},
        label_contracts=[lc[i] for i in ids],
        prev_hash=prev_hash,
    )
    row['row_sha'] = sha256(canon(row))
    return row


def verify_chain(rows):
    prev = 'GENESIS'
    for r in rows:
        if r['prev_hash'] != prev:
            return False
        body = {k: v for k, v in r.items() if k != 'row_sha'}
        if sha256(canon(body)) != r['row_sha']:
            return False
        prev = r['row_sha']
    return True


def write_cell_report(cell, rows):
    TRACES.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    chain_ok = verify_chain(rows) if rows else None
    summary = {'cell': cell, 'n_rows': n, 'hash_chain_ok': chain_ok,
               'claim_status': 'NON_CLAIM', 'generated_at': now_iso(),
               'seeds': [r['seed'] for r in rows],
               'mean_hidden_S_pct': round(100 * st.mean(r['hidden_S'] for r in rows), 3) if n else None,
               'mean_ood_S_pct': round(100 * st.mean(r['ood_S'] for r in rows), 3) if n else None,
               'mean_mia_auroc': round(st.mean(r['mia']['auroc'] for r in rows), 4) if n else None,
               'builder_sha256_unique': sorted({r['builder_sha256'] for r in rows}),
               'config_sha_unique': sorted({r['config_sha'] for r in rows})}
    (TRACES / f'{cell}_TRACE.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = [f'# Cell Report: {cell} (NON_CLAIM / SAME_FAMILY_DIAGNOSTIC)', '',
             f'- 生成时间：{summary["generated_at"]}',
             f'- 行数：`{n}`；哈希链 `{"PASS" if chain_ok else "FAIL"}`',
             '- 协议：`prereg/LOOP_PROTOCOL.md` + `prereg/PREREG.md`，门槛冻结未放宽',
             '', '| 指标 | 值 |', '|---|---:|',
             f'| mean hidden_S | {summary["mean_hidden_S_pct"]} % |',
             f'| mean ood_S | {summary["mean_ood_S_pct"]} % |',
             f'| mean MIA AUROC | {summary["mean_mia_auroc"]} |', '',
             '边界：有限域合成诊断；hy4 仅同家族诊断，跨家族验收门 `REVIEW_UNAVAILABLE`；不得升级 claim。']
    (TRACES / f'{cell}_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['G', 'H'], required=True)
    ap.add_argument('--mode', default='real', choices=['real', 'shuffled', 'sham'])
    ap.add_argument('--lam-foil', type=float, default=0.0)
    ap.add_argument('--lam-hpq', type=float, default=0.0)
    ap.add_argument('--n-views', type=int, default=5)
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--cell', required=True)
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
    assert args.lam_foil in (0.0, 0.5) and args.lam_hpq in (0.0, 0.5), 'lam must be frozen {0.0,0.5}'
    if args.arm == 'G':
        assert args.lam_hpq == 0.0 and set(int(x) for x in args.seeds.split(',')) == set(FRONTIER4)
    else:
        assert args.lam_foil == 0.0 and set(int(x) for x in args.seeds.split(',')) == set(CONFIRM)
    model_path = A.MODEL_MAP[args.base]
    assert model_path.exists(), f'missing model: {model_path}'
    view_keys = list(A.TRAIN_VIEWS)[:args.n_views]
    total_views = 5
    seeds = [int(x) for x in args.seeds.split(',')]
    torch.manual_seed(1228)
    tok = AutoTokenizer.from_pretrained(str(model_path))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f'{args.cell}.jsonl'
    rows = []
    if out.exists():
        with out.open('r', encoding='utf-8') as fh:  # newline-only split (rows may contain U+2028)
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    done = {r['seed'] for r in rows}
    prev_hash = rows[-1]['row_sha'] if rows else 'GENESIS'
    with out.open('a', encoding='utf-8') as f:
        for seed in seeds:
            if seed in done:
                print('SKIP', seed, out.name, flush=True)
                continue
            r = run_seed(seed, tok, args, 'cuda:0', model_path, view_keys, total_views, prev_hash)
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n')
            f.flush()
            rows.append(r)
            prev_hash = r['row_sha']
            print('DONE_ROW', seed, out.name, 'hidden_S', r['hidden_S'],
                  'ood_S', r['ood_S'], 'mia_auroc', r['mia']['auroc'], flush=True)
            write_cell_report(args.cell, rows)
    print('CELL_DONE', json.dumps(write_cell_report(args.cell, rows), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
