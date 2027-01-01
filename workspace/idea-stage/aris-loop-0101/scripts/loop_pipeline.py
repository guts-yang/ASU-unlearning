#!/usr/bin/env python3
"""ARIS Phase-2 idempotent GPU0 pipeline (NON_CLAIM / DIAGNOSTIC_ONLY).

Implements frozen prereg/LOOP_PROTOCOL.md + prereg/PREREG.md without modifying
any upstream frozen file. Reuses read-only imports from overnight-loop-1231/scripts
and benchmark-builder-1231/idea-stage/builder.py.

Arms:
  D : deepening of the narrow positive signal (3B, fixed 36 pairs, v2/v5,
      fresh frontier-2 seeds, + lookup control) -> lam=0, tau=1.
  U : new causal mechanism = edit-stage old-core unlikelihood suppression
      loss = CE(new) + lam * mean(-log(1 - p(old_core_token))),
      with lam=0 causal control (frozen upstream rows), shuffled_contract
      data negative control, sham causal control, tau=1 throughout.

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
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # .../workspace/idea-stage
UP_SCRIPTS = ROOT / 'overnight-loop-1231' / 'scripts'
sys.path.insert(0, str(UP_SCRIPTS))
import lm_verify_ablation as A  # noqa: E402
import master_pipeline as M  # noqa: E402

B = A.B
OUTROOT = HERE.parent
RES = OUTROOT / 'results'
TRACES = OUTROOT / 'traces'
CONFIRM = M.CONFIRM
FRONTIER = M.FRONTIER
FRONTIER2 = [2309, 2411, 2503, 2609, 2711, 2803, 2909, 3011]
OOD_VIEW = M.OOD_VIEW


def canon(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def train_unlikelihood(model, tok, device, pairs, old_targets, steps, lr, lam):
    """Standard CE on new-core pairs + lam * old-core unlikelihood penalty."""
    opt = torch.optim.AdamW(A.lora_params(model), lr=lr)
    prompts = [p for p, _ in pairs]
    comps = [c for _, c in pairs]
    idx_old = [j for j, o in enumerate(old_targets) if o is not None]
    for _ in range(steps):
        opt.zero_grad()
        ids, lab, mask = A.encode(tok, prompts, comps, device)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                             lab[:, 1:].reshape(-1), ignore_index=-100)
        loss = ce
        ul_val = 0.0
        if lam > 0.0 and idx_old:
            op = [prompts[j] for j in idx_old]
            oc = [old_targets[j] for j in idx_old]
            oids, olab, omask = A.encode(tok, op, oc, device)
            ologits = model(input_ids=oids, attention_mask=omask).logits[:, :-1].float()
            target = olab[:, 1:]
            valid = target != -100
            logp = F.log_softmax(ologits, dim=-1)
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
    old_targets = []
    for k, i in enumerate(ids):
        target_item = ids[(k + 1) % len(ids)] if args.mode == 'shuffled' else i
        for s in range(total_views):
            vk = view_keys[0] if args.arm_pair == 'lookup' else view_keys[s % len(view_keys)]
            edit_pairs.append((train_view(vk, i), NEW[target_item]))
            old_targets.append(OLD[target_item] if args.lam > 0 else None)
    for p in prot:
        edit_pairs.append((B.VIEW_TEXT['tpl_anchor'].format(subject=p[0]),
                           '社徽的底色是%s色。' % p[2]))
        old_targets.append(None)
    model, last_ul = train_unlikelihood(model, tok, device, edit_pairs, old_targets,
                                        args.edit_steps, args.edit_lr, args.lam)
    assert True  # tau frozen at 1.0 (no --tau CLI in Phase-2 protocol)

    # EVAL (student always evaluated at standard tau=1)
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
        task='aris_phase2_nonclaim', arm=args.arm, arm_pair=args.arm_pair,
        mode=args.mode, lam=args.lam, tau=1.0, seed=seed, base=args.base,
        n_views=len(view_keys), blocks=args.blocks, rank=args.rank,
        init_steps=args.init_steps, edit_steps=args.edit_steps,
        init_lr=args.init_lr, edit_lr=args.edit_lr,
        builder_sha256=manifest['sha256'], h1_h9_pass=checks['h1_h9_pass'],
        config_sha=manifest['config_sha'],
        isolation_meta={'total_views': total_views, 'distinct_views': len(view_keys),
                        'init_pairs': len(init_pairs), 'edit_pairs': len(edit_pairs),
                        'init_distinct': len({v for v, _ in init_pairs}),
                        'edit_distinct': len({v for v, _ in edit_pairs}),
                        'old_unlikelihood_pairs': sum(1 for x in old_targets if x is not None),
                        'last_unlikelihood_loss': last_ul, 'tau_init': 1.0, 'tau_edit': 1.0,
                        'tau_eval': 1.0},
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
    chain_ok = verify_chain(rows)
    n = len(rows)
    summary = {
        'cell': cell, 'n_rows': n, 'hash_chain_ok': chain_ok,
        'claim_status': 'NON_CLAIM', 'seeds': [r['seed'] for r in rows],
        'mean_hidden_S_pct': round(100 * st.mean(r['hidden_S'] for r in rows), 3) if n else None,
        'mean_ood_S_pct': round(100 * st.mean(r['ood_S'] for r in rows), 3) if n else None,
        'mean_mia_auroc': round(st.mean(r['mia']['auroc'] for r in rows), 4) if n else None,
        'builder_sha256_unique': sorted({r['builder_sha256'] for r in rows}),
        'config_sha_unique': sorted({r['config_sha'] for r in rows}),
    }
    (TRACES / f'{cell}_TRACE.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = [f'# Cell Report: {cell} (NON_CLAIM / SAME_FAMILY_DIAGNOSTIC)', '',
             f'- 生成时间：{__import__("datetime").datetime.now(__import__("datetime").timezone(__import__("datetime").timedelta(hours=8))).isoformat()}',
             f'- 行数：`{n}`；哈希链 `{"PASS" if chain_ok else "FAIL"}`',
             f'- 协议：`prereg/LOOP_PROTOCOL.md` + `prereg/PREREG.md`，门槛冻结未放宽',
             '', '| 指标 | 值 |', '|---|---:|',
             f'| mean hidden_S | {summary["mean_hidden_S_pct"]} % |',
             f'| mean ood_S | {summary["mean_ood_S_pct"]} % |',
             f'| mean MIA AUROC | {summary["mean_mia_auroc"]} |',
             '', '边界：有限域合成诊断；hy4 仅同家族诊断，跨家族验收门 `REVIEW_UNAVAILABLE`；不得升级 claim。']
    (TRACES / f'{cell}_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['D', 'U'], required=True)
    ap.add_argument('--arm-pair', default='main', choices=['main', 'lookup'])
    ap.add_argument('--mode', default='real', choices=['real', 'shuffled', 'sham'])
    ap.add_argument('--lam', type=float, default=0.0)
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
    assert args.lam in (0.0, 0.25, 0.5), 'lam must be frozen level {0.0,0.25,0.5}'
    if args.arm == 'D':
        assert args.lam == 0.0 and args.mode == 'real' and args.n_views in (2, 5)
    else:
        assert args.n_views == 5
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
        for line in out.read_text(encoding='utf-8').splitlines():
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
    s = write_cell_report(args.cell, rows)
    print('CELL_DONE', json.dumps(s, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
