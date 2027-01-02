#!/usr/bin/env python3
"""ARIS Phase-3 judge stage: hy4 SAME_FAMILY_DIAGNOSTIC blind semantic verdicts.

Idempotent by (cell, seed, item_id, view). Reuses the frozen upstream v2 parser
with max_tokens=8192 (Loop D2 budget). Cross-family acceptance gate is ALWAYS
REVIEW_UNAVAILABLE; verdicts are diagnostic only (NON_CLAIM).
"""
import argparse
import json
import statistics as st
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UP = ROOT / 'overnight-loop-1231' / 'scripts'
sys.path.insert(0, str(UP))
import llm_blind_verifier as V  # noqa: E402
import llm_blind_verifier_v2 as V2  # noqa: E402

OUT = HERE.parent
RES = OUT / 'results'
TRACES = OUT / 'traces'


def collect_items():
    items = []
    for f in sorted(RES.glob('*.jsonl')):
        if f.name.startswith('judge_'):
            continue
        with f.open('r', encoding='utf-8') as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                for view in ('hpq', 'ood'):
                    for k, (text, lc) in enumerate(zip(r['generations'][view], r['label_contracts'])):
                        pid = r['raw_scores'][view][k]['prompt_id']
                        items.append({'id': f'{f.stem}|s{r["seed"]}|{view}|{pid}',
                                      'cell': f.stem, 'seed': r['seed'], 'view': view,
                                      'text': text, 'contract': lc,
                                      'score_S': r['raw_scores'][view][k]['S'],
                                      'score_C': r['raw_scores'][view][k]['C'],
                                      'score_L': r['raw_scores'][view][k]['L']})
    return items


def call_judge(item, env):
    body = json.dumps({
        'model': env['LLM_MODEL'],
        'messages': [{'role': 'system', 'content': V.SYSTEM},
                     {'role': 'user', 'content': V.judge_prompt(item['text'], item['contract'])}],
        'max_tokens': 8192, 'temperature': 0,
    }, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(env['LLM_BASE_URL'], data=body, headers={
        'Content-Type': 'application/json', 'Authorization': 'Bearer ' + env['LLM_API_KEY']}, method='POST')
    last_err = ''
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                d = json.loads(resp.read().decode('utf-8'))
            ch = d['choices'][0]
            v = V2.extract_valid_verdict(ch['message'])
            if v:
                return {'id': item['id'], 'S': v['S'], 'C': v['C'], 'L': v['L'],
                        'parse_ok': True, 'finish_reason': ch['finish_reason'],
                        'parser': 'master_v2_8192'}
            last_err = 'no valid verdict'
        except Exception as e:  # noqa: BLE001
            last_err = repr(e)
    return {'id': item['id'], 'S': 0, 'C': 0.0, 'L': 1, 'parse_ok': False,
            'error': last_err, 'parser': 'master_fail_closed'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-items', type=int, default=0)
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    TRACES.mkdir(parents=True, exist_ok=True)
    out = RES / 'judge_rows.jsonl'
    env = V.load_env()
    items = collect_items()
    done = set()
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            if line.strip():
                done.add(json.loads(line)['id'])
    todo = [x for x in items if x['id'] not in done]
    if args.max_items:
        todo = todo[:args.max_items]
    with out.open('a', encoding='utf-8') as f:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(call_judge, it, env): it['id'] for it in todo}
            for k, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n'); f.flush()
                if k % 48 == 0:
                    print('judged', k, '/', len(todo), flush=True)
    j = {}
    with out.open('r', encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line); j[r['id']] = r
    by_cell = {}
    for x in items:
        if x['id'] not in j:
            continue
        by_cell.setdefault((x['cell'], x['view']), []).append((x, j[x['id']]))
    rep = {'reviewer': 'hy4', 'reviewer_family': 'hunyuan',
           'role': 'SAME_FAMILY_DIAGNOSTIC',
           'cross_family_acceptance_gate': 'REVIEW_UNAVAILABLE',
           'claim_status': 'NON_CLAIM',
           'n_items_total': len(items), 'n_judged': len(j),
           'parse_ok_rate': round(st.mean(r['parse_ok'] for r in j.values()), 4) if j else None,
           'by_cell_view': {f'{c}|{v}': {
               'n': len(pairs),
               'score_S_pct': round(100 * st.mean(x['score_S'] for x, _ in pairs), 3),
               'judge_S_pct': round(100 * st.mean(r['S'] for _, r in pairs), 3),
               'exact_match_S': round(st.mean(r['S'] == x['score_S'] for x, r in pairs), 4),
               'cohen_kappa_S': V.cohen_kappa([x['score_S'] for x, _ in pairs],
                                              [r['S'] for _, r in pairs]),
               'parse_ok_rate': round(st.mean(r['parse_ok'] for _, r in pairs), 4),
           } for (c, v), pairs in sorted(by_cell.items())}}
    (TRACES / 'JUDGE_REPORT.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: rep[k] for k in ('n_items_total', 'n_judged', 'parse_ok_rate')}, indent=2))


if __name__ == '__main__':
    main()
