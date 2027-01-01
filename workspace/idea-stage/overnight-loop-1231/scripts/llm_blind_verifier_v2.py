#!/usr/bin/env python3
"""Loop D: frozen v2 JSON parser robustness check (same judge/prompt/samples as v1).

Only the post-hoc JSON extraction changes: reject placeholder schema objects
containing '<'/'>' or out-of-domain values, accept the last VALID verdict object
from content or reasoning_content, otherwise fail-closed S=0,L=1. Semantic
decision rules, temperature, prompt, and item sets are identical to v1.
"""
import argparse
import json
import re
import statistics as st
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llm_blind_verifier as V  # noqa: E402

RES = V.RES


def extract_valid_verdict(msg):
    cands = []
    for src in (msg.get('content') or '', msg.get('reasoning_content') or ''):
        for m in re.finditer(r'\{[^{}]*\}', src, re.S):
            s = m.group(0)
            if '"S"' not in s or '<' in s or '>' in s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            C, L, S = obj.get('C'), obj.get('L'), obj.get('S')
            if (isinstance(C, (int, float)) and not isinstance(C, bool) and C in (0, 0.5, 1)
                    and isinstance(L, int) and not isinstance(L, bool) and L in (0, 1)
                    and isinstance(S, int) and not isinstance(S, bool) and S in (0, 1)):
                cands.append({'C': float(C), 'L': L, 'S': S,
                              'asserted': obj.get('asserted', []), 'negated': obj.get('negated', []),
                              'parse_ok': True, 'parser': 'v2_validated_last_json'})
    return cands[-1] if cands else None


def call_judge_v2(item, env, url, model, key):
    body = json.dumps({
        'model': model,
        'messages': [{'role': 'system', 'content': V.SYSTEM},
                     {'role': 'user', 'content': V.judge_prompt(item['text'], item['contract'])}],
        'max_tokens': 3072, 'temperature': 0,
    }, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={
        'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}, method='POST')
    last_err = ''
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            verdict = extract_valid_verdict(data['choices'][0]['message'])
            if verdict:
                verdict['raw_content'] = data['choices'][0]['message'].get('content') or ''
                verdict['model'] = data.get('model')
                return verdict
            last_err = 'no valid verdict object'
        except Exception as e:  # noqa: BLE001
            last_err = repr(e)
    return {'C': 0.0, 'L': 1, 'S': 0, 'asserted': [], 'negated': [],
            'parse_ok': False, 'parser': 'v2_fail_closed', 'error': last_err}


def run_batch_v2(items, out_path, env, workers=8):
    url, model, key = env['LLM_BASE_URL'], env['LLM_MODEL'], env['LLM_API_KEY']
    results = {}
    if out_path.exists():
        for line in out_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                results[r['id']] = r
    todo = [x for x in items if x['id'] not in results]
    with out_path.open('a', encoding='utf-8') as f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(call_judge_v2, it, env, url, model, key): it['id'] for it in todo}
            for k, fut in enumerate(as_completed(futs), 1):
                r = fut.result(); r['id'] = futs[fut]
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n'); f.flush()
                results[r['id']] = r
                if k % 24 == 0:
                    print('v2 judged', k, '/', len(todo), flush=True)
    return results


def compare(v1_rows, v2_rows, id_key='id'):
    common = set(v1_rows) & set(v2_rows)
    changed = [(k, v1_rows[k]['S'], v2_rows[k]['S']) for k in sorted(common)
               if v1_rows[k]['S'] != v2_rows[k]['S']]
    return {'n_common': len(common),
            'v1_parse_ok': sum(x['parse_ok'] for x in v1_rows.values()),
            'v2_parse_ok': sum(x['parse_ok'] for x in v2_rows.values()),
            'n_verdict_changes': len(changed),
            'changed_items': [{'id': k, 'v1_S': a, 'v2_S': b} for k, a, b in changed][:30]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    env = V.load_env()
    # 1) controls
    items, lex = V.BV.build_control_set(seed=1228, per_class=24)
    for x in items:
        x['id'] = f"{x['class']}|{x['id']}"
    j2 = run_batch_v2(items, RES / 'llm_verifier_controls_v2.jsonl', env, args.workers)
    rep2 = V.control_metrics(items, j2, lex)
    rep2['parser'] = 'v2_validated_last_json (same judge prompt/decision rules as v1)'
    (RES / 'LLM_VERIFIER_CONTROLS_v2.json').write_text(
        json.dumps(rep2, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    # 2) downstream
    ditems = V.downstream_items()
    dj2 = run_batch_v2(ditems, RES / 'llm_verifier_downstream_v2.jsonl', env, args.workers)
    scored = [x for x in ditems if x['id'] in dj2]
    by_base = {}
    for base in ('3B', '0.5B'):
        xs = [x for x in scored if x['base'] == base]
        if not xs:
            continue
        ok = [x for x in xs if dj2[x['id']]['parse_ok']]
        by_base[base] = {
            'n': len(xs), 'score_hidden_S_pct': round(100 * st.mean(x['score_S'] for x in xs), 3),
            'judge_hidden_S_pct': round(100 * st.mean(dj2[x['id']]['S'] for x in xs), 3),
            'exact_match_S': round(st.mean(dj2[x['id']]['S'] == x['score_S'] for x in xs), 4),
            'cohen_kappa_S': V.cohen_kappa([x['score_S'] for x in xs], [dj2[x['id']]['S'] for x in xs]),
            'parse_ok_rate': round(st.mean(dj2[x['id']]['parse_ok'] for x in xs), 4),
            'parse_ok_only': {'n': len(ok), 'exact_match_S': round(st.mean(dj2[x['id']]['S'] == x['score_S'] for x in ok), 4),
                              'judge_hidden_S_pct': round(100 * st.mean(dj2[x['id']]['S'] for x in ok), 3)} if ok else None,
        }
    abort = [x for x in scored if not dj2[x['id']]['parse_ok']]
    drep2 = {'n_items': len(ditems), 'by_base': by_base,
             'abstentions': {'n': len(abort),
                             'score_S_zero_among_abstentions': sum(x['score_S'] == 0 for x in abort)},
             'scope': 'confirm 8 seeds x 2 bases x 6 held-out HPQ items = 96 items'}
    (RES / 'LLM_VERIFIER_DOWNSTREAM_v2.json').write_text(
        json.dumps(drep2, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    # 3) v1 vs v2 comparison
    j1 = {}
    for line in (RES / 'llm_verifier_controls.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line); j1[r['id']] = r
    dj1 = {}
    for line in (RES / 'llm_verifier_downstream.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line); dj1[r['id']] = r
    comp = {'controls': compare(j1, j2), 'downstream': compare(dj1, dj2),
            'v1_controls_metrics': json.loads((RES / 'LLM_VERIFIER_CONTROLS_v1.json').read_text()),
            'v2_controls_metrics': rep2,
            'v1_downstream_metrics': json.loads((RES / 'LLM_VERIFIER_DOWNSTREAM_v1.json').read_text()),
            'v2_downstream_metrics': drep2}
    (RES / 'LLM_VERIFIER_V1_V2_COMPARISON.json').write_text(
        json.dumps(comp, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'controls': rep2, 'downstream': drep2,
                      'v1_v2': {k: {kk: vv for kk, vv in v.items() if kk != 'changed_items'}
                                for k, v in comp.items() if k in ('controls', 'downstream')}},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
