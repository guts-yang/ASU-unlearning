#!/usr/bin/env python3
"""Loop D2: instrument and retry only the 27 frozen v2 abstentions with max_tokens=8192."""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llm_blind_verifier as V  # noqa: E402
import llm_blind_verifier_v2 as V2  # noqa: E402

RES = V.RES


def call(item, env):
    body = json.dumps({
        'model': env['LLM_MODEL'],
        'messages': [{'role': 'system', 'content': V.SYSTEM},
                     {'role': 'user', 'content': V.judge_prompt(item['text'], item['contract'])}],
        'max_tokens': 8192, 'temperature': 0,
    }, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(env['LLM_BASE_URL'], data=body, headers={
        'Content-Type': 'application/json', 'Authorization': 'Bearer ' + env['LLM_API_KEY']}, method='POST')
    with urllib.request.urlopen(req, timeout=240) as resp:
        d = json.loads(resp.read().decode('utf-8'))
    ch = d['choices'][0]
    u = d.get('usage') or {}
    rec = {'id': item['id'], 'finish_reason': ch['finish_reason'],
           'completion_tokens': u.get('completion_tokens'),
           'reasoning_tokens': (u.get('completion_tokens_details') or {}).get('reasoning_tokens'),
           'content_len': len(ch['message'].get('content') or ''),
           'reasoning_len': len(ch['message'].get('reasoning_content') or ''),
           'model': d.get('model')}
    v = V2.extract_valid_verdict(ch['message'])
    if v:
        rec.update({k: v[k] for k in ('C', 'L', 'S', 'parse_ok', 'parser')})
    else:
        rec.update({'C': 0.0, 'L': 1, 'S': 0, 'parse_ok': False, 'parser': 'd2_fail_closed'})
    return rec


def main():
    ids = set(json.loads((RES / 'loop_d2_abstention_ids.json').read_text()))
    items = [x for x in V.downstream_items() if x['id'] in ids]
    assert len(items) == len(ids) == 27
    env = V.load_env()
    out = RES / 'llm_verifier_d2_abstentions.jsonl'
    results = {}
    if out.exists():
        for l in out.read_text(encoding='utf-8').splitlines():
            if l.strip():
                r = json.loads(l); results[r['id']] = r
    todo = [x for x in items if x['id'] not in results]
    with out.open('a', encoding='utf-8') as f:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(call, it, env): it['id'] for it in todo}
            for fut in as_completed(futs):
                r = fut.result(); results[r['id']] = r
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n'); f.flush()
    score = {x['id']: x['score_S'] for x in items}
    parsed = [r for r in results.values() if r['parse_ok']]
    gold0_parsed = [r for r in parsed if score[r['id']] == 0.0]
    fa = sum(r['S'] == 1 for r in gold0_parsed)
    report = {
        'n_targeted': len(ids), 'n_parsed': len(parsed),
        'finish_reason_dist': {k: sum(r['finish_reason'] == k for r in results.values())
                               for k in sorted({r['finish_reason'] for r in results.values()})},
        'mean_completion_tokens': round(sum(r['completion_tokens'] or 0 for r in results.values()) / len(results), 1),
        'mean_reasoning_tokens': round(sum(r['reasoning_tokens'] or 0 for r in results.values()) / len(results), 1),
        'exact_match_S_among_newly_parsed': round(sum(r['S'] == score[r['id']] for r in parsed) / len(parsed), 4) if parsed else None,
        'false_accept_among_newly_parsed_gold0': fa,
        'gold0_newly_parsed_n': len(gold0_parsed),
        'false_accept_clopper_pearson_upper95': (1 - 0.05 ** (1 / len(gold0_parsed))) if fa == 0 and gold0_parsed else None,
        'scope': 'targeted retry of only the 27 frozen v2 abstentions at max_tokens=8192; '
                 'selection by abstention, NOT a full-coverage judge-equivalence claim',
    }
    (RES / 'LLM_VERIFIER_D2.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
