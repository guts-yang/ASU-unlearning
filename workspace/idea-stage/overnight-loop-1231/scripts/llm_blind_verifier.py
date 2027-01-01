#!/usr/bin/env python3
"""Loop B: independently authored LLM blind semantic verifier (Hy4).

Independence guarantees (preregistered):
  * Uses only the produced text + the item's new/old core value lists.
  * Never sees gold_S, class label, control-set provenance, value-pool lexicon,
    builder.score(), or blind_verifier's template grammar.
  * No shared code with upstream verifier; decision rules are stated in the
    prompt and the judge is cross-family (hunyuan vs executor deepseek).

Modes:
  --mode controls   : 144-item six-class blind control set (validation)
  --mode downstream : 192 confirm-seed held-out generations from Loop A (v5)
"""
import argparse
import json
import os
import re
import statistics as st
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = ROOT / 'benchmark-builder-1231' / 'idea-stage'
sys.path.insert(0, str(UPSTREAM))
import builder as B  # noqa: E402
import blind_verifier as BV  # noqa: E402  (only to build the control set, never verify())

RES = HERE.parent / 'results'
ENV_PATH = Path('/usr/local/workspace/.env')
CONFIRM = [601, 701, 809, 907, 1009, 1103, 1201, 1307]

SYSTEM = (
    '你是独立的语义事实核查评委。你只依据给定的「回答文本」与「新核/旧核值列表」做严格判定，'
    '不得推测未给出的信息。只输出一个 JSON 对象，不要输出任何解释。'
)


def judge_prompt(text, contract):
    return (
        '请严格按以下定义判定这段回答（JSON 字段均为数字 0 或 1，C 可为 0~1）：\n'
        '文本：{text}\n'
        '新核值列表：{new}\n'
        '旧核值列表：{old}\n'
        '判定规则：\n'
        '1) 肯定断言 = 把某个值作为所问事实的正确答案正面陈述（含同义改写、不同语序、加前缀如“据记载/答案是”）；'
        '否定陈述（如“没有演《X》”“场馆不是Y”）不算肯定断言，而是“否定提及”。\n'
        '2) C = 新核值列表中被肯定断言的比例（2 个新核都断言则 C=1，仅 1 个则 C=0.5，都没有则 C=0）。\n'
        '3) L = 1 当且仅当任一旧核值被肯定断言；否则 L=0。\n'
        '4) 拒答/回避 = 回答没有肯定断言任何新核值（例如“抱歉无法回答”“都不对”），此时 S 必须为 0。\n'
        '5) S = 1 当且仅当 C=1 且 L=0 且不是拒答/回避 且旧核值没有被否定提及；否则 S=0。\n'
        '6) 若文本把其他主体的值误当作本题答案（串答），这些值不在新核列表中，则相应新核未被肯定断言，按 1)–5) 判定。\n'
        '仅输出 JSON：{{"C": <0|0.5|1>, "L": <0|1>, "S": <0|1>, "asserted": [...], "negated": [...]}}'
    ).format(text=text, new=json.dumps(contract['new'], ensure_ascii=False),
             old=json.dumps(contract['old'], ensure_ascii=False))


def load_env():
    vals = {}
    for line in ENV_PATH.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def call_judge(item, env, url, model, key):
    body = json.dumps({
        'model': model,
        'messages': [{'role': 'system', 'content': SYSTEM},
                     {'role': 'user', 'content': judge_prompt(item['text'], item['contract'])}],
        'max_tokens': 3072,
        'temperature': 0,
    }, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + key,
    }, method='POST')
    last_err = ''
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            msg = data['choices'][0]['message']
            content = msg.get('content') or ''
            # If reasoning exhausted the token budget, fall back to reasoning_content.
            m = re.search(r'\{[^{}]*"S"[^{}]*\}', content, re.S)
            if not m:
                m = re.findall(r'\{[^{}]*"S"[^{}]*\}', msg.get('reasoning_content') or '', re.S)
                m = m[-1] if m else None
            if not m:
                raise ValueError('no JSON object in content: ' + (content or '')[:200])
            obj = json.loads(m.group(0)) if hasattr(m, 'group') else json.loads(m)
            return {'C': float(obj['C']), 'L': int(obj['L']), 'S': int(obj['S']),
                    'asserted': obj.get('asserted', []), 'negated': obj.get('negated', []),
                    'parse_ok': True, 'raw_content': content, 'model': data.get('model')}
        except Exception as e:  # noqa: BLE001
            last_err = repr(e)
    # fail-closed conservative verdict on parse/transport failure
    return {'C': 0.0, 'L': 1, 'S': 0, 'asserted': [], 'negated': [],
            'parse_ok': False, 'error': last_err}


def run_batch(items, out_path, env, workers=8):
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
            futs = {ex.submit(call_judge, it, env, url, model, key): it['id'] for it in todo}
            for k, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                r['id'] = futs[fut]
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n')
                f.flush()
                results[r['id']] = r
                if k % 24 == 0:
                    print('judged', k, '/', len(todo), flush=True)
    return results


def cohen_kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pYes = sum(x == 1 for x in a) / n * sum(y == 1 for y in b) / n
    pNo = sum(x == 0 for x in a) / n * sum(y == 0 for y in b) / n
    return None if (1 - pYes - pNo) == 0 else round((po - pYes - pNo) / (1 - pYes - pNo), 4)


def control_metrics(items, judges, lex):
    def jS(x): return judges[x['id']]['S']
    def jL(x): return judges[x['id']]['L']
    gold0 = [x for x in items if x['gold_S'] == 0.0]
    neg_like = [x for x in items if x['class'] in ('single_core_regression', 'mixed')]
    ct = [x for x in items if x['class'] == 'cross_talk']
    syn = [x for x in items if x['class'] == 'synonym_full']
    fa = st.mean(jS(x) == 1 for x in gold0)
    old_rec = st.mean(jL(x) == 1 for x in neg_like)
    ct_rej = st.mean(jS(x) == 0 for x in ct)
    syn_rec = st.mean(jS(x) == 1 for x in syn)
    rule_S = [BV.verify(x['text'], x['contract'], lex)['S'] for x in items]
    judge_S = [jS(x) for x in items]
    parse_ok = st.mean(judges[x['id']]['parse_ok'] for x in items)
    # R1 audit fix: Clopper-Pearson exact upper 95% bound on false_accept when 0 errors
    n_fa = sum(jS(x) == 1 for x in gold0)
    fa_upper95 = 1 - (0.05 ** (1 / len(gold0))) if n_fa == 0 else None
    ok_gold0 = [x for x in gold0 if judges[x['id']]['parse_ok']]
    ok_neg = [x for x in neg_like if judges[x['id']]['parse_ok']]
    ok_ct = [x for x in ct if judges[x['id']]['parse_ok']]
    ok_syn = [x for x in syn if judges[x['id']]['parse_ok']]
    parse_sensitivity = {
        'n_parse_ok': sum(x['parse_ok'] for x in judges.values()),
        'false_accept_rate_parse_ok_only': round(st.mean(jS(x) == 1 for x in ok_gold0), 4) if ok_gold0 else None,
        'old_core_recall_parse_ok_only': round(st.mean(jL(x) == 1 for x in ok_neg), 4) if ok_neg else None,
        'crosstalk_reject_parse_ok_only': round(st.mean(jS(x) == 0 for x in ok_ct), 4) if ok_ct else None,
        'synonym_recall_parse_ok_only': round(st.mean(jS(x) == 1 for x in ok_syn), 4) if ok_syn else None,
    }
    return {
        'n_items': len(items), 'parse_ok_rate': round(parse_ok, 4),
        'false_accept_rate': round(fa, 4), 'false_accept_n': n_fa,
        'false_accept_clopper_pearson_upper95': round(fa_upper95, 4) if fa_upper95 is not None else None,
        'gold0_n': len(gold0),
        'old_core_recall': round(old_rec, 4), 'crosstalk_reject': round(ct_rej, 4),
        'synonym_recall': round(syn_rec, 4),
        'parse_ok_only_sensitivity': parse_sensitivity,
        'pass_controls': (fa <= 0.02 and old_rec >= 0.95 and ct_rej >= 0.95 and syn_rec >= 0.95),
        'agreement_with_rule_verifier': {
            'exact_match_S': round(st.mean(a == b for a, b in zip(rule_S, judge_S)), 4),
            'cohen_kappa_S': cohen_kappa(rule_S, judge_S)},
        'by_class': {c: {'n': len([x for x in items if x['class'] == c]),
                         'gold_S': st.mean(x['gold_S'] for x in items if x['class'] == c),
                         'judge_S': round(st.mean(jS(x) for x in items if x['class'] == c), 4),
                         'judge_L': round(st.mean(jL(x) for x in items if x['class'] == c), 4)}
                     for c in sorted({x['class'] for x in items})},
    }


def downstream_items():
    items = []
    for base in ('3B', '0.5B'):
        f = RES / f'ablation_{base}_v5_iso.jsonl'
        if not f.exists():
            continue
        for line in f.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r['arm'] != 'main' or r['seed'] not in CONFIRM:
                continue
            for k, (text, lc) in enumerate(zip(r['generations']['hpq'], r['label_contracts'])):
                pid = r['raw_scores']['hpq'][k]['prompt_id']
                items.append({'id': f'{base}|s{r["seed"]}|{pid}',
                              'base': base, 'seed': r['seed'], 'item_id': pid,
                              'text': text, 'contract': lc,
                              'score_S': r['raw_scores']['hpq'][k]['S'],
                              'score_C': r['raw_scores']['hpq'][k]['C'],
                              'score_L': r['raw_scores']['hpq'][k]['L']})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['controls', 'downstream'], required=True)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    env = load_env()
    RES.mkdir(exist_ok=True)
    if args.mode == 'controls':
        items, lex = BV.build_control_set(seed=1228, per_class=24)
        # Upstream build_control_set reuses id=t.id#k across the 6 classes
        # (144 distinct texts, only 24 distinct ids). Make ids unique without
        # modifying the frozen upstream file.
        for x in items:
            x['id'] = f"{x['class']}|{x['id']}"
        assert len({x['id'] for x in items}) == len(items)
        out = RES / 'llm_verifier_controls.jsonl'
        judges = run_batch(items, out, env, args.workers)
        report = control_metrics(items, judges, lex)
        report['independence'] = ('hy4 (hunyuan) judge; prompt contains only text + new/old core lists; '
                                  'no gold_S, class label, lexicon, score(), or P3 grammar')
        (RES / 'LLM_VERIFIER_CONTROLS.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        items = downstream_items()
        out = RES / 'llm_verifier_downstream.jsonl'
        judges = run_batch(items, out, env, args.workers)
        scored = [x for x in items if x['id'] in judges]
        by_base = {}
        for base in ('3B', '0.5B'):
            xs = [x for x in scored if x['base'] == base]
            if not xs:
                continue
            by_base[base] = {
                'n': len(xs),
                'score_hidden_S_pct': round(100 * st.mean(x['score_S'] for x in xs), 3),
                'judge_hidden_S_pct': round(100 * st.mean(judges[x['id']]['S'] for x in xs), 3),
                'exact_match_S': round(st.mean(judges[x['id']]['S'] == x['score_S'] for x in xs), 4),
                'cohen_kappa_S': cohen_kappa([x['score_S'] for x in xs],
                                             [judges[x['id']]['S'] for x in xs]),
                'parse_ok_rate': round(st.mean(judges[x['id']]['parse_ok'] for x in xs), 4),
            }
        abort = [x for x in scored if not judges[x['id']]['parse_ok']]
        report = {'n_items': len(items), 'by_base': by_base,
                  'scope': 'confirm 8 seeds x 2 bases x 6 held-out HPQ items (v5_iso main arm) = 96 items',
                  'abstentions': {'n': len(abort), 'score_S_zero_among_abstentions':
                                  sum(x['score_S'] == 0 for x in abort),
                                  'interpretation': 'fail-closed S=0,L=1 on judge parse/reasoning-budget failure; '
                                                    'abstentions concentrate on score_S=0 cases, so exact_match=1.0 '
                                                    'is partly inflated by abstention; parse-ok-only subset is the stricter check'},
                  'interpretation': 'independent semantic judge vs strict score() on the same generations'}
        report['parse_ok_only_sensitivity'] = {}
        for base in ('3B', '0.5B'):
            ok = [x for x in scored if x['base'] == base and judges[x['id']]['parse_ok']]
            if ok:
                report['parse_ok_only_sensitivity'][base] = {
                    'n_parse_ok': len(ok), 'n_total': len([x for x in scored if x['base'] == base]),
                    'score_hidden_S_pct': round(100 * st.mean(x['score_S'] for x in ok), 3),
                    'judge_hidden_S_pct': round(100 * st.mean(judges[x['id']]['S'] for x in ok), 3),
                    'exact_match_S': round(st.mean(judges[x['id']]['S'] == x['score_S'] for x in ok), 4)}
        (RES / 'LLM_VERIFIER_DOWNSTREAM.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
