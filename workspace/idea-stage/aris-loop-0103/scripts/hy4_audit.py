#!/usr/bin/env python3
"""Hy4 cross-family adversarial audit caller (ARIS trace format, no API key in artifacts)."""
import argparse
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDITS = HERE.parent / 'audits'
ENV_PATH = Path('/usr/local/workspace/.env')


def load_env():
    vals = {}
    for line in ENV_PATH.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--purpose', required=True)
    ap.add_argument('--prompt-file', required=True)
    ap.add_argument('--out-name', required=True)
    args = ap.parse_args()
    AUDITS.mkdir(exist_ok=True)
    env = load_env()
    prompt = Path(args.prompt_file).read_text(encoding='utf-8')
    body = json.dumps({
        'model': env['LLM_MODEL'],
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': 8192,
        'temperature': 0,
    }, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(env['LLM_BASE_URL'], data=body, headers={
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + env['LLM_API_KEY'],
    }, method='POST')
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    msg = data['choices'][0]['message']
    out = msg.get('content') or ''
    if not out.strip():
        out = '[EMPTY_CONTENT] reasoning=' + (msg.get('reasoning_content') or '')[:500]
    (AUDITS / f'{args.out_name}.request.json').write_text(
        json.dumps({'purpose': args.purpose, 'model': env['LLM_MODEL'],
                    'timestamp': datetime.now(timezone.utc).isoformat(),
                    'prompt': prompt}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (AUDITS / f'{args.out_name}.response.md').write_text(out + '\n', encoding='utf-8')
    m = re.search(r'(?:score|评分)[^\n]{0,20}?(\d{1,2})\s*/\s*10', out, re.I)
    v = re.search(r'(ready|almost|not ready)', out, re.I)
    meta = {'purpose': args.purpose, 'timestamp': datetime.now(timezone.utc).isoformat(),
            'status': 'ok', 'model': data.get('model'), 'model_family': 'hunyuan',
            'reviewer_role': 'SAME_FAMILY_DIAGNOSTIC',
            'cross_family_acceptance_gate': 'REVIEW_UNAVAILABLE',
            'self_approval': False, 'claim_status': 'NON_CLAIM',
            'executor': 'claude-code', 'executor_model': 'deepseek-v4.1-flash',
            'executor_family': 'deepseek', 'family_relation': 'different',
            'parsed_score': int(m.group(1)) if m else None,
            'parsed_verdict': v.group(1).lower() if v else None,
            'note': 'hy4/hunyuan used ONLY for same-family diagnosis per user instruction; '
                    'not an acceptance gate, no claim upgrade'}
    (AUDITS / f'{args.out_name}.meta.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print('--- verdict tail ---')
    print(out[-1500:])


if __name__ == '__main__':
    main()
