#!/usr/bin/env python3
"""Overnight ARIS experiment + Hy4 audit automatic loop, pinned to GPU0.

Each round:
  1. Run GPU block-2 experiment wave on CUDA_VISIBLE_DEVICES=0 (never GPU1).
  2. Aggregate with score_lm.py.
  3. Call Hy4 reviewer (from /usr/local/workspace/.env, family hunyuan) with
     verbatim artifacts; save trace via save_trace.sh; decide via review_gate.py.
  4. Append to audit/AUTO_REVIEW.md and update audit/REVIEW_STATE.json.
Stops on policy-approved positive verdict or MAX_ROUNDS / deadline.

All artifacts stay under /jizhicfs/chenyliao/runs/asu-benchmark-1228/.
"""
import datetime
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get('RUN_ROOT', '/jizhicfs/chenyliao/runs/asu-benchmark-1228'))
CODE = ROOT / 'code'
RESULTS = ROOT / 'results'
LOGS = ROOT / 'logs'
AUDIT = ROOT / 'audit'
TRACE_HELPER = '/usr/local/workspace/Agent-utils/tools/save_trace.sh'
GATE = '/usr/local/workspace/Agent-utils/tools/review_gate.py'
BENCH = Path('/usr/local/workspace/tracks/llm-unlearning/ASU-unlearning-benchmark/workspace/idea-stage/candidates-1228')
MAX_ROUNDS = int(os.environ.get('MAX_ROUNDS', '4'))
DEADLINE_HOURS = float(os.environ.get('DEADLINE_HOURS', '7.0'))
BLOCKS = int(os.environ.get('BLOCKS', '6'))
SEEDS_PER_ROUND = int(os.environ.get('SEEDS_PER_ROUND', '3'))
ALL_SEEDS = [17, 23, 41, 59, 83, 101, 107, 109, 127]
EXECUTOR_MODEL = 'deepseek-v4.1-flash'
EXECUTOR_FAMILY = 'deepseek'
REVIEWER_MODEL = 'hy4'
REVIEWER_FAMILY = 'hunyuan'


def sh(cmd, env=None, log=None):
    e = os.environ.copy()
    if env:
        e.update(env)
    p = subprocess.run(cmd, env=e, capture_output=True, text=True)
    if log:
        Path(log).write_text((p.stdout or '') + (p.stderr or ''), encoding='utf-8')
    return p


def run_experiment(round_no, seeds):
    tag = f'r{round_no}'
    cmd = [sys.executable, str(CODE / 'lm_block2.py'),
           '--seeds', ','.join(map(str, seeds)), '--blocks', str(BLOCKS),
           '--init-steps', '120', '--edit-steps', '80',
           '--init-lr', '2e-4', '--edit-lr', '1e-4', '--tag', tag]
    env = {'CUDA_VISIBLE_DEVICES': '0', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
           'PYTHONUNBUFFERED': '1', 'PYTHONFAULTHANDLER': '1'}
    log = LOGS / f'exp_{tag}.log'
    print(f'[R{round_no}] GPU0 seeds={seeds} -> {log}', flush=True)
    p = sh(cmd, env=env, log=log)
    if p.returncode != 0:
        raise RuntimeError(f'exp round {round_no} failed ({p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}')
    return RESULTS / f'lm_block2_{tag}.jsonl'


def aggregate(out_file):
    p = sh([sys.executable, str(CODE / 'score_lm.py'), str(out_file)])
    text = (p.stdout or '') + (p.stderr or '')
    (AUDIT / 'AGGREGATE_LATEST.txt').write_text(text, encoding='utf-8')
    return text


def hy4_audit(round_no, agg_text, out_file):
    seed = random.Random(1228 + round_no).getrandbits(32)
    run_tag = f'run_{datetime.datetime.utcnow():%Y%m%d}_{seed:08x}'
    prompt = f"""[Round {round_no}/4 of ARIS overnight experiment review loop]

Review this small-LM unlearning experiment directly from its verbatim raw
artifacts (no executor summary). Judge whether the claims and measurements are
supported by the code and raw rows.

=== Raw experiment rows ({out_file.name}, verbatim first 8 of {sum(1 for _ in out_file.open())} lines) ===
""" + '\n'.join(out_file.read_text().splitlines()[:8]) + f"""

=== Verbatim aggregate (code/score_lm.py) ===
{agg_text}

=== Method / code under review (verbatim) ===
""" + (CODE / 'lm_block2.py').read_text() + """

=== Scoring code (verbatim) ===
""" + (CODE / 'score_lm.py').read_text() + """

=== Exact run command for this round ===
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 python3 code/lm_block2.py \
  --seeds <round seeds> --blocks {BLOCKS} --init-steps 120 --edit-steps 80 \
  --init-lr 2e-4 --edit-lr 1e-4 --tag r{round_no}

=== Pre-registered protocol (candidates-1228 EXPERIMENT_PLAN.md block 2, verbatim) ===
""" + (BENCH / 'refine-logs' / 'EXPERIMENT_PLAN.md').read_text() + """

=== Your task ===
Act as a senior ML reviewer (NeurIPS/ICML level). Be adversarial. Verify the
numbers against the raw rows and code. Note this is a program-world diagnostic
on a 0.5B causal LM with LoRA, not a full TOFU/LM benchmark claim.
1. Score this work 1-10 for a top venue.
2. List remaining critical weaknesses (ranked by severity).
3. For each weakness, specify the MINIMUM fix (experiment, analysis, or reframing).
4. State clearly: is this READY for submission? Yes/No/Almost.

Be concise (under 500 words). End with exactly one line "Score: X/10" and one
line "Verdict: ready | almost | not ready". Do not emit tool calls or XML.

=== SCOPE LIMITS ===
RESEARCH-WORKFLOW tool, cooperating operator; no hash/digest schemes; no
speculative machinery; no corner-case obsession; do not over-mechanize judgement;
say plainly what is correct; do not manufacture findings.
"""
    pf = AUDIT / f'R{round_no}_PROMPT.txt'
    rf = AUDIT / f'R{round_no}_RAW.md'
    pf.write_text(prompt, encoding='utf-8')
    p = sh([sys.executable, str(CODE / 'hy4_review.py'), '--prompt', str(pf), '--out', str(rf), '--max-tokens', '32768'])
    meta = json.loads(p.stdout.strip().splitlines()[-1])
    scores = meta.get('scores', [])
    verdicts = meta.get('verdicts', [])
    if not scores or not verdicts or meta.get('reported_model') != 'hy4':
        raise RuntimeError(f'Hy4 audit invalid in round {round_no}: {meta}')
    score = float(scores[0])
    verdict = ' '.join(verdicts[0].lower().split())
    assert verdict in ('ready', 'almost', 'not ready'), f'bad verdict: {verdict}'
    # durability trace
    sh(['bash', TRACE_HELPER, '--skill', 'auto-review-loop', '--purpose', f'overnight-round-{round_no}',
        '--backend', 'llm-chat', '--model', REVIEWER_MODEL,
        '--reported-reviewer-model', REVIEWER_MODEL, '--reviewer-family', REVIEWER_FAMILY,
        '--executor-model', EXECUTOR_MODEL, '--executor-family', EXECUTOR_FAMILY,
        '--status', 'ok', '--review-completed', '--review-scope-complete',
        '--verdict', verdict, '--prompt-file', str(pf), '--response-file', str(rf)])
    # gate decision
    g = sh([sys.executable, GATE, '--round-backend', 'llm-chat', '--score', str(score),
            '--verdict', verdict, '--executor-model', EXECUTOR_MODEL, '--reviewer-model', REVIEWER_MODEL])
    decision = json.loads(g.stdout.strip())
    return score, verdict, decision, rf


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Pin CUDA_VISIBLE_DEVICES=0'
    t_start = time.time()
    run_tag = 'run_' + datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    state = {'run_id': run_tag, 'status': 'in_progress', 'round': 0,
             'reviewer_backend': 'llm-chat', 'reviewer_model': REVIEWER_MODEL,
             'reviewer_family': REVIEWER_FAMILY, 'executor_model': EXECUTOR_MODEL,
             'executor_family': EXECUTOR_FAMILY, 'rounds': []}
    log_md = AUDIT / 'AUTO_REVIEW.md'
    log_md.write_text(f'# Overnight ARIS loop — {run_tag}\n\n'
                      f'GPU0 only (CUDA_VISIBLE_DEVICES=0); reviewer hy4/{REVIEWER_FAMILY}; '
                      f'declared executor {EXECUTOR_MODEL}/{EXECUTOR_FAMILY}; '
                      f'MAX_ROUNDS={MAX_ROUNDS}; deadline={DEADLINE_HOURS}h\n\n', encoding='utf-8')

    for r in range(1, MAX_ROUNDS + 1):
        if (time.time() - t_start) / 3600 > DEADLINE_HOURS:
            print('[deadline] stopping', flush=True)
            state['status'] = 'completed'; state['stop_reason'] = 'deadline'
            break
        seeds = ALL_SEEDS[(r - 1) * SEEDS_PER_ROUND: r * SEEDS_PER_ROUND]
        if len(seeds) < 3:
            # Pre-reg requires >=3 seeds for process check; stop cleanly instead of
            # launching an empty/under-powered wave.
            print(f'[R{r}] only {len(seeds)} seeds left (<3); stopping cleanly', flush=True)
            state['status'] = 'completed'; state['stop_reason'] = 'insufficient seeds for next wave'
            (AUDIT / 'REVIEW_STATE.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            break
        out = run_experiment(r, seeds)
        agg = aggregate(out)
        score, verdict, decision, rf = hy4_audit(r, agg, out)
        print(f'[R{r}] score={score}/10 verdict={verdict} decision={decision["decision"]}', flush=True)
        state['round'] = r
        state['last_score'] = score
        state['last_verdict'] = verdict
        state['rounds'].append({'round': r, 'seeds': seeds, 'score': score,
                                'verdict': verdict, 'decision': decision['decision'],
                                'raw': str(rf), 'reason': decision['reason']})
        (AUDIT / 'REVIEW_STATE.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        with log_md.open('a') as f:
            f.write(f'## Round {r} ({datetime.datetime.utcnow():%Y-%m-%dT%H:%MZ})\n\n'
                    f'- Seeds: {seeds}; rows: {out.name}\n'
                    f'- Score: {score}/10; Verdict: {verdict}; Gate: {decision["decision"]} ({decision["reason"]})\n'
                    f'- Raw response: `{rf.name}`\n\n'
                    f'### Aggregate\n\n```\n{agg.strip()}\n```\n\n'
                    f'### Reviewer raw\n\n{rf.read_text().strip()}\n\n')
        if decision['decision'] == 'stop':
            state['status'] = 'completed'; state['stop_reason'] = 'positive verdict'
            (AUDIT / 'REVIEW_STATE.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            print('[stop] policy-approved positive verdict', flush=True)
            break
        if decision['decision'] == 'review_unavailable':
            state['status'] = 'completed'; state['stop_reason'] = 'review_unavailable'
            (AUDIT / 'REVIEW_STATE.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            print('[stop] review_unavailable', flush=True)
            break
    else:
        state['status'] = 'completed'; state['stop_reason'] = 'MAX_ROUNDS'
        (AUDIT / 'REVIEW_STATE.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('LOOP DONE', json.dumps(state, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
