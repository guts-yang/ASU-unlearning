#!/usr/bin/env python3
"""Build an ARIS audit prompt from frozen prereg + phase-2 analysis (no API key)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent


def main():
    proto = (OUT / 'prereg' / 'LOOP_PROTOCOL.md').read_text(encoding='utf-8')
    prereg = (OUT / 'prereg' / 'PREREG.md').read_text(encoding='utf-8')
    analysis = json.loads((OUT / 'reports' / 'LOOP_ANALYSIS.json').read_text(encoding='utf-8'))
    p = (
        'ARIS adversarial audit — Phase-2 loop (SAME_FAMILY_DIAGNOSTIC ONLY; '
        'cross_family_acceptance_gate=REVIEW_UNAVAILABLE; claim_status=NON_CLAIM).\n\n'
        'Evaluate ONLY: (1) were frozen prereg thresholds kept without relaxation or claim upgrade; '
        '(2) are Arm D / Arm U statistics and negative controls reported honestly; '
        '(3) what is the single strongest overclaim to avoid?\n'
        'Give score 0-10 and verdict exactly one of {ready, almost, not ready}.\n\n'
        '=== FROZEN PREREG ===\n' + prereg[:6000] +
        '\n\n=== PROTOCOL (excerpt) ===\n' + proto[:3000] +
        '\n\n=== ANALYSIS ===\n' + json.dumps({
            'arm_D': {k: v for k, v in analysis['arm_D'].items()
                      if k in ('D1_pass', 'D2_pass', 'D3_lookup_gap_separated', 'outcome',
                               'D1_frontier2_8seed_delta', 'D2_pooled_24seed_delta',
                               'D3_frontier2_lookup_control')},
            'arm_U': {k: v for k, v in analysis['arm_U'].items()
                      if k in ('criteria', 'prereg_diagnostic_pass', 'outcome',
                               'lam0.5_vs_0.0_real', 'shuffled_contract_control', 'sham_control')},
            'incomplete_cells': analysis['incomplete_cells'],
            'integrity': analysis['integrity'],
        }, ensure_ascii=False, indent=2)[:12000]
    )
    target = OUT / 'audits' / 'PHASE2_AUDIT_PROMPT.txt'
    target.write_text(p + '\n', encoding='utf-8')
    print(target, len(p))


if __name__ == '__main__':
    main()
