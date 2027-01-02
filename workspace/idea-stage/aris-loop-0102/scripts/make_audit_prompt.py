#!/usr/bin/env python3
"""Build an ARIS Phase-3 audit prompt from frozen prereg + analysis (no API key)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent


def main():
    prereg = (OUT / 'prereg' / 'PREREG.md').read_text(encoding='utf-8')
    closure = (OUT / 'prereg' / 'CLOSURE_N1.md').read_text(encoding='utf-8')
    analysis = json.loads((OUT / 'reports' / 'LOOP_ANALYSIS.json').read_text(encoding='utf-8'))
    af = analysis['arm_F']
    p = (
        'ARIS adversarial audit — Phase-3 loop (SAME_FAMILY_DIAGNOSTIC ONLY; '
        'cross_family_acceptance_gate=REVIEW_UNAVAILABLE; claim_status=NON_CLAIM).\n\n'
        'Evaluate ONLY: (1) were frozen prereg thresholds kept without relaxation or claim upgrade; '
        '(2) are Arm F statistics, negative controls and the N1 closure reported honestly; '
        '(3) what is the single strongest overclaim to avoid?\n'
        'Give score 0-10 and verdict exactly one of {ready, almost, not ready}.\n\n'
        '=== FROZEN PREREG ===\n' + prereg[:6000] +
        '\n\n=== N1 CLOSURE ===\n' + closure[:2500] +
        '\n\n=== ANALYSIS ===\n' + json.dumps({
            'arm_F': {k: v for k, v in af.items()
                      if k in ('criteria', 'prereg_diagnostic_pass', 'outcome',
                               'lamF0.5_vs_0.0_real', 'shuffled_foil_control', 'sham_control')},
            'frontier3_generalization': analysis['frontier3_generalization'],
            'incomplete_cells': analysis['incomplete_cells'],
            'integrity': analysis['integrity'],
        }, ensure_ascii=False, indent=2)[:12000]
    )
    target = OUT / 'audits' / 'PHASE3_AUDIT_PROMPT.txt'
    target.write_text(p + '\n', encoding='utf-8')
    print(target, len(p))


if __name__ == '__main__':
    main()
