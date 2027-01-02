#!/usr/bin/env python3
"""Build an ARIS Phase-4 audit prompt from frozen prereg + analysis (no API key)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent


def main():
    prereg = (OUT / 'prereg' / 'PREREG.md').read_text(encoding='utf-8')
    analysis = json.loads((OUT / 'reports' / 'LOOP_ANALYSIS.json').read_text(encoding='utf-8'))
    p = (
        'ARIS adversarial audit — Phase-4 loop (SAME_FAMILY_DIAGNOSTIC ONLY; '
        'cross_family_acceptance_gate=REVIEW_UNAVAILABLE; claim_status=NON_CLAIM).\n\n'
        'Evaluate ONLY: (1) were frozen prereg thresholds kept without relaxation or claim upgrade; '
        '(2) are Arm G / Arm H statistics, negative controls and the disclosed post-hoc origin of the '
        'Arm G endpoint reported honestly; (3) what is the single strongest overclaim to avoid?\n'
        'Give score 0-10 and verdict exactly one of {ready, almost, not ready}.\n\n'
        '=== FROZEN PREREG ===\n' + prereg[:6000] +
        '\n\n=== ANALYSIS ===\n' + json.dumps({
            'arm_G': analysis.get('arm_G'),
            'arm_H': analysis.get('arm_H'),
            'incomplete_cells': analysis.get('incomplete_cells'),
            'integrity': analysis.get('integrity'),
        }, ensure_ascii=False, indent=2)[:12000]
    )
    target = OUT / 'audits' / 'PHASE4_AUDIT_PROMPT.txt'
    target.write_text(p + '\n', encoding='utf-8')
    print(target, len(p))


if __name__ == '__main__':
    main()
