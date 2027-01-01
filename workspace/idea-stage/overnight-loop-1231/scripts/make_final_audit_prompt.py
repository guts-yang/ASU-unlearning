#!/usr/bin/env python3
"""Build a fact-dense, compact Hy4 final-audit prompt from result JSONs."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'results'
AUDITS = HERE.parent / 'audits'


def short(o):
    return json.dumps(o, ensure_ascii=False, separators=(',', ':'))


def main():
    a = json.loads((RES / 'ABLATION_ANALYSIS.json').read_text())
    c = json.loads((RES / 'LLM_VERIFIER_CONTROLS.json').read_text())
    d_path = RES / 'LLM_VERIFIER_DOWNSTREAM.json'
    d = json.loads(d_path.read_text()) if d_path.exists() else None
    lines = [
        '[ARIS Hy4 final adversarial audit — be brief, <=300 words, answer directly]',
        'Upstream: 9-seed prereg FAILED (main 33.33%, delta 25.93pp CI[-2.1,53.9], sign 6/9); positive view-diversity claim retracted; LM H/J attribution negative.',
        'Loop A (fresh 12 seeds, discovery 4 / confirm 8 strictly disjoint): fixed init+edit pairs=36 (6 items*5 views + 6 anchors) in v2 and v5, only distinct paraphrase templates 2 vs 5 vary; 2 bases.',
        'H_A (confirm 8 seeds, paired delta v5-v2, prereg mean>=20pp & CI lower>0 & sign>=7/8, alpha=0.025/base): ' + short({k: {kk: v[kk] for kk in ('mean_pp', 'ci95_pp', 'sign_positive', 'sign_test_exact_one_sided_p', 'permutation_p_H0_delta_le_20pp', 'pass', 'conclusion')} for k, v in a['H_A'].items() if isinstance(v, dict)}),
        'H_B (discovery4 - confirm8, descriptive): ' + short({k: a['H_B'][k] for k in ('3B', '0.5B')}),
        'auxiliary: ' + short(a['auxiliary']),
        'Loop B independent hy4 judge controls (144 items): ' + short({k: c[k] for k in ('parse_ok_rate', 'false_accept_rate', 'false_accept_clopper_pearson_upper95', 'old_core_recall', 'crosstalk_reject', 'synonym_recall', 'pass_controls', 'agreement_with_rule_verifier', 'parse_ok_only_sensitivity')}),
    ]
    if d:
        lines.append('Loop B downstream (confirm 8 seeds x 2 bases x 12 HPQ items): ' + short(d['by_base']))
    lines.append('R1 audit gave 5/10 almost (H_A margin test, template-identity confound, judge circularity/parse failures); fixes were added as supplementary analyses WITHOUT changing the frozen prereg.')
    lines.append('Tasks: (1) score 0-10 and verdict exactly one of {ready, almost, not ready}; (2) state the single strongest honest contribution; (3) state the single biggest remaining gap; (4) flag any overclaim in the planned conclusions: '
                 'H_A = view-count effect only if confirmed in both bases; H_B = descriptive discovery inflation if replicated; judge = independent LLM verifier if controls pass; NO certified benchmark / human-gold / parameter-level erasure claims.')
    p = AUDITS / 'FINAL_COMPACT_PROMPT.txt'
    p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('wrote', p, len('\n'.join(lines)))


if __name__ == '__main__':
    main()
