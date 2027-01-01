#!/usr/bin/env python3
"""Fill CD_FINAL_PROMPT.txt __CB__ with Loop C counterbalance numbers."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUD = HERE.parent / 'audits'
RES = HERE.parent / 'results'


def main():
    cb = json.loads((RES / 'COUNTERBALANCE_ANALYSIS.json').read_text())
    brief = {
        'V5_mean_pct': cb['V5_mean_pct'], 'verdict': cb['prereg_verdict'],
        'subset_mean_distribution': cb['subset_mean_distribution'],
        'best_subset': cb['best_subset'], 'worst_subset': cb['worst_subset'],
        'V5_minus_best_subset_pp': cb['V5_minus_best_subset_pp'],
        'V5_minus_mean_of_subsets_pp': cb['V5_minus_mean_of_subsets_pp'],
        'n_subsets_below_V5': cb['n_subsets_below_V5'],
        'by_subset_mean_pct': {k: v['mean_pct'] for k, v in cb['subsets'].items()},
    }
    p = AUD / 'CD_FINAL_PROMPT.txt'
    s = p.read_text().replace('__CB__', json.dumps(brief, ensure_ascii=False, indent=2))
    (AUD / 'CD_FINAL_FILLED_PROMPT.txt').write_text(s)
    print('wrote CD_FINAL_FILLED_PROMPT.txt')


if __name__ == '__main__':
    main()
