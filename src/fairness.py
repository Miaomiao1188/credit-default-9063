"""Analyse the frozen test predictions without fitting any model.

Run from the repository root: python -m src.fairness
"""
import argparse
from pathlib import Path

import pandas as pd

from credit_preprocessing import evaluate_predictions
from src import config
from src.data import load_raw
from src.plotting import apply_style


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path,
                        default=config.PRED_DIR / 'test_predictions.csv')
    parser.add_argument('--output', type=Path,
                        default=config.RESULTS_DIR / 'fairness')
    args = parser.parse_args()
    if not args.predictions.is_file():
        parser.error(f'Prediction file not found: {args.predictions}. '
                     'Pull B\'s completed evaluation results before running fairness analysis.')

    predictions = pd.read_csv(args.predictions)
    raw = load_raw()
    apply_style()
    fair, gaps = evaluate_predictions(
        predictions, raw, split_path=config.SPLIT_FILE, output=args.output)

    print('\nHeld-out group rates (one frozen threshold per model):')
    print(fair[['model', 'threshold', 'attribute', 'group', 'n', 'positive_n',
                'negative_n', 'TPR', 'FPR', 'small_denominator']].to_string(index=False))
    print('\nMax-minus-min group gaps:')
    print(gaps.rename(columns={'TPR': 'TPR_gap', 'FPR': 'FPR_gap'}).to_string())
    print(f'\nSaved group_metrics.csv, group_gaps.csv and fairness_*.png to {args.output}')
    print('Age: <30, 30-39, 40-49, 50+ (src.data.age_group).')
    print('Education 0/4/5/6 are pooled as other/unknown for reporting only.')
    print('TPR gaps describe equal-opportunity differences; FPR is also reported.')
    print('Groups with fewer than 30 positives or negatives have small_denominator=True.')
    print('95% Wilson intervals describe group-rate uncertainty, not training uncertainty.')


if __name__ == '__main__':
    main()
