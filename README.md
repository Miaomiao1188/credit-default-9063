# Predicting Credit Card Default Using Machine Learning

ECE 9063/9603 Data Analytics Foundations, Fall 2026 — final project.

Predict whether a credit card client defaults next month (UCI *Default of Credit Card
Clients*, 30,000 clients, ~22% defaults), compare models and imbalance strategies,
and check fairness across sex, education and age groups.

## Setup

Python 3.12. The exact library versions used for the reported results are pinned:

```bash
pip install -r requirements.txt
```

Data: the UCI file `default of credit card clients.xls` is committed in `data/raw/`,
so a fresh clone already has it (source: <https://doi.org/10.24432/C55S3H>).

To reproduce all results from a fresh clone, run from the repository root:

```bash
python -m src.train
python -m src.evaluate
python -m src.learning_curve
python -m src.fairness
```

(On Windows, `py -m ...` if `python` is not on the PATH.) The split file is already
committed; `python -m src.make_split` is only needed to recreate it.

## Project layout

```
data/raw/                 original UCI file
data/splits/              split.csv - shared train/test split and CV folds (committed)
credit_preprocessing.py   cleaning, feature engineering, outlier clipping,
                          data audit and fairness analysis                (A)
src/config.py             shared settings (seed, split sizes, metric, age groups, ...)
src/data.py               load data, apply the saved split, CV folds, age groups
src/make_split.py         creates split.csv (already run - do not re-run without --force)
src/preprocess.py         interface: imports build_features, OutlierClipper,
                          CATEGORICAL_COLS from credit_preprocessing.py     (A)
src/fairness.py           fairness analysis of the saved test predictions (A)
src/modeling.py           pipelines, search spaces, metrics               (B)
src/train.py              tuning, thresholds, final fit for 6 experiments (B)
src/evaluate.py           test-set evaluation, figures, hand-off file     (B)
src/learning_curve.py     performance vs. training-set size               (B)
src/plotting.py           shared figure style                             (B)
notebooks/                personal scratch notebooks (one per person)
results/                  figures/, tables/, predictions/, fairness/
```

Not committed (re-created by the commands above): `results/models/` (fitted pipelines),
`results/oof/` (out-of-fold probabilities), `results/quick_test/`.

## Running the models (B)

```bash
python -m src.train --quick       # smoke test (~1-2 min), writes to results/quick_test/
python -m src.evaluate --quick

python -m src.train               # full run: 6 experiments x 20 candidates x 5 folds
python -m src.evaluate            # test metrics, figures, results/predictions/test_predictions.csv
python -m src.learning_curve      # learning curve of the selected model
```

`python -m src.train --only xgboost` re-runs selected models and keeps the others' results.

Main outputs:

| File | Content |
|---|---|
| `results/tables/cv_summary.csv` | CV PR-AUC, OOF metrics, threshold, best parameters per experiment |
| `results/tables/param_search.csv` | search range and selected value of every hyperparameter |
| `results/tables/test_metrics.csv` | test ROC-AUC, PR-AUC, precision, recall, F1 (and F1 at 0.5) |
| `results/tables/learning_curve.csv` | PR-AUC vs. number of training samples |
| `results/tables/environment.txt` | Python and library versions |
| `results/predictions/test_predictions.csv` | hand-off to A (selected model) |
| `results/figures/*.png` | ROC/PR curves, tuning, threshold, feature importance, learning curve |

The selected model is the experiment with the highest mean CV PR-AUC; the test set is
only used in `evaluate.py`, after all choices are fixed.

Run scripts from the repository root as modules, e.g. `python -m src.make_split`.

## Agreed settings

All of these live in `src/config.py`.

| Item | Value |
|---|---|
| Random seed | 42 |
| Split | stratified 80/20 by original `ID`, saved in `data/splits/split.csv` |
| CV | stratified 5-fold on the training set; fold of each ID saved in `split.csv` |
| Models | Logistic Regression, Random Forest, XGBoost |
| Imbalance | class weighting vs. SMOTENC (SMOTENC only inside each CV training fold) |
| Experiments | 3 models × 2 imbalance methods = 6 |
| Primary metric | PR-AUC as average precision (`average_precision_score`) |
| Other metrics | ROC-AUC, precision, recall, F1 |
| Threshold | chosen on out-of-fold CV predictions (max F1); test set used once at the end |
| Age groups | <30, 30–39, 40–49, 50+ |
| Fairness | TPR and FPR across sex, education, age group (equal opportunity) |

`split.csv` columns: `ID`, `set` (`train`/`test`), `fold` (0–4 for train, −1 for test).

## Interface between preprocessing (A) and training (B)

`src/preprocess.py` provides (implemented in `credit_preprocessing.py`):

1. `build_features(df)` — row-wise steps that learn nothing from the data
   (engineered features: utilization, payment ratio, months late, bill trend).
   Keeps all rows, the `ID` column and the target.
2. `OutlierClipper` — 1%/99% quantile clipping of continuous features; fit inside
   each CV fold.
3. `CATEGORICAL_COLS` — integer-coded categorical columns (no one-hot) for SMOTENC.

Training pipeline per experiment (every step is fit on the training part of each fold only):

```
OutlierClipper -> median imputation -> [SMOTENC] -> [one-hot + scaling, LR only] -> classifier
```

Median imputation fills `payment_ratio_i`, which is undefined (NaN) when the bill is
<= 0; the `payment_ratio_undefined_i` flags keep that information.

B hands A `results/predictions/test_predictions.csv` with columns
`ID, model, threshold, y_true, y_prob, y_pred, SEX, EDUCATION, AGE`.

## Working together

- `git pull` before you start, commit and push when you finish.
- Edit your own files; tell the other person before changing `config.py`, `data.py`
  or `split.csv`.
- Use your own notebook (e.g. `notebooks/a_preprocessing.ipynb`,
  `notebooks/b_models.ipynb`).

## A: fairness analysis after B's results are available

Run from the repository root after pulling `results/predictions/test_predictions.csv`:

```bash
python -m src.fairness
```

This command only analyses saved predictions. It does not fit models, change features,
choose thresholds or generate a new split. It checks the prediction IDs, true labels
and original demographics against the raw data and shared split before writing:

- `results/fairness/group_metrics.csv`: group sizes, positive/negative counts, confusion
  counts, TPR/FPR and their 95% Wilson intervals.
- `results/fairness/group_gaps.csv`: maximum minus minimum TPR/FPR by attribute.
- `results/fairness/fairness_*.png`: rate plots labelled with group sizes.

Age groups reuse `src.data.age_group`: <30, 30-39, 40-49 and 50+.
Education codes 0/4/5/6 are pooled as `other/unknown` **for fairness reporting only**;
the original training features and preprocessing remain unchanged. Record this pooling
decision in the report, because it was chosen after inspecting held-out group sizes.
The combined group can still have few defaults: inspect the positive/negative counts
and the `small_denominator` flag, not just total group size. A zero denominator produces
an undefined rate, not a rate of zero.

Equal opportunity concerns TPR differences; FPR differences are reported separately.
Observed differences and the intervals do not establish causal discrimination or
guarantee fairness. Wilson intervals do not capture uncertainty from model training.
