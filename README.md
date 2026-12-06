# Predicting Credit Card Default Using Machine Learning

ECE 9063/9603 Data Analytics Foundations, Fall 2026 — final project.

Predict whether a credit card client defaults next month (UCI *Default of Credit Card
Clients*, 30,000 clients, ~22% defaults), compare models and imbalance strategies,
and check fairness across sex, education and age groups.

## Setup

```bash
pip install -r requirements.txt
```

Data: download from <https://doi.org/10.24432/C55S3H> and put
`default of credit card clients.xls` in `data/raw/` (the file is committed, so a
fresh clone already has it).

## Project layout

```
data/raw/            original UCI file
data/splits/         split.csv - shared train/test split and CV folds (committed)
src/config.py        shared settings (seed, split sizes, metric, age groups, ...)
src/data.py          load data, apply the saved split, CV folds, age groups
src/make_split.py    creates split.csv (already run - do not re-run without --force)
src/preprocess.py    cleaning + feature engineering                  (A)
src/fairness.py      fairness analysis                               (A)
src/train.py         pipelines, tuning, thresholds for 6 experiments (B)
src/evaluate.py      test-set evaluation, figures, tables            (B)
notebooks/           personal scratch notebooks (one per person)
results/             figures/, tables/, predictions/
```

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

`src/preprocess.py` provides:

1. `build_features(df)` — steps that learn nothing from the data (category clean-up,
   engineered features). Keeps all rows, the `ID` column and the target.
2. `OutlierClipper` — sklearn transformer for steps that learn from data; it is fit
   inside each CV fold.
3. `CATEGORICAL_COLS` — integer-coded categorical columns (no one-hot) for SMOTENC.

Scaling and one-hot encoding are added in B's pipeline after SMOTENC.

B hands A `results/predictions/test_predictions.csv` with columns
`ID, model, threshold, y_true, y_prob, y_pred, SEX, EDUCATION, AGE`.

## Working together

- `git pull` before you start, commit and push when you finish.
- Edit your own files; tell the other person before changing `config.py`, `data.py`
  or `split.csv`.
- Use your own notebook (e.g. `notebooks/a_preprocessing.ipynb`,
  `notebooks/b_models.ipynb`).
