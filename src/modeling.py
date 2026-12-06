"""Model pipelines, search spaces and metrics (owned by B).

Pipeline per experiment (fit separately inside every CV fold):

    OutlierClipper (A) -> median imputer -> [SMOTENC] -> [one-hot + scaling, LR only] -> classifier

So SMOTENC and every step that learns from data only ever see the training part
of a fold - the validation part and the test set are never resampled.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src import config
from src.data import cv_folds, get_train_test, load_raw
from src.preprocess import CATEGORICAL_COLS, OutlierClipper, build_features

# No global set_config(transform_output="pandas"): SMOTENC uses a sparse one-hot encoder
# internally, which breaks under pandas output. DataFrames still flow through the steps
# that need column names (SafeClipper returns one, SMOTENC keeps the input type).

RS = config.RANDOM_STATE
NOT_FEATURES = [config.ID_COL, config.TARGET, "fold"]

# ---------------------------------------------------------------- search settings
N_ITER = 20   # random-search candidates per experiment (LR has only 6, so it tries all)

PARAM_SPACES = {
    "logreg": {
        "clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
    },
    "random_forest": {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [5, 10, 15, 20, None],
        "clf__min_samples_leaf": [1, 5, 10, 20, 50],
        "clf__max_features": ["sqrt", 0.3, 0.5],
    },
    "xgboost": {
        "clf__n_estimators": [100, 200, 300, 500],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "clf__max_depth": [3, 4, 5, 6],
        "clf__min_child_weight": [1, 5, 10],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
    },
}

# --quick: tiny forests so a smoke test finishes in a few minutes
QUICK_OVERRIDES = {
    "random_forest": {"clf__n_estimators": [50]},
    "xgboost": {"clf__n_estimators": [50]},
}

EXPERIMENTS = [(m, i) for m in config.MODELS for i in config.IMBALANCE_METHODS]


def experiment_name(model: str, imbalance: str) -> str:
    return f"{model}__{imbalance}"


def param_space(model: str, quick: bool = False) -> dict:
    space = dict(PARAM_SPACES[model])
    if quick:
        space.update(QUICK_OVERRIDES.get(model, {}))
    return space


# ---------------------------------------------------------------- data
@dataclass
class Dataset:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    train_ids: pd.Series
    test_ids: pd.Series
    folds: list
    feature_cols: list
    cat_cols: list
    test_meta: pd.DataFrame   # ID + raw SEX / EDUCATION / AGE for the hand-off file


def load_dataset() -> Dataset:
    """Raw data -> A's build_features -> shared split -> X / y."""
    raw = load_raw()
    df = build_features(raw)
    if len(df) != len(raw) or config.ID_COL not in df.columns:
        raise ValueError("build_features must keep every row and the ID column")

    train, test = get_train_test(df)
    feature_cols = [c for c in train.columns if c not in NOT_FEATURES]
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]

    test_meta = test[[config.ID_COL]].merge(
        raw[[config.ID_COL, "SEX", "EDUCATION", "AGE"]], on=config.ID_COL, how="left")

    return Dataset(
        X_train=train[feature_cols],
        y_train=train[config.TARGET].astype(int),
        X_test=test[feature_cols],
        y_test=test[config.TARGET].astype(int),
        train_ids=train[config.ID_COL],
        test_ids=test[config.ID_COL],
        folds=cv_folds(train),
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        test_meta=test_meta,
    )


# ---------------------------------------------------------------- pipeline
class SafeClipper(BaseEstimator, TransformerMixin):
    """Runs A's OutlierClipper and guarantees a DataFrame with the same columns comes out."""

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        self.clipper_ = OutlierClipper().fit(X, y)
        return self

    def transform(self, X):
        Xt = self.clipper_.transform(X)
        if not isinstance(Xt, pd.DataFrame):
            Xt = pd.DataFrame(np.asarray(Xt), columns=self.columns_, index=X.index)
        return Xt


def make_classifier(model: str, imbalance: str, y_train: pd.Series):
    weighted = imbalance == "class_weight"
    if model == "logreg":
        return LogisticRegression(max_iter=5000,
                                  class_weight="balanced" if weighted else None)
    if model == "random_forest":
        return RandomForestClassifier(class_weight="balanced" if weighted else None,
                                      n_jobs=1, random_state=RS)
    if model == "xgboost":
        # class weighting for XGBoost = weight of the positive class (#neg / #pos)
        spw = float((y_train == 0).sum() / (y_train == 1).sum()) if weighted else 1.0
        return XGBClassifier(objective="binary:logistic", eval_metric="aucpr",
                             tree_method="hist", scale_pos_weight=spw,
                             n_jobs=1, random_state=RS)
    raise ValueError(f"unknown model: {model}")


def make_imputer():
    """Median imputation, fit per fold. A's payment_ratio_i is NaN when the bill is <= 0;
    the payment_ratio_undefined_i flags keep that information. SMOTENC and LR need no NaNs."""
    return SimpleImputer(strategy="median", keep_empty_features=True).set_output(
        transform="pandas")


def build_pipeline(model: str, imbalance: str, ds: Dataset) -> Pipeline:
    steps = [("clip", SafeClipper()), ("impute", make_imputer())]

    if imbalance == "smotenc":
        if ds.cat_cols:
            cat_idx = [ds.feature_cols.index(c) for c in ds.cat_cols]
            steps.append(("smote", SMOTENC(categorical_features=cat_idx, random_state=RS)))
        else:  # no categorical columns left -> plain SMOTE
            steps.append(("smote", SMOTE(random_state=RS)))

    if model == "logreg":  # trees need neither one-hot nor scaling
        num_cols = [c for c in ds.feature_cols if c not in ds.cat_cols]
        steps.append(("encode", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ds.cat_cols),
            ("num", StandardScaler(), num_cols),
        ])))

    steps.append(("clf", make_classifier(model, imbalance, ds.y_train)))
    return Pipeline(steps)


# ---------------------------------------------------------------- metrics
def best_f1_threshold(y_true, y_prob) -> float:
    """Threshold that maximises F1; predict default when probability >= threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def classification_metrics(y_true, y_prob, threshold: float) -> dict:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc_ap": average_precision_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


# ---------------------------------------------------------------- error log
def run_logged(main):
    """Run a script's main(); on failure also save the full traceback to results/last_error.txt."""
    try:
        main()
    except Exception:
        import traceback
        path = config.RESULTS_DIR / "last_error.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"\nFull error saved to {path}")
        raise


# ---------------------------------------------------------------- output folders
def out_dirs(quick: bool = False) -> dict:
    base = config.RESULTS_DIR / "quick_test" if quick else config.RESULTS_DIR
    dirs = {
        "base": base,
        "models": base / "models",
        "tables": base / "tables",
        "tuning": base / "tables" / "tuning",
        "oof": base / "oof",
        "figures": base / "figures",
        "predictions": base / "predictions",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs
