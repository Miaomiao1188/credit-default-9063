"""Learning curve: does the selected model improve with more training data? - owned by B.

    python -m src.learning_curve                       # selected model (highest CV PR-AUC)
    python -m src.learning_curve --experiment logreg__class_weight
    python -m src.learning_curve --quick

Trains on 10% ... 100% of each CV training fold (same 5 folds, same best parameters)
and reports PR-AUC on the training subset and on the validation fold. Used for the
"how would the approach work with more data" part of the Discussion.

Outputs: tables/learning_curve.csv, figures/learning_curve.png
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import learning_curve

from src import config
from src.modeling import load_dataset, out_dirs, run_logged
from src.plotting import (COL_WIDTH, IMB_LABEL, MODEL_LABEL, SERIES, apply_style, save)
import matplotlib.pyplot as plt

TRAIN_SIZES = np.array([0.1, 0.25, 0.5, 0.75, 1.0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="use results/quick_test/")
    parser.add_argument("--experiment", help="default: highest CV PR-AUC")
    args = parser.parse_args()

    dirs = out_dirs(args.quick)
    apply_style()
    summary = pd.read_csv(dirs["tables"] / "cv_summary.csv").set_index("experiment")
    name = args.experiment or summary["cv_pr_auc_mean"].idxmax()
    model, imbalance = summary.loc[name, "model"], summary.loc[name, "imbalance"]
    ds = load_dataset()
    print(f"Learning curve for {name}")

    estimator = clone(joblib.load(dirs["models"] / f"{name}.joblib"))  # best params, unfitted
    sizes, train_scores, val_scores = learning_curve(
        estimator, ds.X_train, ds.y_train, train_sizes=TRAIN_SIZES, cv=ds.folds,
        scoring=config.PRIMARY_METRIC, n_jobs=-1, shuffle=True,
        random_state=config.RANDOM_STATE)

    table = pd.DataFrame({
        "experiment": name, "n_train": sizes,
        "train_pr_auc_mean": train_scores.mean(axis=1), "train_pr_auc_std": train_scores.std(axis=1),
        "val_pr_auc_mean": val_scores.mean(axis=1), "val_pr_auc_std": val_scores.std(axis=1),
    })
    table.to_csv(dirs["tables"] / "learning_curve.csv", index=False)
    print(table.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.4))
    for label, mean, std, color in [
        ("Training", table["train_pr_auc_mean"], table["train_pr_auc_std"], SERIES[0]),
        ("Validation (CV)", table["val_pr_auc_mean"], table["val_pr_auc_std"], SERIES[1]),
    ]:
        ax.plot(sizes, mean, color=color, marker="o", label=label)
        ax.fill_between(sizes, mean - std, mean + std, color=color, alpha=0.15, lw=0)
    ax.set_xlabel("Training samples")
    ax.set_ylabel("PR-AUC (AP)")
    ax.set_title(f"{MODEL_LABEL[model]} + {IMB_LABEL[imbalance]}")
    ax.legend(loc="best")
    fig.tight_layout()
    save(fig, dirs["figures"] / "learning_curve.png")


if __name__ == "__main__":
    run_logged(main)
