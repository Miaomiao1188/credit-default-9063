"""Evaluate the 6 fitted experiments on the test set, make figures, hand-off file - owned by B.

    python -m src.evaluate            # after python -m src.train
    python -m src.evaluate --quick    # after python -m src.train --quick

The test set is used only here, once, with the thresholds fixed during training.
The model handed to A is the one with the highest CV PR-AUC (chosen without the test set).

Outputs:
  tables/test_metrics.csv                     6 rows: ROC-AUC, PR-AUC, precision, recall, F1
  predictions/test_predictions.csv            hand-off to A (selected model only)
  predictions/test_predictions_all_models.csv same columns, all 6 experiments
  figures/roc_curves.png, figures/pr_curves.png
  figures/tuning_<model>.png                  CV PR-AUC by hyperparameter value
  figures/threshold_<exp>.png                 precision / recall / F1 vs threshold (OOF)
  figures/feature_importance.png              best tree model
"""
import argparse
import math

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config
from src.modeling import (PARAM_SPACES, classification_metrics, load_dataset, out_dirs,
                          run_logged)
from src.plotting import (AXIS, COL_WIDTH, IMB_LABEL, IMB_LINESTYLE, IMB_MARKER, INK_2,
                          MODEL_COLOR, MODEL_LABEL, PAGE_WIDTH, SERIES, apply_style, save)
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- figures
def plot_curves(kind, summary, probs, y_test, path):
    """ROC or PR curves: one panel per imbalance method, one line per model."""
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.8), sharey=True)
    prevalence = float(np.mean(y_test))
    for ax, imb in zip(axes, config.IMBALANCE_METHODS):
        rows = summary[summary["imbalance"] == imb]
        for r in rows.itertuples():
            p = probs[r.experiment]
            if kind == "roc":
                x, y, _ = roc_curve(y_test, p)
                score = classification_metrics(y_test, p, r.threshold)["roc_auc"]
            else:
                y, x, _ = precision_recall_curve(y_test, p)
                score = classification_metrics(y_test, p, r.threshold)["pr_auc_ap"]
            ax.plot(x, y, color=MODEL_COLOR[r.model],
                    label=f"{MODEL_LABEL[r.model]} ({score:.3f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8, ls=":", label="Chance")
            ax.set_xlabel("False positive rate")
            ax.legend(loc="lower right", title="ROC-AUC", title_fontsize=7)
        else:
            ax.axhline(prevalence, color=AXIS, lw=0.8, ls=":",
                       label=f"No skill ({prevalence:.2f})")
            ax.set_xlabel("Recall")
            ax.legend(loc="lower left", title="PR-AUC (AP)", title_fontsize=7)
        ax.set_title(IMB_LABEL[imb])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
    axes[0].set_ylabel("True positive rate" if kind == "roc" else "Precision")
    fig.tight_layout()
    save(fig, path)


def plot_tuning(model, dirs):
    """Mean CV PR-AUC for each value of each hyperparameter (averaged over the candidates tried)."""
    params = [k.replace("clf__", "") for k in PARAM_SPACES[model]]
    logs = {}
    for imb in config.IMBALANCE_METHODS:
        f = dirs["tuning"] / f"{model}__{imb}.csv"
        if f.exists():
            logs[imb] = pd.read_csv(f, dtype={p: str for p in params}, keep_default_na=False)
    if not logs:
        return
    ncols = min(3, len(params))
    nrows = math.ceil(len(params) / ncols)
    width = COL_WIDTH if ncols == 1 else PAGE_WIDTH
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 2.2 * nrows),
                             sharey=True, squeeze=False)
    for ax, param in zip(axes.flat, params):
        tried = {str(v) for log in logs.values() for v in log[param]}
        values = [str(v) for v in PARAM_SPACES[model][f"clf__{param}"] if str(v) in tried]
        values += sorted(tried - set(values))   # e.g. the small forests of --quick
        for imb, log in logs.items():
            means = log.assign(_v=log[param].astype(str)).groupby("_v")["mean_test_score"].mean()
            ys = [means.get(v, np.nan) for v in values]
            ax.plot(range(len(values)), ys, color=MODEL_COLOR[model], ls=IMB_LINESTYLE[imb],
                    marker=IMB_MARKER[imb], label=IMB_LABEL[imb])
        ax.set_xticks(range(len(values)), values)
        ax.set_xlabel(param)
    for ax in axes.flat[len(params):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean CV PR-AUC (AP)")
    axes.flat[0].legend(loc="best")
    fig.suptitle(f"{MODEL_LABEL[model]}: tuning", x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout()
    save(fig, dirs["figures"] / f"tuning_{model}.png")


def plot_threshold(experiment, threshold, dirs):
    oof = pd.read_csv(dirs["oof"] / f"{experiment}.csv")
    precision, recall, thr = precision_recall_curve(oof["y_true"], oof["y_prob"])
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.9))
    ax.plot(thr, p, color=SERIES[0], label="Precision")
    ax.plot(thr, r, color=SERIES[1], label="Recall")
    ax.plot(thr, f1, color=SERIES[2], label="F1")
    ax.axvline(threshold, color=INK_2, lw=0.8, ls="--",
               label=f"Chosen threshold ({threshold:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Out-of-fold score")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    save(fig, dirs["figures"] / f"threshold_{experiment}.png")


def plot_importance(summary, ds, dirs, top=15):
    trees = summary[summary["model"] != "logreg"]
    if trees.empty:
        return
    r = trees.loc[trees["cv_pr_auc_mean"].idxmax()]
    clf = joblib.load(dirs["models"] / f"{r.experiment}.joblib").named_steps["clf"]
    imp = pd.Series(clf.feature_importances_, index=ds.feature_cols).nlargest(top)[::-1]
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 0.18 * len(imp) + 0.6))
    ax.barh(imp.index, imp.values, color=MODEL_COLOR[r.model], height=0.7)
    ax.grid(axis="y", visible=False)
    kind = "gain" if r.model == "xgboost" else "mean decrease in impurity"
    ax.set_xlabel(f"Importance ({kind})")
    ax.set_title(f"{MODEL_LABEL[r.model]} + {IMB_LABEL[r.imbalance]}: top {len(imp)} features")
    fig.tight_layout()
    save(fig, dirs["figures"] / "feature_importance.png")


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="use results/quick_test/")
    args = parser.parse_args()

    dirs = out_dirs(args.quick)
    apply_style()
    summary = pd.read_csv(dirs["tables"] / "cv_summary.csv")
    ds = load_dataset()
    selected = summary.loc[summary["cv_pr_auc_mean"].idxmax(), "experiment"]

    rows, probs, preds = [], {}, []
    for r in summary.itertuples():
        pipe = joblib.load(dirs["models"] / f"{r.experiment}.joblib")
        p = pipe.predict_proba(ds.X_test)[:, 1]
        probs[r.experiment] = p
        at_thr = classification_metrics(ds.y_test, p, r.threshold)
        at_05 = classification_metrics(ds.y_test, p, 0.5)
        rows.append({"experiment": r.experiment, "model": r.model, "imbalance": r.imbalance,
                     "threshold": r.threshold, **at_thr,
                     "precision_at_0.5": at_05["precision"], "recall_at_0.5": at_05["recall"],
                     "f1_at_0.5": at_05["f1"], "selected": r.experiment == selected})
        preds.append(pd.DataFrame({
            config.ID_COL: ds.test_ids.to_numpy(), "model": r.experiment,
            "threshold": r.threshold, "y_true": ds.y_test.to_numpy(), "y_prob": p,
            "y_pred": (p >= r.threshold).astype(int)}))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(dirs["tables"] / "test_metrics.csv", index=False)
    print("\nTest set (threshold chosen on CV):")
    print(metrics[["experiment", "threshold", "roc_auc", "pr_auc_ap", "precision", "recall",
                   "f1", "f1_at_0.5"]].round(4).to_string(index=False))

    # hand-off to A
    all_preds = pd.concat(preds).merge(ds.test_meta, on=config.ID_COL, how="left")
    all_preds = all_preds[config.PRED_COLUMNS]
    all_preds.to_csv(dirs["predictions"] / "test_predictions_all_models.csv", index=False)
    all_preds[all_preds["model"] == selected].to_csv(
        dirs["predictions"] / "test_predictions.csv", index=False)
    print(f"\nSelected model (highest CV PR-AUC): {selected}")
    print(f"  saved {dirs['predictions'] / 'test_predictions.csv'}")

    print("\nFigures:")
    plot_curves("roc", summary, probs, ds.y_test, dirs["figures"] / "roc_curves.png")
    plot_curves("pr", summary, probs, ds.y_test, dirs["figures"] / "pr_curves.png")
    for model in summary["model"].unique():
        plot_tuning(model, dirs)
    plot_threshold(selected, float(summary.set_index("experiment").loc[selected, "threshold"]),
                   dirs)
    plot_importance(summary, ds, dirs)


if __name__ == "__main__":
    run_logged(main)
