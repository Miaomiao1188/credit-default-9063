"""Tune and fit the 6 experiments (3 models x 2 imbalance methods) - owned by B.

    python -m src.train --quick          # smoke test, a few minutes, writes to results/quick_test/
    python -m src.train                  # full run
    python -m src.train --only xgboost   # re-run some models only

For every experiment:
  1. random search over the hyperparameters with the saved 5 folds, scored by PR-AUC (AP)
  2. out-of-fold (OOF) probabilities with the best parameters, on the same folds
  3. decision threshold = the one with max F1 on the OOF probabilities (test set untouched)
  4. refit on the whole training set and save the model

Outputs (in results/ or results/quick_test/):
  tables/cv_summary.csv        one row per experiment: CV scores, threshold, best params
  tables/param_search.csv      search range and selected value of every hyperparameter
  tables/tuning/<exp>.csv      every candidate tried (for the tuning-process figures)
  tables/environment.txt       Python / library versions for the report
  oof/<exp>.csv                OOF probabilities (for the threshold figure)
  models/<exp>.joblib          fitted pipeline (not committed to git)
"""
import argparse
import json
import platform
import time
from importlib.metadata import PackageNotFoundError, version

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict

from src import config
from src.modeling import (EXPERIMENTS, N_ITER, best_f1_threshold, build_pipeline,
                          classification_metrics, experiment_name, load_dataset,
                          out_dirs, param_space, run_logged)


def run_experiment(model, imbalance, ds, dirs, n_iter, quick):
    name = experiment_name(model, imbalance)
    space = param_space(model, quick)
    n_candidates = int(np.prod([len(v) for v in space.values()]))
    print(f"\n=== {name}: {min(n_iter, n_candidates)} candidates x {config.N_FOLDS} folds")

    search = RandomizedSearchCV(
        build_pipeline(model, imbalance, ds),
        param_distributions=space,
        n_iter=min(n_iter, n_candidates),
        scoring=config.PRIMARY_METRIC,
        cv=ds.folds,
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
        refit=True,
        error_score="raise",
    )
    t0 = time.time()
    search.fit(ds.X_train, ds.y_train)
    search_time = time.time() - t0

    # 1. tuning log
    cv = pd.DataFrame(search.cv_results_)
    param_cols = [c for c in cv.columns if c.startswith("param_")]
    cv[param_cols] = cv[param_cols].map(str)   # e.g. None -> "None", 5 -> "5"
    keep = param_cols + ["mean_test_score", "std_test_score", "rank_test_score",
                         "mean_fit_time"]
    cv[keep].rename(columns=lambda c: c.replace("param_clf__", "")) \
        .sort_values("rank_test_score").to_csv(dirs["tuning"] / f"{name}.csv", index=False)

    # 2. out-of-fold probabilities with the best parameters
    oof = cross_val_predict(clone(search.best_estimator_), ds.X_train, ds.y_train,
                            cv=ds.folds, method="predict_proba", n_jobs=-1)[:, 1]
    pd.DataFrame({config.ID_COL: ds.train_ids.to_numpy(), "y_true": ds.y_train.to_numpy(),
                  "y_prob": oof}).to_csv(dirs["oof"] / f"{name}.csv", index=False)

    # 3. threshold on OOF predictions
    threshold = best_f1_threshold(ds.y_train, oof)
    oof_metrics = classification_metrics(ds.y_train, oof, threshold)

    # 4. final model (already refit on the full training set by the search)
    joblib.dump(search.best_estimator_, dirs["models"] / f"{name}.joblib")

    best = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    i = search.best_index_
    print(f"    CV PR-AUC {search.best_score_:.4f} ± {cv.loc[i, 'std_test_score']:.4f} | "
          f"threshold {threshold:.3f} | OOF F1 {oof_metrics['f1']:.4f} | {search_time:.0f}s")
    print(f"    best params: {best}")

    summary = {
        "experiment": name, "model": model, "imbalance": imbalance,
        "cv_pr_auc_mean": search.best_score_,
        "cv_pr_auc_std": cv.loc[i, "std_test_score"],
        **{f"oof_{k}": v for k, v in oof_metrics.items()},
        "threshold": threshold,
        "n_candidates": len(cv),
        "search_time_s": round(search_time, 1),
        "best_params": json.dumps(best, default=str),
    }
    param_rows = [{"experiment": name, "parameter": k.replace("clf__", ""),
                   "search_values": str(v), "selected": str(search.best_params_[k])}
                  for k, v in space.items()]
    return summary, param_rows


def update_table(path, new: pd.DataFrame, names):
    """Replace the rows of the experiments just run, keep the others."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["experiment"].isin(names)], new], ignore_index=True)
    order = {experiment_name(m, i): k for k, (m, i) in enumerate(EXPERIMENTS)}
    new = new.sort_values("experiment", key=lambda s: s.map(order), kind="stable")
    new.to_csv(path, index=False)
    return new


def write_environment(path):
    pkgs = ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "matplotlib"]
    lines = [f"Python {platform.python_version()} ({platform.system()} {platform.release()})"]
    for p in pkgs:
        try:
            lines.append(f"{p} {version(p)}")
        except PackageNotFoundError:
            lines.append(f"{p} (version unknown)")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: 2 candidates, small forests, results/quick_test/")
    parser.add_argument("--only", nargs="+", choices=config.MODELS,
                        help="run only these models")
    parser.add_argument("--n-iter", type=int, default=None,
                        help=f"random-search candidates per experiment (default {N_ITER})")
    args = parser.parse_args()

    n_iter = args.n_iter or (2 if args.quick else N_ITER)
    dirs = out_dirs(args.quick)
    ds = load_dataset()
    print(f"train {ds.X_train.shape}, test {ds.X_test.shape}, "
          f"{len(ds.feature_cols)} features, categorical: {ds.cat_cols}")

    experiments = [(m, i) for m, i in EXPERIMENTS if not args.only or m in args.only]
    summaries, params = [], []
    for model, imbalance in experiments:
        s, p = run_experiment(model, imbalance, ds, dirs, n_iter, args.quick)
        summaries.append(s)
        params.extend(p)

    names = [s["experiment"] for s in summaries]
    summary = update_table(dirs["tables"] / "cv_summary.csv", pd.DataFrame(summaries), names)
    update_table(dirs["tables"] / "param_search.csv", pd.DataFrame(params), names)
    write_environment(dirs["tables"] / "environment.txt")

    cols = ["experiment", "cv_pr_auc_mean", "cv_pr_auc_std", "oof_roc_auc",
            "oof_precision", "oof_recall", "oof_f1", "threshold"]
    print("\nCV summary (model selection uses cv_pr_auc_mean):")
    print(summary[cols].round(4).to_string(index=False))
    best = summary.loc[summary["cv_pr_auc_mean"].idxmax(), "experiment"]
    print(f"\nSelected model: {best}\nNext: python -m src.evaluate"
          + (" --quick" if args.quick else ""))


if __name__ == "__main__":
    run_logged(main)
