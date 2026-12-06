"""Shared settings for the whole project.

Both team members import from here. Change a value only after telling the other person,
because it changes everyone's results.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw" / "default of credit card clients.xls"
SPLIT_FILE = ROOT / "data" / "splits" / "split.csv"

RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
PRED_DIR = RESULTS_DIR / "predictions"

# ---------------------------------------------------------------- reproducibility
RANDOM_STATE = 42

# ---------------------------------------------------------------- data split
TEST_SIZE = 0.20   # stratified 80/20 train/test split
N_FOLDS = 5        # stratified 5-fold CV on the training set only

# ---------------------------------------------------------------- columns
ID_COL = "ID"                                  # original ID from the UCI file
RAW_TARGET = "default payment next month"      # name in the UCI file
TARGET = "default"                             # renamed by data.load_raw()

# ---------------------------------------------------------------- evaluation
# PR-AUC is computed as average precision (sklearn.metrics.average_precision_score).
# Used for hyperparameter tuning and for choosing the final model.
PRIMARY_METRIC = "average_precision"
# The decision threshold is chosen on out-of-fold CV predictions (max F1),
# never on the test set.
THRESHOLD_METRIC = "f1"

# ---------------------------------------------------------------- experiments
# 3 models x 2 imbalance strategies = 6 experiments
MODELS = ["logreg", "random_forest", "xgboost"]
IMBALANCE_METHODS = ["class_weight", "smotenc"]

# ---------------------------------------------------------------- fairness
# Age groups: <30, 30-39, 40-49, 50+  (AGE is an integer in years)
AGE_BINS = [-float("inf"), 29, 39, 49, float("inf")]
AGE_LABELS = ["<30", "30-39", "40-49", "50+"]
FAIRNESS_ATTRS = ["SEX", "EDUCATION", "AGE_GROUP"]

# ---------------------------------------------------------------- hand-off file (B -> A)
# results/predictions/test_predictions.csv has exactly these columns
PRED_COLUMNS = [ID_COL, "model", "threshold", "y_true", "y_prob", "y_pred",
                "SEX", "EDUCATION", "AGE"]
