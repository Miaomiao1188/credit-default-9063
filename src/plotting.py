"""Shared figure style for the report and slides (static PNG, 300 dpi).

Colour follows the model everywhere (LR blue, RF orange, XGBoost aqua);
the imbalance method is shown by line style (solid = class weighting, dashed = SMOTENC).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

SERIES = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3
MODEL_COLOR = {"logreg": SERIES[0], "random_forest": SERIES[1], "xgboost": SERIES[2]}
MODEL_LABEL = {"logreg": "Logistic Regression", "random_forest": "Random Forest",
               "xgboost": "XGBoost"}
IMB_LABEL = {"class_weight": "Class weighting", "smotenc": "SMOTENC"}
IMB_LINESTYLE = {"class_weight": "-", "smotenc": "--"}
IMB_MARKER = {"class_weight": "o", "smotenc": "s"}

COL_WIDTH = 3.5     # IEEE single column (inches)
PAGE_WIDTH = 7.16   # IEEE full page width


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.labelsize": 8,
        "axes.labelcolor": INK_2,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.5,
        "lines.markersize": 4,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path}")
