"""PLACEHOLDER - owned by A. Replace the bodies with the real preprocessing.

B's training code only relies on the three names below, so keep them:

1. build_features(df) -> DataFrame
   Steps that learn nothing from the data (fix undocumented category codes,
   engineered ratios/counts/trends). Must keep every row and the ID column,
   and keep the target column untouched.

2. OutlierClipper
   Steps that learn from data (e.g. quantile caps) as an sklearn transformer.
   It goes inside the CV pipeline, so it is fit on each fold's training part only.
   Scaling and one-hot encoding are NOT done here - B's pipeline adds them
   (LR needs them, the tree models do not).

3. CATEGORICAL_COLS
   Columns SMOTENC must treat as categorical. Keep them integer-coded (no one-hot).
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Placeholder: returns the data unchanged."""
    return df.copy()


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Placeholder: does nothing yet."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X
