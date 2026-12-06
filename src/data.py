"""Loading the raw data and the shared train/test split + CV folds.

Typical use:

    from src.data import load_raw, get_train_test, cv_folds

    df = load_raw()                        # 30,000 rows, original columns
    train, test = get_train_test(df)       # split by original ID; train has a "fold" column
    folds = cv_folds(train)                # pass to sklearn as cv=folds
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import config


def load_raw() -> pd.DataFrame:
    """Read the UCI .xls file.

    The first row of the sheet holds codes (X1..X23, Y); the real column names are on
    the second row, hence header=1. The target column is renamed to config.TARGET.
    """
    if not config.DATA_RAW.exists():
        raise FileNotFoundError(
            f"Data file not found: {config.DATA_RAW}\n"
            "Download it from https://doi.org/10.24432/C55S3H and put it in data/raw/."
        )
    df = pd.read_excel(config.DATA_RAW, header=1)
    df = df.rename(columns={config.RAW_TARGET: config.TARGET})
    return df


def make_split(df: pd.DataFrame) -> pd.DataFrame:
    """Create the shared split: one row per original ID.

    Columns: ID, set ("train"/"test"), fold (0..N_FOLDS-1 for train, -1 for test).
    Both the 80/20 split and the folds are stratified on the target.
    """
    ids = df[config.ID_COL].to_numpy()
    y = df[config.TARGET].to_numpy()

    train_ids, test_ids, y_train, _ = train_test_split(
        ids, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    fold = np.full(len(train_ids), -1)
    skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True,
                          random_state=config.RANDOM_STATE)
    for k, (_, val_idx) in enumerate(skf.split(train_ids, y_train)):
        fold[val_idx] = k

    split = pd.concat([
        pd.DataFrame({config.ID_COL: train_ids, "set": "train", "fold": fold}),
        pd.DataFrame({config.ID_COL: test_ids, "set": "test", "fold": -1}),
    ])
    return split.sort_values(config.ID_COL).reset_index(drop=True)


def load_split() -> pd.DataFrame:
    if not config.SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Split file not found: {config.SPLIT_FILE}\nRun: python -m src.make_split"
        )
    return pd.read_csv(config.SPLIT_FILE)


def get_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split any dataframe that still has the ID column, using the saved split file.

    Works on the raw data or on A's processed features, as long as no rows were dropped.
    The train part gets a "fold" column; row order follows ID.
    """
    split = load_split()
    merged = df.merge(split, on=config.ID_COL, how="left", validate="one_to_one")
    if merged["set"].isna().any():
        missing = merged.loc[merged["set"].isna(), config.ID_COL].head().tolist()
        raise ValueError(f"IDs not in split file (e.g. {missing}). Were rows added?")

    train = merged[merged["set"] == "train"].drop(columns="set")
    test = merged[merged["set"] == "test"].drop(columns=["set", "fold"])
    return (train.sort_values(config.ID_COL).reset_index(drop=True),
            test.sort_values(config.ID_COL).reset_index(drop=True))


def cv_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Turn the saved fold column into (train_idx, val_idx) pairs for sklearn's cv=.

    Indices are positions in `train`, so keep the row order returned by get_train_test.
    """
    fold = train["fold"].to_numpy()
    return [(np.where(fold != k)[0], np.where(fold == k)[0])
            for k in range(config.N_FOLDS)]


def age_group(age: pd.Series) -> pd.Series:
    """Map AGE (years) to the agreed groups: <30, 30-39, 40-49, 50+."""
    return pd.cut(age, bins=config.AGE_BINS, labels=config.AGE_LABELS)
