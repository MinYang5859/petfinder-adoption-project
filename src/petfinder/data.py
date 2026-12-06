"""Loading, validating and splitting the PetFinder.my listings."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from . import config


class DataValidationError(ValueError):
    """Raised when input listings do not match the expected schema."""


def load_listings(path: Path | str = config.TRAIN_CSV) -> pd.DataFrame:
    """Read the labeled Kaggle ``train.csv`` with a clear error if it is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download train.csv from "
            "https://www.kaggle.com/competitions/petfinder-adoption-prediction/data "
            "and place it directly in data/raw/ (see data/README.md)."
        )
    return pd.read_csv(path)


# Allowed code ranges taken from the Kaggle data description.
CODE_RANGES = {
    "Type": {1, 2},
    "Gender": {1, 2, 3},
    "MaturitySize": {0, 1, 2, 3, 4},
    "FurLength": {0, 1, 2, 3},
    "Vaccinated": {1, 2, 3},
    "Dewormed": {1, 2, 3},
    "Sterilized": {1, 2, 3},
    "Health": {0, 1, 2, 3},
}
NON_NEGATIVE = ["Age", "Fee", "Quantity", "VideoAmt", "PhotoAmt"]


def validate_listings(df: pd.DataFrame, required=config.REQUIRED_INPUT_COLUMNS) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    problems: list[str] = []
    missing = [c for c in required if c not in df.columns]
    if missing:
        problems.append(f"Missing required columns: {missing}")
        return problems

    numeric = [c for c in required if c not in ("Name", "Description")]
    for col in numeric:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            rows = values[values.isna()].index.tolist()[:5]
            problems.append(f"{col}: non-numeric or empty values in rows {rows}")
    for col, allowed in CODE_RANGES.items():
        values = pd.to_numeric(df[col], errors="coerce")
        bad = ~values.isin(allowed) & values.notna()
        if bad.any():
            problems.append(f"{col}: codes outside {sorted(allowed)} in rows {bad[bad].index.tolist()[:5]}")
    for col in NON_NEGATIVE:
        values = pd.to_numeric(df[col], errors="coerce")
        if (values < 0).any():
            problems.append(f"{col}: negative values are not allowed")
    return problems


def group_train_test_split(df: pd.DataFrame):
    """Hold out ~20% of rescuers so no rescuer appears in both sets (as in P2)."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    train_idx, test_idx = next(splitter.split(df, groups=df[config.GROUP]))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    shared = set(train[config.GROUP]) & set(test[config.GROUP])
    if shared:
        raise RuntimeError(f"{len(shared)} rescuers appear in both sets")
    return train, test