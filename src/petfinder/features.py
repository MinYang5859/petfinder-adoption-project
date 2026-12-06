"""Feature preparation shared by training, scoring and the API.

``add_engineered_features`` is used inside the saved scikit-learn Pipeline, so
the exact same preparation runs at training time and when the artifact is
reloaded. The artifact therefore needs this module to be importable
(``src/`` on the Python path), which every script in ``src/`` takes care of.
"""
from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import FunctionTransformer

from . import config


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model input table: structured fields + 3 profile features."""
    out = df.copy()
    description = out["Description"] if "Description" in out else pd.Series("", index=out.index)
    name = out["Name"] if "Name" in out else pd.Series(pd.NA, index=out.index)

    out["DescriptionWords"] = description.fillna("").astype(str).str.split().str.len()
    name_text = name.fillna("").astype(str).str.strip().str.lower()
    out["HasName"] = (~name_text.isin(["", "no name", "no name yet", "nan"])).astype(int)
    out["IsMixedBreed"] = (
        (out["Breed1"] == config.MIXED_BREED_CODE)
        | ((out["Breed2"] != 0) & (out["Breed2"] != out["Breed1"]))
    ).astype(int)

    for col in config.STRUCTURED_FEATURES:
        out[col] = pd.to_numeric(out[col])
    return out[config.FINAL_FEATURES]


def select_p2_features(df: pd.DataFrame) -> pd.DataFrame:
    """The four P2 inputs, kept so the P2 model can be reproduced exactly."""
    return df[config.P2_FEATURES].apply(pd.to_numeric)


final_feature_step = FunctionTransformer(add_engineered_features, validate=False)
p2_feature_step = FunctionTransformer(select_p2_features, validate=False)
