"""Reload the saved model in a fresh process and check it still works.

Run from the repository root (does NOT need the Kaggle data):
    python src/load_and_test.py

Passes when the reloaded model reproduces the predictions recorded in
artifacts/model_card.json for the fictional listings in data/sample/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd
import sklearn

from petfinder import config
from petfinder.evaluation import long_wait_score


def main() -> int:
    card = json.loads(config.MODEL_CARD_PATH.read_text())
    model = joblib.load(config.MODEL_PATH)  # load only artifacts you trust
    print(f"Loaded: {config.MODEL_PATH.relative_to(config.PROJECT_ROOT)} ({card['model_name']})")
    trained_with = card["environment"]["scikit-learn"]
    if sklearn.__version__ != trained_with:
        print(f"WARNING: scikit-learn {sklearn.__version__} here, artifact saved with {trained_with}")

    sample = pd.read_csv(config.SAMPLE_CSV)
    predictions = model.predict(sample).tolist()
    scores = long_wait_score(model, sample)
    expected = card["sample_check"]["expected_predictions"]
    expected_scores = card["sample_check"]["expected_long_wait_scores"]

    table = pd.DataFrame({
        "PetID": sample["PetID"], "predicted_class": predictions,
        "expected_class": expected, "long_wait_score": np.round(scores, 4),
    })
    print(table.to_string(index=False))

    ok = predictions == expected and np.allclose(scores, expected_scores, atol=1e-6)
    print("\nRESULT:", "PASS - reloaded model matches the saved run" if ok else "FAIL - outputs differ")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())