"""Fast checks that run WITHOUT the Kaggle data: python -m pytest -q"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from petfinder import config
from petfinder.data import DataValidationError, validate_listings
from petfinder.evaluation import review_list_metrics
from petfinder.features import add_engineered_features
from petfinder.monitoring import psi
from petfinder.service import score_records

SAMPLE = pd.read_csv(config.SAMPLE_CSV)


def test_sample_is_valid():
    assert validate_listings(SAMPLE) == []


def test_engineered_features():
    feats = add_engineered_features(SAMPLE)
    assert list(feats.columns) == config.FINAL_FEATURES
    row = feats.iloc[2]  # demo-03: no name, empty description, mixed breed
    assert row["HasName"] == 0 and row["DescriptionWords"] == 0 and row["IsMixedBreed"] == 1
    assert feats.iloc[4]["HasName"] == 0  # "No Name Yet"


def test_validation_catches_bad_codes_and_missing_columns():
    bad = SAMPLE.copy()
    bad.loc[0, "Type"] = 5
    assert any("Type" in p for p in validate_listings(bad))
    assert "Missing required columns" in validate_listings(SAMPLE.drop(columns=["Age"]))[0]


def test_review_list_metrics_by_hand():
    y = np.array([4, 4, 0, 1, 4, 2, 3, 4, 1, 0])
    s = np.array([.9, .8, .7, .1, .2, .3, .4, .5, .6, .0])
    m = review_list_metrics(y, s, share=0.3)  # reviews 3 rows: two are class 4
    assert (m["n_reviewed"], m["long_wait_caught"], m["long_wait_total"]) == (3, 2, 4)
    assert m["recall"] == 0.5


def test_psi_zero_for_identical_distributions():
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0)
    assert psi([0.2, 0.3, 0.5], [0.6, 0.3, 0.1]) > 0.25


def test_reload_in_fresh_process_matches_model_card():
    result = subprocess.run([sys.executable, str(config.PROJECT_ROOT / "src" / "load_and_test.py")],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


def test_service_scores_and_rejects_invalid_input():
    records = json.loads(SAMPLE.to_json(orient="records"))
    out = score_records(records, capacity=2)
    assert [r["rank"] for r in out] == list(range(1, len(records) + 1))
    assert sum(r["review_now"] for r in out) == 2
    with pytest.raises(DataValidationError):
        score_records([{**records[0], "Type": 9}])
    with pytest.raises(DataValidationError):
        score_records([])