"""Checks for the optional FastAPI service. Skipped unless requirements-api.txt is installed."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so "api" is importable
from api.app import app  # noqa: E402
from petfinder import config  # noqa: E402

client = TestClient(app)
RECORDS = json.loads(pd.read_csv(config.SAMPLE_CSV).to_json(orient="records"))


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "Random Forest (expanded)"}


def test_score_ranks_and_marks_capacity():
    r = client.post("/score", json={"listings": RECORDS, "capacity": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 8
    assert body["results"][0]["PetID"] == "demo-03"
    assert sum(row["review_now"] for row in body["results"]) == 3


@pytest.mark.parametrize("bad", [
    {"listings": [{**RECORDS[0], "Type": 9}]},   # valid integer, invalid code -> our validation
    {"listings": [{**RECORDS[0], "Age": -1}]},   # rejected by the request schema
    {"listings": []},                             # at least one listing required
])
def test_invalid_input_returns_422(bad):
    assert client.post("/score", json=bad).status_code == 422