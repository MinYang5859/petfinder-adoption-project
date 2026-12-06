"""Framework-free logic behind the optional web API (api/app.py).

Keeping it here means the same checks are unit-tested without FastAPI installed.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd

from . import config
from .scoring import score_listings


@lru_cache(maxsize=1)
def load_model_and_card():
    card = json.loads(config.MODEL_CARD_PATH.read_text())
    return joblib.load(config.MODEL_PATH), card


def score_records(records: list[dict], capacity: int | None = None) -> list[dict]:
    """Score listing dicts; raises DataValidationError with a readable message."""
    if not records:
        from .data import DataValidationError
        raise DataValidationError("Send at least one listing")
    model, card = load_model_and_card()
    frame = pd.DataFrame(records)
    for text_col in ("Name", "Description"):
        if text_col not in frame:
            frame[text_col] = ""
    ranked = score_listings(model, frame, capacity=capacity,
                            high_threshold=card["high_priority_threshold"])
    return json.loads(ranked.to_json(orient="records"))