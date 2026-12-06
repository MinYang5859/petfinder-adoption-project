"""Turn model scores into the coordinator's weekly review list (the 'product')."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import DataValidationError, validate_listings
from .evaluation import long_wait_score


def profile_checklist(row: pd.Series) -> str:
    """Listing details staff can check. These are prompts, not proven causes."""
    notes = []
    photos = float(row.get("PhotoAmt", 0) or 0)
    if photos == 0:
        notes.append("no photos")
    elif photos < 3:
        notes.append("fewer than 3 photos")
    words = len(str(row.get("Description", "") or "").split())
    if words < 20:
        notes.append("short description")
    name = str(row.get("Name", "") or "").strip().lower()
    if name in ("", "nan", "no name", "no name yet"):
        notes.append("no name")
    if int(row.get("Vaccinated", 0) or 0) == 3:
        notes.append("vaccination status 'not sure'")
    return "; ".join(notes) if notes else "-"


def score_listings(model, listings: pd.DataFrame, capacity: int | None = None,
                   high_threshold: float | None = None) -> pd.DataFrame:
    """Rank listings by estimated chance of a long wait.

    capacity        number of listings staff can review now (top-ranked rows are marked)
    high_threshold  score cut-off saved in the model card (top 20% of held-out listings)
    """
    problems = validate_listings(listings)
    if problems:
        raise DataValidationError("; ".join(problems))

    scores = long_wait_score(model, listings)
    predicted_class = model.predict(listings)
    out = pd.DataFrame({
        config.ID_COLUMN: listings[config.ID_COLUMN].to_numpy()
        if config.ID_COLUMN in listings else np.arange(1, len(listings) + 1),
        "long_wait_score": np.round(scores, 4),
        "predicted_class": predicted_class,
        "predicted_outcome": [config.CLASS_LABELS[int(c)] for c in predicted_class],
        "checklist": listings.apply(profile_checklist, axis=1).to_numpy(),
    })
    if high_threshold is not None:
        out["priority"] = np.where(scores >= high_threshold, "High", "Standard")
    out = out.sort_values("long_wait_score", ascending=False, kind="stable").reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    if capacity is not None:
        out["review_now"] = out["rank"] <= capacity
    return out