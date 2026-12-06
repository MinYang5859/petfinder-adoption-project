"""Lightweight MLOps monitoring: input drift, schema checks and review-list quality.

How to read the status
  OK           nothing unusual
  WATCH        moderate drift (PSI 0.10-0.25) or flag rate moved by >5 points; look again next batch
  INVESTIGATE  schema problems, PSI > 0.25 on any feature or on the score, or review-list
               recall more than 10 points below the held-out value -> check the data feed and
               consider retraining before relying on the list
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import validate_listings
from .evaluation import long_wait_score, review_list_metrics
from .features import add_engineered_features

PSI_WATCH = 0.10
PSI_INVESTIGATE = 0.25
FLAG_RATE_WATCH = 0.05
RECALL_DROP_INVESTIGATE = 0.10
EPS = 1e-4


def _bin_edges(values: np.ndarray, n_bins: int = 10) -> list[float]:
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges.tolist()


def _proportions(values: np.ndarray, edges: list[float]) -> list[float]:
    counts, _ = np.histogram(values, bins=np.asarray(edges))
    return (counts / max(len(values), 1)).tolist()


def psi(expected: list[float], actual: list[float]) -> float:
    """Population Stability Index between two binned distributions."""
    e = np.clip(np.asarray(expected), EPS, None)
    a = np.clip(np.asarray(actual), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference_profile(train_raw: pd.DataFrame, model, review_threshold: float,
                            heldout_recall: float) -> dict:
    feats = add_engineered_features(train_raw)
    profile = {"features": {}, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for col in config.FINAL_FEATURES:
        values = feats[col].to_numpy(dtype=float)
        edges = _bin_edges(values)
        profile["features"][col] = {"edges": edges, "proportions": _proportions(values, edges)}
    scores = long_wait_score(model, train_raw)
    edges = _bin_edges(scores)
    profile["score"] = {"edges": edges, "proportions": _proportions(scores, edges)}
    profile["review_threshold"] = review_threshold
    profile["reference_flag_rate"] = float((scores >= review_threshold).mean())
    profile["heldout_recall_at_share"] = heldout_recall
    profile["review_share"] = config.REVIEW_SHARE
    return profile


def check_batch(batch_raw: pd.DataFrame, model, profile: dict, batch_name: str = "batch") -> dict:
    report = {
        "batch": batch_name,
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": int(len(batch_raw)),
        "status": "OK",
        "reasons": [],
    }
    problems = validate_listings(batch_raw)
    if problems:
        report.update(status="INVESTIGATE", reasons=problems, schema_ok=False)
        return report
    report["schema_ok"] = True

    feats = add_engineered_features(batch_raw)
    drift = {}
    for col, ref in profile["features"].items():
        value = psi(ref["proportions"], _proportions(feats[col].to_numpy(dtype=float), ref["edges"]))
        drift[col] = round(value, 4)
    report["feature_psi"] = drift

    scores = long_wait_score(model, batch_raw)
    report["score_psi"] = round(psi(profile["score"]["proportions"],
                                    _proportions(scores, profile["score"]["edges"])), 4)
    report["flag_rate"] = round(float((scores >= profile["review_threshold"]).mean()), 4)
    report["reference_flag_rate"] = round(profile["reference_flag_rate"], 4)

    levels = []
    for col, value in drift.items():
        if value > PSI_INVESTIGATE:
            levels.append(("INVESTIGATE", f"{col} distribution shifted (PSI {value:.2f})"))
        elif value > PSI_WATCH:
            levels.append(("WATCH", f"{col} moderate shift (PSI {value:.2f})"))
    if report["score_psi"] > PSI_INVESTIGATE:
        levels.append(("INVESTIGATE", f"risk-score distribution shifted (PSI {report['score_psi']:.2f})"))
    if abs(report["flag_rate"] - report["reference_flag_rate"]) > FLAG_RATE_WATCH:
        levels.append(("WATCH", f"flag rate {report['flag_rate']:.1%} vs reference {report['reference_flag_rate']:.1%}"))

    if config.TARGET in batch_raw:  # outcomes known -> check review-list quality
        quality = review_list_metrics(batch_raw[config.TARGET], scores)
        report["recall_at_share"] = round(quality["recall"], 4)
        report["reference_recall_at_share"] = round(profile["heldout_recall_at_share"], 4)
        if quality["recall"] < profile["heldout_recall_at_share"] - RECALL_DROP_INVESTIGATE:
            levels.append(("INVESTIGATE", f"review-list recall fell to {quality['recall']:.1%}"))

    if any(l == "INVESTIGATE" for l, _ in levels):
        report["status"] = "INVESTIGATE"
    elif levels:
        report["status"] = "WATCH"
    report["reasons"] = [r for _, r in levels]
    return report


def append_log(report: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "checked_utc": report["checked_utc"], "batch": report["batch"], "rows": report["rows"],
        "status": report["status"], "score_psi": report.get("score_psi", ""),
        "flag_rate": report.get("flag_rate", ""), "recall_at_share": report.get("recall_at_share", ""),
        "reasons": " | ".join(report["reasons"]),
    }
    new = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")