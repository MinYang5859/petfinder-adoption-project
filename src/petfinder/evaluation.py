"""Metrics for (a) the 5-class prediction and (b) the coordinator's review list."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from . import config


# ------------------------------------------------------------- 5-class metrics
def multiclass_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "correct": int((y_true == y_pred).sum()),
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=config.CLASSES, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, labels=config.CLASSES, weights="quadratic")),
    }


def class_confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=config.CLASSES)


# ------------------------------------------------------------- review-list metrics
def long_wait_score(model, X: pd.DataFrame) -> np.ndarray:
    """Model's estimated probability that a listing is still unadopted after 100 days."""
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    return proba[:, classes.index(config.LONG_WAIT_CLASS)]


def simple_rule_score(X: pd.DataFrame) -> np.ndarray:
    """Non-model comparison rule: fewest photos first, then oldest pet first."""
    photos = pd.to_numeric(X["PhotoAmt"]).to_numpy()
    age = pd.to_numeric(X["Age"]).clip(upper=999).to_numpy()
    return -photos * 1000 + age


def review_list_metrics(y_true, scores, share: float = config.REVIEW_SHARE) -> dict:
    """Review the top ``share`` of listings by score; count long-wait listings caught."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    n = len(y_true)
    n_review = int(round(share * n))
    order = np.argsort(-scores, kind="stable")  # ties keep the original row order
    flagged = np.zeros(n, dtype=bool)
    flagged[order[:n_review]] = True
    is_long = y_true == config.LONG_WAIT_CLASS
    caught = int((flagged & is_long).sum())
    total_long = int(is_long.sum())
    base_rate = total_long / n if n else 0.0
    precision = caught / n_review if n_review else 0.0
    return {
        "share": share,
        "n_reviewed": n_review,
        "long_wait_total": total_long,
        "long_wait_caught": caught,
        "long_wait_missed": total_long - caught,
        "recall": caught / total_long if total_long else 0.0,
        "precision": precision,
        "base_rate": base_rate,
        "lift": precision / base_rate if base_rate else 0.0,
    }


def recall_at_review_share(estimator, X, y) -> float:
    """scikit-learn scorer used during GroupKFold tuning."""
    return review_list_metrics(y, long_wait_score(estimator, X))["recall"]


# ------------------------------------------------------------- uncertainty
def rescuer_bootstrap(test: pd.DataFrame, metric_fn, n_boot: int = 1000,
                      seed: int = config.RANDOM_STATE) -> tuple[float, float]:
    """95% interval that resamples whole rescuers (listings from one rescuer move together)."""
    rng = np.random.default_rng(seed)
    groups = test[config.GROUP].to_numpy()
    unique = np.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    values = []
    for _ in range(n_boot):
        sample = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index_by_group[g] for g in sample])
        values.append(metric_fn(idx))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


# ------------------------------------------------------------- subgroup check
def subgroup_review_table(test: pd.DataFrame, scores, column: str,
                          share: float = config.REVIEW_SHARE) -> pd.DataFrame:
    """Compare who gets flagged with who actually waits, inside each subgroup."""
    n_review = int(round(share * len(test)))
    order = np.argsort(-np.asarray(scores), kind="stable")
    flagged = np.zeros(len(test), dtype=bool)
    flagged[order[:n_review]] = True
    frame = pd.DataFrame({
        "group": test[column].to_numpy(),
        "flagged": flagged,
        "long_wait": test[config.TARGET].to_numpy() == config.LONG_WAIT_CLASS,
    })
    rows = []
    for g, part in frame.groupby("group", observed=True):
        lw = part["long_wait"].sum()
        rows.append({
            column: g,
            "listings": len(part),
            "long_wait_rate": part["long_wait"].mean(),
            "flag_rate": part["flagged"].mean(),
            "recall": (part["flagged"] & part["long_wait"]).sum() / lw if lw else np.nan,
            "precision": (part["flagged"] & part["long_wait"]).sum() / part["flagged"].sum()
            if part["flagged"].sum() else np.nan,
        })
    return pd.DataFrame(rows)