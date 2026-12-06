"""Report figures. One consistent style: thin marks, recessive grid, fixed colors."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

# Fixed color per approach (color follows the approach in every figure).
COLORS = {
    "Random Forest (expanded)": "#257de0",
    "Decision Tree (expanded)": "#00b894",
    "P2 Decision Tree (4 features)": "#f47230",
    "Simple rule (fewest photos, oldest)": "#6a4ce2",
    "Random review": "#9a9a9a",
}
TEXT = "#191919"
MUTED = "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.titleweight": "bold", "axes.titlesize": 12, "axes.axisbelow": True,
})


def _save(fig, name: str) -> Path:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURE_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def review_list_bar(rows: pd.DataFrame) -> Path:
    """Long-wait listings caught when reviewing 20% of held-out listings."""
    rows = rows.sort_values("recall")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(rows))
    colors = [COLORS.get(n, "#9a9a9a") for n in rows["approach"]]
    ax.barh(y, rows["recall"] * 100, color=colors, height=0.55)
    for yi, (_, r) in zip(y, rows.iterrows()):
        ax.text(r["recall"] * 100 + 0.8, yi,
                f"{r['recall']:.1%}  ({int(r['long_wait_caught'])} of {int(r['long_wait_total'])})",
                va="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, rows["approach"])
    ax.set_xlim(0, max(rows["recall"]) * 100 + 18)
    ax.set_xlabel("Share of long-wait listings on the review list (%)")
    ax.set_title(f"Reviewing the top {config.REVIEW_SHARE:.0%} of held-out listings", loc="left")
    ax.grid(axis="y", visible=False)
    return _save(fig, "final_review_list_comparison.png")


def capacity_curve(curves: dict[str, tuple[np.ndarray, np.ndarray]]) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for name, (share, recall) in curves.items():
        style = "--" if name == "Random review" else "-"
        ax.plot(share * 100, recall * 100, style, lw=2, color=COLORS.get(name, "#9a9a9a"), label=name)
    ax.axvline(config.REVIEW_SHARE * 100, color="#bbbbbb", lw=1)
    ax.text(config.REVIEW_SHARE * 100 + 1, 4, "planning capacity (20%)", color=MUTED, fontsize=8)
    ax.set_xlabel("Share of listings staff review (%)")
    ax.set_ylabel("Long-wait listings caught (%)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_title("More review time catches more long-wait listings", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return _save(fig, "final_capacity_curve.png")


def confusion(matrix: np.ndarray, title: str, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.imshow(matrix, cmap="Blues")
    ax.grid(False)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            ax.text(j, i, f"{v:d}", ha="center", va="center",
                    color="white" if v > matrix.max() * 0.55 else TEXT, fontsize=9)
    ax.set_xticks(range(5), config.CLASSES); ax.set_yticks(range(5), config.CLASSES)
    ax.set_xlabel("Predicted AdoptionSpeed"); ax.set_ylabel("Actual AdoptionSpeed")
    ax.set_title(title, loc="left")
    return _save(fig, name)


def importance_bar(imp: pd.DataFrame, top: int = 10) -> Path:
    imp = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(imp["feature"], imp["importance"] * 100, xerr=imp["std"] * 100,
            color="#257de0", height=0.55, error_kw={"ecolor": "#999999", "lw": 1})
    ax.set_xlabel("Drop in review-list recall when the field is shuffled (percentage points)")
    ax.set_title("Which listing details the final model relies on", loc="left")
    ax.grid(axis="y", visible=False)
    return _save(fig, "final_feature_importance.png")