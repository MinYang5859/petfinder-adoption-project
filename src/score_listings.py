"""Create a ranked review list for rescue staff (the project's working product).

Run from the repository root:
    python src/score_listings.py data/sample/example_listings.csv --capacity 3

Input: a CSV with the columns listed in data/README.md (one row per listing).
Output: outputs/review_list.csv ranked by estimated chance of a long wait,
with the top --capacity rows marked review_now=True.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd

from petfinder import config
from petfinder.data import DataValidationError
from petfinder.scoring import score_listings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("listings_csv", type=Path)
    parser.add_argument("--capacity", type=int, default=None,
                        help="number of listings staff can review now (default: 20%% of rows)")
    parser.add_argument("--out", type=Path, default=config.OUTPUT_DIR / "review_list.csv")
    args = parser.parse_args()

    listings = pd.read_csv(args.listings_csv)
    capacity = args.capacity if args.capacity is not None else max(1, round(config.REVIEW_SHARE * len(listings)))
    card = json.loads(config.MODEL_CARD_PATH.read_text())
    model = joblib.load(config.MODEL_PATH)
    try:
        ranked = score_listings(model, listings, capacity=capacity,
                                high_threshold=card["high_priority_threshold"])
    except DataValidationError as err:
        print(f"Input problem: {err}")
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(args.out, index=False)
    with pd.option_context("display.width", 160, "display.max_colwidth", 45):
        print(ranked.to_string(index=False))
    print(f"\n{ranked['review_now'].sum()} listings marked for review. Saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())