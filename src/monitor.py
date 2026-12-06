"""Check a new batch of listings for data drift and review-list quality (MLOps).

Run from the repository root:
    python src/monitor.py path/to/new_listings.csv            # one batch
    python src/monitor.py --demo                               # reproducible evidence (needs train.csv)

--demo checks two batches: the held-out test rescuers (expected OK) and a
simulated shifted copy of them (expected INVESTIGATE). Reports are written to
outputs/monitoring/ and each check is appended to outputs/monitoring/monitoring_log.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd

from petfinder import config
from petfinder.data import group_train_test_split, load_listings
from petfinder.monitoring import append_log, check_batch, save_json

MON_DIR = config.OUTPUT_DIR / "monitoring"


def simulate_shift(batch: pd.DataFrame, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Simulated problem feed: photos missing for 40% of listings and ages entered in weeks."""
    rng = np.random.default_rng(seed)
    shifted = batch.copy()
    lost = rng.random(len(shifted)) < 0.40
    shifted.loc[lost, "PhotoAmt"] = 0
    shifted["Age"] = shifted["Age"] * 4
    return shifted


def run(batch: pd.DataFrame, name: str, model, profile) -> dict:
    report = check_batch(batch, model, profile, batch_name=name)
    save_json(report, MON_DIR / f"report_{name}.json")
    append_log(report, MON_DIR / "monitoring_log.csv")
    print(f"\n[{report['status']}] {name}: {report['rows']} rows")
    for reason in report["reasons"]:
        print("   -", reason)
    if "recall_at_share" in report:
        print(f"   review-list recall {report['recall_at_share']:.1%} "
              f"(held-out reference {report['reference_recall_at_share']:.1%})")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch_csv", nargs="?", type=Path)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    model = joblib.load(config.MODEL_PATH)
    profile = json.loads(config.REFERENCE_PROFILE_PATH.read_text())

    if args.demo:
        _, test = group_train_test_split(load_listings())
        run(test, "heldout_rescuers", model, profile)
        run(simulate_shift(test), "simulated_shift", model, profile)
    elif args.batch_csv:
        run(pd.read_csv(args.batch_csv), args.batch_csv.stem, model, profile)
    else:
        parser.error("give a CSV path or --demo")
    print(f"\nLog: {MON_DIR / 'monitoring_log.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())