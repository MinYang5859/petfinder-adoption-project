"""Train, compare and save the final model.

Run from the repository root:
    python src/train.py

Needs data/raw/train.csv (see data/README.md). Writes:
    artifacts/model.joblib, artifacts/model_card.json, artifacts/reference_profile.json
    outputs/metrics.json, outputs/model_comparison.csv, outputs/subgroup_check.csv
    figures/final_*.png
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score

from petfinder import config, figures
from petfinder.data import group_train_test_split, load_listings
from petfinder.evaluation import (
    class_confusion, long_wait_score, multiclass_metrics, recall_at_review_share,
    rescuer_bootstrap, review_list_metrics, simple_rule_score, subgroup_review_table,
)
from petfinder.models import CANDIDATES, PARAM_GRIDS
from petfinder.monitoring import build_reference_profile, save_json


def main() -> None:
    start = time.time()
    data = load_listings()
    train, test = group_train_test_split(data)
    X_train, y_train, g_train = train, train[config.TARGET], train[config.GROUP]
    X_test, y_test = test, test[config.TARGET]
    print(f"Listings: {len(data):,} | train {len(train):,} | test {len(test):,} | "
          f"shared rescuers: {len(set(train[config.GROUP]) & set(test[config.GROUP]))}")

    # ---------------------------------------------------------------- fit candidates
    fitted, tuning = {}, {}
    cv = GroupKFold(n_splits=config.CV_FOLDS)
    for name, build in CANDIDATES.items():
        model = build()
        if name in PARAM_GRIDS:
            search = GridSearchCV(model, PARAM_GRIDS[name], cv=cv,
                                  scoring=recall_at_review_share, n_jobs=-1)
            search.fit(X_train, y_train, groups=g_train)
            model = search.best_estimator_
            tuning[name] = {
                "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
                "cv_recall_at_20pct": round(float(search.best_score_), 4),
            }
            print(f"{name}: best {tuning[name]}")
        else:
            model.fit(X_train, y_train)
        fitted[name] = model

    # CV score of the untuned P2 tree for a like-for-like selection table.
    p2_cv = cross_val_score(CANDIDATES["P2 Decision Tree (4 features)"](), X_train, y_train,
                            groups=g_train, cv=cv, scoring=recall_at_review_share)
    tuning["P2 Decision Tree (4 features)"] = {"best_params": {"max_depth": 4},
                                               "cv_recall_at_20pct": round(float(p2_cv.mean()), 4)}

    # Pre-specified selection rule: highest cross-validated recall at 20% review share.
    final_name = max(tuning, key=lambda k: tuning[k]["cv_recall_at_20pct"])
    final_model = fitted[final_name]
    print(f"Selected by cross-validation: {final_name}")

    # ---------------------------------------------------------------- held-out evaluation
    rows, scores = [], {}
    for name, model in fitted.items():
        pred = model.predict(X_test)
        row = {"approach": name, **multiclass_metrics(y_test, pred)}
        if name != "Majority baseline":
            scores[name] = long_wait_score(model, X_test)
            row.update({f"review_{k}": v for k, v in review_list_metrics(y_test, scores[name]).items()})
        rows.append(row)
    scores["Simple rule (fewest photos, oldest)"] = simple_rule_score(X_test)
    rule = review_list_metrics(y_test, scores["Simple rule (fewest photos, oldest)"])
    rows.append({"approach": "Simple rule (fewest photos, oldest)",
                 **{f"review_{k}": v for k, v in rule.items()}})
    comparison = pd.DataFrame(rows)

    # Sensitivity to review capacity.
    sensitivity = {name: {f"{s:.0%}": review_list_metrics(y_test, sc, s) for s in config.REVIEW_SHARES_REPORTED}
                   for name, sc in scores.items()}

    # Uncertainty: rescuer-level bootstrap for the final model and the gain over P2.
    yt = y_test.to_numpy()
    s_final, s_p2 = scores[final_name], scores["P2 Decision Tree (4 features)"]
    ci_final = rescuer_bootstrap(test, lambda i: review_list_metrics(yt[i], s_final[i])["recall"])
    ci_gain = rescuer_bootstrap(test, lambda i: review_list_metrics(yt[i], s_final[i])["recall"]
                                - review_list_metrics(yt[i], s_p2[i])["recall"])
    print(f"Final recall@20% 95% CI {ci_final}, gain vs P2 CI {ci_gain}")

    # Subgroup check (pet type and age group).
    test_groups = test.assign(
        PetType=test["Type"].map({1: "Dog", 2: "Cat"}),
        AgeGroup=pd.cut(test["Age"], [-1, 5, 11, 35, 83, np.inf],
                        labels=["0-5 m", "6-11 m", "12-35 m", "36-83 m", "84+ m"]),
    )
    subgroup = pd.concat([
        subgroup_review_table(test_groups, s_final, "PetType").rename(columns={"PetType": "group"}).assign(by="Pet type"),
        subgroup_review_table(test_groups, s_final, "AgeGroup").rename(columns={"AgeGroup": "group"}).assign(by="Age group"),
    ])

    # Permutation importance on held-out listings (raw input columns).
    perm = permutation_importance(final_model, X_test[config.REQUIRED_INPUT_COLUMNS], y_test,
                                  scoring=recall_at_review_share, n_repeats=10,
                                  random_state=config.RANDOM_STATE, n_jobs=-1)
    importance = pd.DataFrame({"feature": config.REQUIRED_INPUT_COLUMNS,
                               "importance": perm.importances_mean, "std": perm.importances_std}
                              ).sort_values("importance", ascending=False)

    # ---------------------------------------------------------------- figures
    bar_rows = comparison.dropna(subset=["review_recall"]).rename(columns={
        "review_recall": "recall", "review_long_wait_caught": "long_wait_caught",
        "review_long_wait_total": "long_wait_total"})
    bar_rows = pd.concat([bar_rows, pd.DataFrame([{
        "approach": "Random review", "recall": config.REVIEW_SHARE,
        "long_wait_caught": int(round(config.REVIEW_SHARE * rule["long_wait_total"])),
        "long_wait_total": rule["long_wait_total"]}])])
    figures.review_list_bar(bar_rows)
    shares = np.linspace(0, 1, 101)
    curves = {n: (shares, np.array([review_list_metrics(yt, scores[n], s)["recall"] for s in shares]))
              for n in [final_name, "P2 Decision Tree (4 features)", "Simple rule (fewest photos, oldest)"]}
    curves["Random review"] = (shares, shares)
    figures.capacity_curve(curves)
    final_matrix = class_confusion(y_test, final_model.predict(X_test))
    figures.confusion(final_matrix, f"{final_name}: held-out confusion matrix", "final_confusion_matrix.png")
    figures.confusion(class_confusion(y_test, fitted["P2 Decision Tree (4 features)"].predict(X_test)),
                      "P2 Decision Tree: held-out confusion matrix", "p2_decision_tree_confusion_matrix.png")
    figures.importance_bar(importance)

    # ---------------------------------------------------------------- save artifact
    # No refit on all data: the saved model is the one evaluated above (trained on the 80% training rescuers),
    # so every reported number describes exactly the artifact that is handed off.
    final_review = review_list_metrics(y_test, s_final)
    order = np.sort(s_final)[::-1]
    high_threshold = float(order[final_review["n_reviewed"] - 1])

    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, config.MODEL_PATH, compress=3)

    sample = pd.read_csv(config.SAMPLE_CSV)
    sample_pred = final_model.predict(sample).tolist()
    sample_scores = [round(float(s), 6) for s in long_wait_score(final_model, sample)]

    card = {
        "model_name": final_name,
        "estimator": type(final_model.named_steps["model"]).__name__,
        "parameters": tuning[final_name]["best_params"],
        "trained_on": f"{len(train):,} listings from {train[config.GROUP].nunique():,} rescuers (80% of rescuer groups, random_state=42)",
        "input_columns": config.REQUIRED_INPUT_COLUMNS,
        "model_features": config.FINAL_FEATURES,
        "output": {"predict": "AdoptionSpeed class 0-4", "class_labels": config.CLASS_LABELS,
                   "long_wait_score": "predicted probability of class 4 (not adopted after 100 days)"},
        "review_share": config.REVIEW_SHARE,
        "high_priority_threshold": round(high_threshold, 6),
        "heldout_metrics": {**multiclass_metrics(y_test, final_model.predict(X_test)),
                            "review_list_at_20pct": final_review},
        "sample_check": {"file": "data/sample/example_listings.csv",
                         "expected_predictions": sample_pred, "expected_long_wait_scores": sample_scores},
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "joblib": joblib.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    save_json(card, config.MODEL_CARD_PATH)
    profile = build_reference_profile(train, final_model, high_threshold, final_review["recall"])
    save_json(profile, config.REFERENCE_PROFILE_PATH)

    # ---------------------------------------------------------------- metrics files
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    comparison.to_csv(config.OUTPUT_DIR / "model_comparison.csv", index=False)
    subgroup.to_csv(config.OUTPUT_DIR / "subgroup_check.csv", index=False)
    importance.to_csv(config.OUTPUT_DIR / "feature_importance.csv", index=False)
    metrics = {
        "split": {"train_rows": len(train), "test_rows": len(test),
                  "train_rescuers": int(train[config.GROUP].nunique()),
                  "test_rescuers": int(test[config.GROUP].nunique())},
        "tuning": tuning, "selected_model": final_name,
        "comparison": comparison.to_dict(orient="records"),
        "capacity_sensitivity": sensitivity,
        "final_recall_at_20pct_ci95": ci_final, "gain_vs_p2_ci95": ci_gain,
        "final_confusion_matrix": final_matrix.tolist(),
        "high_priority_threshold": high_threshold,
    }
    (config.OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    print("\nHeld-out comparison:")
    cols = ["approach", "accuracy", "macro_f1", "qwk", "review_recall", "review_precision"]
    print(comparison[cols].round(4).to_string(index=False))
    print(f"\nSaved model: {config.MODEL_PATH.relative_to(config.PROJECT_ROOT)}")
    print(f"Sample predictions: {sample_pred}")
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()