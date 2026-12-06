"""Model definitions. Every model is a Pipeline: raw listing rows in, class out."""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config
from .features import final_feature_step, p2_feature_step


def majority_baseline() -> Pipeline:
    return Pipeline([
        ("features", p2_feature_step),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])


def p2_decision_tree() -> Pipeline:
    """Exact P2 model: 4 features, depth 4."""
    return Pipeline([
        ("features", p2_feature_step),
        ("model", DecisionTreeClassifier(max_depth=4, random_state=config.RANDOM_STATE)),
    ])


def expanded_decision_tree() -> Pipeline:
    return Pipeline([
        ("features", final_feature_step),
        ("model", DecisionTreeClassifier(random_state=config.RANDOM_STATE)),
    ])


def random_forest() -> Pipeline:
    return Pipeline([
        ("features", final_feature_step),
        ("model", RandomForestClassifier(
            n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1
        )),
    ])


# Small, explainable tuning grids searched with GroupKFold on the training rescuers.
PARAM_GRIDS = {
    "Decision Tree (expanded)": {
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__min_samples_leaf": [20, 50, 100],
    },
    "Random Forest (expanded)": {
        "model__min_samples_leaf": [5, 10, 20],
        "model__max_features": ["sqrt", 0.5],
    },
}

CANDIDATES = {
    "Majority baseline": majority_baseline,
    "P2 Decision Tree (4 features)": p2_decision_tree,
    "Decision Tree (expanded)": expanded_decision_tree,
    "Random Forest (expanded)": random_forest,
}