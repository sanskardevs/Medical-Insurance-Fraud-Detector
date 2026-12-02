"""Supervised provider-level D01 baseline pipelines."""

from __future__ import annotations

from typing import Sequence

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from payer_audit.preprocessing import build_preprocessor


def build_provider_classifiers(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str] = (),
    *,
    random_state: int = 42,
    logistic_class_weight: str | dict[int, float] | None = "balanced",
    logistic_max_iter: int = 1000,
) -> dict[str, Pipeline]:
    """Return the blueprint's Logistic Regression and HistGradientBoosting models."""
    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)
    return {
        "logistic_regression": Pipeline([
            ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=True)),
            ("classifier", LogisticRegression(class_weight=logistic_class_weight,
                                                max_iter=logistic_max_iter,
                                                random_state=random_state)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("preprocessor", build_preprocessor(numeric_features, categorical_features, scale_numeric=False)),
            ("classifier", HistGradientBoostingClassifier(random_state=random_state)),
        ]),
    }
