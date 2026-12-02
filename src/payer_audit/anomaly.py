"""Unsupervised D01 detectors and validation-frozen score normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline

from payer_audit.preprocessing import build_preprocessor


@dataclass
class EmpiricalPercentileMap:
    """Monotone empirical CDF learned on validation anomaly scores."""

    sorted_reference: np.ndarray | None = None

    def fit(self, values: Any) -> "EmpiricalPercentileMap":
        data = np.asarray(values, dtype=np.float64).reshape(-1)
        if not len(data) or not np.isfinite(data).all():
            raise ValueError("Percentile normalization needs non-empty finite validation scores.")
        self.sorted_reference = np.sort(data, kind="stable")
        return self

    def transform(self, values: Any) -> np.ndarray:
        if self.sorted_reference is None:
            raise RuntimeError("Percentile map must be fit on validation scores before transform.")
        data = np.asarray(values, dtype=np.float64).reshape(-1)
        if not np.isfinite(data).all():
            raise ValueError("Anomaly scores to normalize must be finite.")
        return np.searchsorted(self.sorted_reference, data, side="right").astype(np.float64) / len(self.sorted_reference)

    def to_dict(self) -> dict[str, Any]:
        if self.sorted_reference is None:
            raise RuntimeError("Percentile map is not fitted.")
        return {"method": "empirical_validation_cdf", "reference_count": int(len(self.sorted_reference)),
                "sorted_reference": self.sorted_reference.tolist(),
                "interpretation": "higher means more anomalous; not a calibrated fraud probability"}


def build_anomaly_pipelines(
    feature_columns: list[str],
    *,
    random_state: int = 42,
    isolation_forest_n_estimators: int = 200,
    isolation_forest_contamination: str | float = "auto",
    lof_n_neighbors: int = 20,
) -> dict[str, Pipeline]:
    """Create preprocessor-plus-detector Pipelines, not yet fitted."""
    if not feature_columns:
        raise ValueError("At least one feature is required for anomaly detection.")
    if isolation_forest_n_estimators < 1 or lof_n_neighbors < 1:
        raise ValueError("Anomaly detector tree and neighbor counts must be positive.")
    return {
        "isolation_forest": Pipeline([
            ("preprocessor", build_preprocessor(feature_columns, scale_numeric=True)),
            ("detector", IsolationForest(n_estimators=isolation_forest_n_estimators,
                                          contamination=isolation_forest_contamination,
                                          random_state=random_state, n_jobs=1)),
        ]),
        "lof_novelty": Pipeline([
            ("preprocessor", build_preprocessor(feature_columns, scale_numeric=True)),
            ("detector", LocalOutlierFactor(n_neighbors=lof_n_neighbors, novelty=True, n_jobs=1)),
        ]),
    }


def oriented_anomaly_score(pipeline: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Return score_samples with sign reversed: larger values are more anomalous."""
    transformed = pipeline.named_steps["preprocessor"].transform(frame)
    raw = pipeline.named_steps["detector"].score_samples(transformed)
    return -np.asarray(raw, dtype=np.float64)


def fit_ensemble_normalizers(
    validation_if_scores: Any,
    validation_lof_scores: Any,
) -> tuple[EmpiricalPercentileMap, EmpiricalPercentileMap]:
    return (
        EmpiricalPercentileMap().fit(validation_if_scores),
        EmpiricalPercentileMap().fit(validation_lof_scores),
    )


def combine_anomaly_scores(
    if_scores: Any,
    lof_scores: Any,
    if_normalizer: EmpiricalPercentileMap,
    lof_normalizer: EmpiricalPercentileMap,
    *,
    if_weight: float = 0.5,
    lof_weight: float = 0.5,
) -> pd.DataFrame:
    if_raw = np.asarray(if_scores, dtype=np.float64).reshape(-1)
    lof_raw = np.asarray(lof_scores, dtype=np.float64).reshape(-1)
    if len(if_raw) != len(lof_raw):
        raise ValueError("Isolation Forest and LOF score counts differ.")
    if not np.isclose(if_weight + lof_weight, 1.0) or min(if_weight, lof_weight) < 0:
        raise ValueError("Anomaly ensemble weights must be non-negative and sum to one.")
    if_norm = if_normalizer.transform(if_raw)
    lof_norm = lof_normalizer.transform(lof_raw)
    return pd.DataFrame({
        "isolation_forest_raw_score": if_raw,
        "lof_raw_score": lof_raw,
        "isolation_forest_normalized_score": if_norm,
        "lof_normalized_score": lof_norm,
        "ensemble_score": float(if_weight) * if_norm + float(lof_weight) * lof_norm,
    })
