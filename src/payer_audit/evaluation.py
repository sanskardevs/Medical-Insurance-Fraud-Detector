"""Validation-only threshold selection and grain-aware model metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_f1_threshold(y_true: Any, scores: Any) -> dict[str, Any]:
    """Select the maximum-F1 threshold using validation labels and scores only."""
    y = np.asarray(y_true, dtype=np.int8).reshape(-1)
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(score) or len(y) == 0:
        raise ValueError("Threshold selection needs equally sized, non-empty labels and scores.")
    if not np.isfinite(score).all():
        raise ValueError("Threshold scores must be finite.")
    precision, recall, thresholds = precision_recall_curve(y, score)
    if len(thresholds) == 0:
        threshold = float(score[0])
        pred = score >= threshold
        f1 = float(f1_score(y, pred, zero_division=0))
        return {"threshold": threshold, "selection_metric": "validation_f1", "validation_f1": f1,
                "validation_review_rate": float(np.mean(pred)), "candidate_thresholds": 1}
    p = precision[:-1]
    r = recall[:-1]
    f1_values = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    best = np.flatnonzero(np.isclose(f1_values, np.nanmax(f1_values), rtol=0, atol=1e-12))
    # Resolve tied F1 toward the higher, more conservative review threshold.
    best_index = int(best[np.argmax(thresholds[best])])
    threshold = float(thresholds[best_index])
    selected = score >= threshold
    return {
        "threshold": threshold,
        "selection_metric": "validation_f1",
        "validation_f1": float(f1_values[best_index]),
        "validation_review_rate": float(np.mean(selected)),
        "candidate_thresholds": int(len(thresholds)),
        "tie_break": "highest threshold among equal maximum-F1 candidates",
    }


def evaluate_binary_scores(
    y_true: Any,
    scores: Any,
    *,
    threshold: float,
    review_budget_fraction: float = 0.10,
) -> dict[str, Any]:
    """Compute ranking and frozen-threshold metrics at one observation grain."""
    y = np.asarray(y_true, dtype=np.int8).reshape(-1)
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(score) or len(y) == 0:
        raise ValueError("Evaluation needs equally sized, non-empty labels and scores.")
    if not np.isfinite(score).all():
        raise ValueError("Evaluation scores must be finite.")
    pred = score >= float(threshold)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    positives = int(y.sum())
    try:
        auc = float(roc_auc_score(y, score)) if np.unique(y).size == 2 else math.nan
    except ValueError:
        auc = math.nan
    ap = float(average_precision_score(y, score)) if positives else math.nan
    k = max(1, int(math.ceil(len(y) * review_budget_fraction)))
    top_idx = np.argsort(-score, kind="stable")[:k]
    top_hits = int(y[top_idx].sum())
    return {
        "sample_count": int(len(y)),
        "positive_support": positives,
        "prevalence": float(y.mean()),
        "average_precision": ap,
        "roc_auc": auc,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else math.nan,
        "threshold": float(threshold),
        "review_count": int(pred.sum()),
        "review_rate": float(pred.mean()),
        "precision_at_k": float(top_hits / k),
        "recall_at_k": float(top_hits / positives) if positives else math.nan,
        "k": k,
        "k_definition": f"top {review_budget_fraction:.0%} of observations (ceil; minimum 1)",
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "confusion_matrix_order": ["negative", "positive"],
        "average_precision_definition": "non-interpolated average precision; distinct from trapezoidal PR-AUC",
    }


def aggregate_line_scores_to_claim(
    line_scores: pd.DataFrame,
    *,
    score_column: str,
    label_column: str,
) -> pd.DataFrame:
    """Aggregate line-level scores with max and labels with any-positive logic."""
    required = {"claim_id", score_column, label_column}
    missing = sorted(required - set(line_scores.columns))
    if missing:
        raise ValueError(f"Line-to-claim aggregation is missing columns: {missing}")
    line_keys = (["source"] if "source" in line_scores.columns else []) + ["claim_id", "line_id"]
    if "line_id" in line_scores and line_scores.duplicated(line_keys).any():
        raise ValueError("Line-level input contains duplicate claim/line keys.")
    group_keys = (["source"] if "source" in line_scores.columns else []) + ["claim_id"]
    return (
        line_scores.groupby(group_keys, as_index=False, sort=False)
        .agg(**{
            score_column: (score_column, "max"),
            label_column: (label_column, "max"),
            "line_count": (label_column, "size"),
        })
    )
