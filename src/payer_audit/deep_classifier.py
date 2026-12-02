"""Small reusable PyTorch MLP and leakage-aware evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # Keep PyTorch an optional install for Units I–IV.
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - depends on the selected environment
    torch = None
    nn = None


if nn is not None:
    class ProviderMLP(nn.Module):
        """A compact provider-level classifier returning unscaled logits."""

        def __init__(self, input_dim: int, dropout: float = 0.2) -> None:
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, values):
            return self.network(values).squeeze(-1)
else:
    class ProviderMLP:  # pragma: no cover - exercised only without the extra
        def __init__(self, *_: Any, **__: Any) -> None:
            raise ImportError("Install payer-audit[unit5-neural] to use ProviderMLP.")


def make_preprocessor() -> Pipeline:
    """Return train-fit median imputation and standardization."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])


def assemble_trackc_features(
    amount_features: pd.DataFrame,
    historical_graph: pd.DataFrame,
    provider_groups: pd.DataFrame,
    ring_labels: pd.DataFrame,
    provider_roster: pd.DataFrame,
    *,
    historical_cutoff: str = "2025-05-31",
) -> pd.DataFrame:
    """Join source-local feature tables and attach generator-defined ring labels.

    The simulator writes an explicit membership table containing its selected
    members. The generator assigns all remaining providers in the finite roster
    to no ring; these zeros are simulator labels, not real-world negatives.
    """
    for frame, key, label in (
        (amount_features, "provider_id", "amount features"),
        (historical_graph, "provider_id", "graph features"),
        (provider_groups, "provider_id", "provider groups"),
        (provider_roster, "provider_id", "provider roster"),
    ):
        if key not in frame or frame[key].duplicated().any():
            raise ValueError(f"{label} must contain one row per provider_id.")
    required_labels = {"provider_id", "ring_id", "is_ring_member"}
    if not required_labels.issubset(ring_labels.columns):
        raise ValueError(f"Ring labels need columns {sorted(required_labels)}.")
    if ring_labels["provider_id"].duplicated().any() or not ring_labels["is_ring_member"].eq(1).all():
        raise ValueError("This simulation's explicit membership table must contain unique positive members.")
    roster_ids = set(provider_roster.provider_id.astype(str))
    group_ids = set(provider_groups.provider_id.astype(str))
    if roster_ids != group_ids or set(ring_labels.provider_id.astype(str)) - roster_ids:
        raise ValueError("Ring labels, provider roster, and group manifest do not share one provider universe.")
    joined_labels = ring_labels.merge(provider_groups, on="provider_id", how="left", validate="one_to_one")
    if joined_labels.groupby("ring_id").partition.nunique().gt(1).any():
        raise ValueError("A synthetic ring crosses provider-group partitions.")
    if not joined_labels.ring_id.eq(joined_labels.group_key).all():
        raise ValueError("Ring identifiers do not match the existing ring-group keys.")
    if "input_label_fields" not in historical_graph or historical_graph.input_label_fields.fillna(True).astype(bool).any():
        raise ValueError("Historical graph feature table indicates label fields were used.")
    asof = pd.to_datetime(historical_graph.feature_asof, errors="coerce")
    if asof.isna().any() or (asof > pd.Timestamp(historical_cutoff)).any():
        raise ValueError("Historical graph features exceed the frozen cutoff.")
    graph_columns = [
        "provider_id", "graph_degree", "encounter_count", "shared_patient_count",
        "peer_provider_count", "mean_patient_degree", "max_patient_degree",
        "shared_patient_ratio", "snapshot", "feature_asof",
    ]
    missing = sorted(set(graph_columns) - set(historical_graph.columns))
    if missing:
        raise ValueError(f"Historical graph features lack required fields: {missing}")
    if not historical_graph.snapshot.eq("historical_train_only").all():
        raise ValueError("Track C requires the historical train-only graph snapshot.")
    result = (
        provider_roster[["provider_id"]]
        .merge(amount_features, on="provider_id", how="left", validate="one_to_one")
        .merge(historical_graph[graph_columns], on="provider_id", how="left", validate="one_to_one")
        .merge(provider_groups, on="provider_id", how="left", validate="one_to_one")
    )
    if result["partition"].isna().any() or result["snapshot"].isna().any():
        raise ValueError("Track C features or split assignments are missing for roster providers.")
    labels = ring_labels.set_index("provider_id").is_ring_member
    result["ring_member"] = result.provider_id.map(labels).fillna(0).astype("int8")
    result["ring_label_provenance"] = np.where(
        result.ring_member.eq(1), "explicit synthetic billing_ring_labels.parquet membership",
        "generator-defined roster complement; synthetic non-member only",
    )
    if result.groupby("group_key").partition.nunique().gt(1).any():
        raise ValueError("A provider group appears in multiple partitions.")
    return result


def training_positive_class_weight(labels: Any) -> float:
    """Compute BCEWithLogitsLoss positive weight from training labels only."""
    y = np.asarray(labels, dtype=np.int64)
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("Training labels must contain both classes.")
    return negatives / positives


def select_review_threshold(labels: Any, scores: Any) -> float:
    """Select a threshold on validation data by F1; break ties toward fewer reviews."""
    y = np.asarray(labels, dtype=np.int64)
    score = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or score.ndim != 1 or len(y) != len(score) or not len(y):
        raise ValueError("labels and scores must be non-empty one-dimensional arrays of equal length.")
    if not np.isfinite(score).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Threshold inputs must be finite scores and binary labels.")
    precision, recall, thresholds = precision_recall_curve(y, score)
    if not len(thresholds):
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best = np.flatnonzero(np.isclose(f1, np.max(f1), rtol=0, atol=1e-12))
    return float(np.max(thresholds[best]))


def evaluate_binary_scores(labels: Any, scores: Any, threshold: float) -> dict[str, Any]:
    """Evaluate held-out scores without refitting a threshold."""
    y = np.asarray(labels, dtype=np.int64)
    score = np.asarray(scores, dtype=np.float64)
    if len(y) != len(score) or not len(y):
        raise ValueError("labels and scores must be non-empty and have equal length.")
    predicted = (score >= float(threshold)).astype(np.int64)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    try:
        auc = float(roc_auc_score(y, score))
    except ValueError:
        auc = float("nan")
    return {
        "test_support": int(len(y)),
        "positive_support": int(y.sum()),
        "positive_prevalence": float(np.mean(y)),
        "average_precision": float(average_precision_score(y, score)) if y.sum() else float("nan"),
        "roc_auc": auc,
        "threshold": float(threshold),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "review_count": int(predicted.sum()),
        "review_rate": float(np.mean(predicted)),
        "confusion_matrix": matrix.astype(int).tolist(),
        "confusion_tn": int(matrix[0, 0]),
        "confusion_fp": int(matrix[0, 1]),
        "confusion_fn": int(matrix[1, 0]),
        "confusion_tp": int(matrix[1, 1]),
    }


def fit_classifier(
    train_x: Any,
    train_y: Any,
    validation_x: Any,
    validation_y: Any,
    *,
    seed: int = 31415,
    max_epochs: int = 30,
    patience: int = 6,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
) -> tuple[Any, list[dict[str, float]], dict[str, Any]]:
    """Fit an MLP with training-derived class weight and validation early stopping."""
    if torch is None or nn is None:
        raise ImportError("Install payer-audit[unit5-neural] to train the PyTorch classifier.")
    from torch.utils.data import DataLoader, TensorDataset

    x_train = np.asarray(train_x, dtype=np.float32)
    x_valid = np.asarray(validation_x, dtype=np.float32)
    y_train = np.asarray(train_y, dtype=np.float32)
    y_valid = np.asarray(validation_y, dtype=np.float32)
    if x_train.ndim != 2 or x_valid.ndim != 2 or x_train.shape[1] != x_valid.shape[1]:
        raise ValueError("Train and validation features must be compatible two-dimensional arrays.")
    pos_weight_value = training_positive_class_weight(y_train)
    torch.manual_seed(seed)
    if hasattr(torch, "set_num_threads"):
        torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    model = ProviderMLP(x_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32))
    valid_x_tensor = torch.from_numpy(x_valid)
    valid_y_tensor = torch.from_numpy(y_valid)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses: list[float] = []
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_fn(model(valid_x_tensor), valid_y_tensor).cpu())
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": float(epoch), "loss": train_loss, "validation_loss": validation_loss})
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("Classifier training did not produce a finite validation loss.")
    model.load_state_dict(best_state)
    model.eval()
    return model, history, {
        "seed": seed,
        "max_epochs": max_epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "early_stopping_patience": patience,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "positive_class_weight_from_train": pos_weight_value,
        "architecture": [x_train.shape[1], 64, 32, 1],
        "dropout": 0.2,
    }


def predict_classifier(model: Any, values: Any, *, batch_size: int = 4096) -> np.ndarray:
    if torch is None:
        raise ImportError("Install payer-audit[unit5-neural] to score the PyTorch classifier.")
    x = np.asarray(values, dtype=np.float32)
    model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            logits = model(torch.from_numpy(x[start : start + batch_size]))
            scores.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)
