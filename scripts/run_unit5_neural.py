#!/usr/bin/env python3
"""Train the bounded Unit V Keras and PyTorch experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "payer-audit-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "payer-audit-cache"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from payer_audit.autoencoder import (
    build_autoencoder,
    choose_and_evaluate_threshold,
    fit_autoencoder,
    reconstruction_error,
)
from payer_audit.deep_classifier import (
    ProviderMLP,
    assemble_trackc_features,
    evaluate_binary_scores,
    fit_classifier,
    make_preprocessor,
    predict_classifier,
    select_review_threshold,
)


AMOUNT_FEATURES = [
    "claim_line_count", "claim_count", "total_billed_usd", "service_unit_count",
    "charge_per_service_usd", "lines_per_claim", "provider_procedure_cell_count",
    "mean_cell_charge_per_service_usd", "max_cell_charge_per_service_usd",
]
PEER_FEATURES = [
    "supported_peer_cell_count", "mean_peer_z_score", "mean_absolute_peer_z_score",
    "mean_peer_support_count", "peer_supported_fraction",
]
GRAPH_FEATURES = [
    "graph_degree", "encounter_count", "shared_patient_count", "peer_provider_count",
    "mean_patient_degree", "max_patient_degree", "shared_patient_ratio",
]
RANDOM_SEED = 31415


def _json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot JSON encode {type(value).__name__}.")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default, allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _test_rows(frame: pd.DataFrame, feature_columns: list[str], target: str, identifier: str):
    partitions = {name: frame.loc[frame.partition.eq(name)].copy() for name in ("train", "validation", "test")}
    if any(rows.empty for rows in partitions.values()):
        raise ValueError("Train, validation, and test partitions must all be present.")
    if any(not rows[target].isin([0, 1]).all() for rows in partitions.values()):
        raise ValueError("Each partition must contain binary labels.")
    if any(rows[target].nunique() < 2 for rows in partitions.values()):
        raise ValueError("Each partition must contain both positive and negative targets.")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if set(partitions[left][identifier]) & set(partitions[right][identifier]):
            raise ValueError(f"{identifier} appears in multiple partitions.")
    for part in partitions.values():
        part.loc[:, feature_columns] = part[feature_columns].replace([np.inf, -np.inf], np.nan)
    return partitions


def _load_d01(root: Path):
    features_path = root / "data/processed/unit2/main/provider_features/D01_labeled_provider_features.parquet"
    split_path = root / "data/splits/D01_labeled_provider_splits.csv"
    features = pd.read_parquet(features_path)
    splits = pd.read_csv(split_path)
    if features.provider_id.duplicated().any() or splits.provider_id.duplicated().any():
        raise ValueError("D01 feature and split tables must have one row per provider.")
    frame = features.merge(
        splits[["provider_id", "potential_fraud", "partition"]],
        on="provider_id", how="inner", validate="one_to_one",
    )
    if len(frame) != len(features) or len(frame) != len(splits):
        raise ValueError("D01 features and labeled provider split manifest do not align exactly.")
    feature_columns = [
        column for column in features.columns
        if column not in {"source", "provider_id"} and pd.api.types.is_numeric_dtype(features[column])
    ]
    if len(feature_columns) != 30:
        raise ValueError(f"Expected 30 observable D01 provider features, found {len(feature_columns)}.")
    if "provider_id" in feature_columns or "potential_fraud" in feature_columns:
        raise AssertionError("Provider identifier or outcome leaked into D01 feature columns.")
    return frame, feature_columns, {
        "feature_source": str(features_path.relative_to(root)),
        "split_source": str(split_path.relative_to(root)),
        "split_counts": frame.partition.value_counts().to_dict(),
        "unlabeled_original_kaggle_test_joined": False,
        "target_grain": "provider-level PotentialFraud; not claim-level truth",
    }


def _write_predictions(path: Path, identifiers: pd.Series, scores: np.ndarray, score_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"provider_id": identifiers.astype(str).to_numpy(), score_name: np.asarray(scores, dtype=float)}).to_parquet(path, index=False)


def _fit_torch_experiment(
    *,
    root: Path,
    experiment: str,
    profile: str,
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    identifier: str,
    model_dir: Path,
    provenance: dict[str, Any],
    force: bool,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    metadata_path = model_dir / "model_metadata.json"
    history_path = model_dir / "training_history.csv"
    if metadata_path.is_file() and not force:
        cached = json.loads(metadata_path.read_text(encoding="utf-8"))
        history = pd.read_csv(history_path) if history_path.is_file() else pd.DataFrame()
        return cached, history, {"cached": True, "metadata_path": str(metadata_path)}

    model_dir.mkdir(parents=True, exist_ok=True)
    parts = _test_rows(frame, feature_columns, target_column, identifier)
    train, validation, test = parts["train"], parts["validation"], parts["test"]
    preprocessor = make_preprocessor()
    train_x = preprocessor.fit_transform(train[feature_columns]).astype(np.float32)
    validation_x = preprocessor.transform(validation[feature_columns]).astype(np.float32)
    test_x = preprocessor.transform(test[feature_columns]).astype(np.float32)
    model, history_records, fit_config = fit_classifier(
        train_x, train[target_column].to_numpy(dtype=np.int64),
        validation_x, validation[target_column].to_numpy(dtype=np.int64),
        seed=RANDOM_SEED, max_epochs=30, patience=6, batch_size=64,
    )
    validation_scores = predict_classifier(model, validation_x)
    threshold = select_review_threshold(validation[target_column], validation_scores)
    test_scores = predict_classifier(model, test_x)
    metrics = evaluate_binary_scores(test[target_column], test_scores, threshold)
    import torch

    model_path = model_dir / "classifier_state_dict.pt"
    torch.save(model.state_dict(), model_path)
    reloaded = ProviderMLP(len(feature_columns))
    reloaded.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    reloaded_scores = predict_classifier(reloaded, test_x)
    reload_max_difference = float(np.max(np.abs(test_scores - reloaded_scores)))
    if reload_max_difference > 1e-7:
        raise AssertionError(f"PyTorch reload changed test scores by {reload_max_difference}.")
    preprocessor_path = model_dir / "preprocessing.joblib"
    joblib.dump({"preprocessor": preprocessor, "feature_order": feature_columns}, preprocessor_path)
    pred_path = root / "data/processed/unit5/predictions" / f"{experiment}_{profile}_test.parquet"
    _write_predictions(pred_path, test[identifier], test_scores, "score")
    eval_path = root / "data/processed/unit5/evaluation" / f"{experiment}_{profile}_test.parquet"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        identifier: test[identifier].astype(str).to_numpy(),
        "target": test[target_column].astype(int).to_numpy(),
        "score": test_scores,
        "review_flag": (test_scores >= threshold).astype("int8"),
        "threshold_from_validation": float(threshold),
    }).to_parquet(eval_path, index=False)
    history = pd.DataFrame(history_records)
    history.insert(0, "experiment", experiment)
    history.insert(1, "profile", profile)
    history.to_csv(history_path, index=False)
    report = {
        "experiment": experiment,
        "profile": profile,
        "model_kind": "PyTorch provider classifier",
        "feature_count": len(feature_columns),
        "feature_order": feature_columns,
        "training_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "target": target_column,
        "threshold_selection": "validation maximum F1; ties favor larger threshold",
        "validation_threshold": float(threshold),
        "fit": fit_config,
        "metrics": metrics,
        "prediction_path": str(pred_path.relative_to(root)),
        "evaluation_path_contains_labels": str(eval_path.relative_to(root)),
        "model_path": str(model_path.relative_to(root)),
        "preprocessing_path": str(preprocessor_path.relative_to(root)),
        "reload_score_max_abs_difference": reload_max_difference,
        "provenance": provenance,
    }
    _write_json(metadata_path, report)
    return report, history, {"cached": False, "test_labels": test[target_column].to_numpy(dtype=int), "test_scores": test_scores}


def _fit_autoencoder(root: Path, frame: pd.DataFrame, feature_columns: list[str], provenance: dict[str, Any], force: bool):
    model_dir = root / "models/unit5/D01_autoencoder"
    metadata_path = model_dir / "model_metadata.json"
    history_path = model_dir / "training_history.csv"
    if metadata_path.is_file() and not force:
        cached = json.loads(metadata_path.read_text(encoding="utf-8"))
        history = pd.read_csv(history_path) if history_path.is_file() else pd.DataFrame()
        return cached, history, {"cached": True}
    model_dir.mkdir(parents=True, exist_ok=True)
    parts = _test_rows(frame, feature_columns, "potential_fraud", "provider_id")
    train, validation, test = parts["train"], parts["validation"], parts["test"]
    train_normal = train.loc[train.potential_fraud.eq(0)]
    validation_normal = validation.loc[validation.potential_fraud.eq(0)]
    preprocessor = make_preprocessor()
    train_normal_x = preprocessor.fit_transform(train_normal[feature_columns]).astype(np.float32)
    validation_normal_x = preprocessor.transform(validation_normal[feature_columns]).astype(np.float32)
    validation_x = preprocessor.transform(validation[feature_columns]).astype(np.float32)
    test_x = preprocessor.transform(test[feature_columns]).astype(np.float32)
    model, history_records = fit_autoencoder(
        train_normal_x, validation_normal_x, seed=RANDOM_SEED, max_epochs=25, patience=4, batch_size=64,
    )
    validation_errors = reconstruction_error(model, validation_x)
    test_errors = reconstruction_error(model, test_x)
    threshold, metrics = choose_and_evaluate_threshold(
        validation.potential_fraud, validation_errors, test.potential_fraud, test_errors,
    )
    import tensorflow as tf

    model_path = model_dir / "provider_autoencoder.keras"
    model.save(model_path)
    loaded_model = tf.keras.models.load_model(model_path)
    reload_errors = reconstruction_error(loaded_model, test_x)
    reload_max_difference = float(np.max(np.abs(test_errors - reload_errors)))
    if reload_max_difference > 1e-6:
        raise AssertionError(f"Keras reload changed reconstruction error by {reload_max_difference}.")
    preprocessor_path = model_dir / "preprocessing.joblib"
    joblib.dump({"preprocessor": preprocessor, "feature_order": feature_columns}, preprocessor_path)
    validation_prediction_path = root / "data/processed/unit5/predictions/D01_autoencoder_validation.parquet"
    test_prediction_path = root / "data/processed/unit5/predictions/D01_autoencoder_test.parquet"
    _write_predictions(validation_prediction_path, validation.provider_id, validation_errors, "reconstruction_error")
    _write_predictions(test_prediction_path, test.provider_id, test_errors, "reconstruction_error")
    eval_path = root / "data/processed/unit5/evaluation/D01_autoencoder_test.parquet"
    pd.DataFrame({
        "provider_id": test.provider_id.astype(str).to_numpy(),
        "potential_fraud": test.potential_fraud.astype(int).to_numpy(),
        "reconstruction_error": test_errors,
        "review_flag": (test_errors >= threshold).astype("int8"),
        "threshold_from_validation": float(threshold),
    }).to_parquet(eval_path, index=False)
    history = pd.DataFrame(history_records)
    history.insert(0, "experiment", "d01_autoencoder")
    history.insert(1, "profile", "shared")
    history.to_csv(history_path, index=False)
    report = {
        "experiment": "d01_autoencoder",
        "profile": "shared",
        "model_kind": "Keras dense autoencoder",
        "architecture": [len(feature_columns), 64, 32, 8, 32, 64, len(feature_columns)],
        "feature_count": len(feature_columns),
        "feature_order": feature_columns,
        "train_normal_rows": int(len(train_normal)),
        "validation_normal_rows_for_early_stopping": int(len(validation_normal)),
        "validation_rows_for_threshold": int(len(validation)),
        "test_rows": int(len(test)),
        "actual_epochs": len(history_records),
        "threshold_selection": "validation maximum F1; ties favor larger threshold",
        "validation_threshold": float(threshold),
        "metrics": metrics,
        "score_semantics": "un-calibrated mean squared reconstruction error, not a fraud probability",
        "model_path": str(model_path.relative_to(root)),
        "preprocessing_path": str(preprocessor_path.relative_to(root)),
        "prediction_path": str(test_prediction_path.relative_to(root)),
        "evaluation_path_contains_labels": str(eval_path.relative_to(root)),
        "reload_score_max_abs_difference": reload_max_difference,
        "provenance": provenance,
    }
    _write_json(metadata_path, report)
    return report, history, {
        "cached": False,
        "test_labels": test.potential_fraud.to_numpy(dtype=int),
        "test_scores": test_errors,
        "test_scores_by_class": (test.potential_fraud.to_numpy(dtype=int), test_errors),
    }


def _baseline_metrics(root: Path) -> list[dict[str, Any]]:
    table = pd.read_csv(root / "reports/phase4/provider_model_metrics.csv")
    table = table.loc[table.split.eq("test") & table.model.isin(["logistic_regression", "hist_gradient_boosting"])]
    rows = []
    for row in table.to_dict("records"):
        rows.append({
            "experiment": "d01_provider_classifier",
            "profile": "shared",
            "model": row["model"],
            "model_kind": "frozen Phase 4 baseline",
            "split": "test",
            "retrained": False,
            "feature_count": np.nan,
            "test_support": int(row["sample_count"]),
            "positive_support": int(row["positive_support"]),
            "positive_prevalence": float(row["prevalence"]),
            "average_precision": float(row["average_precision"]),
            "roc_auc": float(row["roc_auc"]),
            "threshold": float(row["threshold"]),
            "precision": float(row["precision"]),
            "recall": float(row["recall"]),
            "f1": float(row["f1"]),
            "review_rate": float(row["review_rate"]),
            "confusion_tn": int(row["confusion_tn"]),
            "confusion_fp": int(row["confusion_fp"]),
            "confusion_fn": int(row["confusion_fn"]),
            "confusion_tp": int(row["confusion_tp"]),
            "source": "reports/phase4/provider_model_metrics.csv",
        })
    return rows


def _plot_loss(histories: list[pd.DataFrame], destination: Path) -> None:
    if not histories:
        return
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for history in histories:
        if history.empty:
            continue
        key = f"{history.experiment.iloc[0]} ({history.profile.iloc[0]})"
        ax.plot(history.epoch, history.loss, label=f"{key} train")
        val_column = "validation_loss" if "validation_loss" in history else "val_loss"
        if val_column in history:
            ax.plot(history.epoch, history[val_column], linestyle="--", label=f"{key} validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Unit V training and validation loss")
    ax.legend(fontsize=8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_pr(curves: list[tuple[str, np.ndarray, np.ndarray]], destination: Path) -> None:
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for name, labels, scores in curves:
        precision, recall, _ = precision_recall_curve(labels, scores)
        ax.plot(recall, precision, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Held-out precision-recall curves")
    ax.legend(fontsize=8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_reconstruction_distribution(root: Path, destination: Path) -> None:
    score_path = root / "data/processed/unit5/predictions/D01_autoencoder_test.parquet"
    evaluation_path = root / "data/processed/unit5/evaluation/D01_autoencoder_test.parquet"
    if not score_path.is_file() or not evaluation_path.is_file():
        return
    scores = pd.read_parquet(score_path)
    labels = pd.read_parquet(evaluation_path)[["provider_id", "potential_fraud"]]
    joined = scores.merge(labels, on="provider_id", how="inner", validate="one_to_one")
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for label, name in ((0, "PotentialFraud=0 proxy-negative"), (1, "PotentialFraud=1 provider label")):
        values = joined.loc[joined.potential_fraud.eq(label), "reconstruction_error"].to_numpy(dtype=float)
        ax.hist(np.log10(values + 1e-12), bins=28, alpha=0.55, density=True, label=f"{name} (n={len(values)})")
    ax.set_xlabel("log10 mean squared reconstruction error")
    ax.set_ylabel("Density")
    ax.set_title("D01 held-out autoencoder errors; provider labels only")
    ax.legend(fontsize=8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_confusion(reports: list[dict[str, Any]], destination: Path) -> None:
    reports = [report for report in reports if "metrics" in report and report["metrics"].get("confusion_matrix")]
    if not reports:
        return
    fig, axes = plt.subplots(1, len(reports), figsize=(4 * len(reports), 3.6), squeeze=False, constrained_layout=True)
    for ax, report in zip(axes[0], reports):
        matrix = np.asarray(report["metrics"]["confusion_matrix"], dtype=int)
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(report["experiment"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Observed")
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, str(value), ha="center", va="center")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _write_merged_csv(path: Path, rows: list[dict[str, Any]], keys: list[str]) -> None:
    existing = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    incoming = pd.DataFrame(rows)
    if incoming.empty:
        return
    combined = pd.concat([existing, incoming], ignore_index=True, sort=False)
    for key in keys:
        if key not in combined:
            combined[key] = ""
    combined = combined.drop_duplicates(subset=keys, keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)


def _artifact_manifest(root: Path) -> dict[str, Any]:
    entries = []
    model_root = root / "models/unit5"
    for path in sorted(model_root.rglob("*")) if model_root.exists() else []:
        if path.is_file():
            entries.append({
                "path": str(path.relative_to(root)),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "format": path.suffix.lstrip("."),
            })
    return {"artifact_count": len(entries), "artifacts": entries}


def run_neural_profile(profile: str, root: Path, *, force: bool = False) -> dict[str, Any]:
    if profile not in {"pilot", "main"}:
        raise ValueError("Unit V neural experiments support pilot and main profiles.")
    spark_features_path = root / "data/processed/unit5/spark_features" / profile / "provider_amount_utilization_features.parquet"
    if not spark_features_path.exists():
        raise FileNotFoundError(f"Run scripts/run_unit5_spark.py --profile {profile} first.")
    started = __import__("time").perf_counter()
    neural_reports = root / "reports/phase7"
    figures = neural_reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, Any]] = []
    history_frames: list[pd.DataFrame] = []
    model_reports: list[dict[str, Any]] = []
    curves: list[tuple[str, np.ndarray, np.ndarray]] = []

    # Track A uses only the frozen provider-level D01 split and features.
    d01, d01_features, d01_provenance = _load_d01(root)
    d01_classifier, d01_history, d01_curve = _fit_torch_experiment(
        root=root,
        experiment="d01_provider_classifier",
        profile="shared",
        frame=d01,
        feature_columns=d01_features,
        target_column="potential_fraud",
        identifier="provider_id",
        model_dir=root / "models/unit5/D01_pytorch_classifier",
        provenance=d01_provenance,
        force=force,
    )
    d01_classifier["model"] = "pytorch_mlp"
    d01_classifier["retrained"] = not d01_curve.get("cached", False)
    model_reports.append(d01_classifier)
    if not d01_history.empty:
        history_frames.append(d01_history)
    if "test_labels" in d01_curve:
        curves.append(("D01 PyTorch MLP", d01_curve["test_labels"], d01_curve["test_scores"]))
    metric_rows.append({
        "experiment": "d01_provider_classifier", "profile": "shared", "model": "pytorch_mlp",
        "model_kind": "PyTorch neural provider classifier", "split": "test", "retrained": not d01_curve.get("cached", False),
        "feature_count": d01_classifier["feature_count"], "epochs_run": d01_classifier["fit"]["epochs_run"],
        **d01_classifier["metrics"],
    })
    metric_rows.extend(_baseline_metrics(root))

    # Autoencoder uses negative D01 train providers as a proxy-normal cohort.
    ae, ae_history, ae_curve = _fit_autoencoder(root, d01, d01_features, d01_provenance, force)
    ae["model"] = "keras_autoencoder"
    ae["retrained"] = not ae_curve.get("cached", False)
    model_reports.append(ae)
    if not ae_history.empty:
        history_frames.append(ae_history)
    if "test_labels" in ae_curve:
        curves.append(("D01 Keras reconstruction error", ae_curve["test_labels"], ae_curve["test_scores"]))
    metric_rows.append({
        "experiment": "d01_autoencoder", "profile": "shared", "model": "keras_autoencoder",
        "model_kind": "Keras autoencoder; reconstruction error is not a probability", "split": "test",
        "retrained": not ae_curve.get("cached", False), "feature_count": ae["feature_count"],
        "epochs_run": ae["actual_epochs"], **ae["metrics"],
    })

    # Track C joins Spark training-only amount/peer features to the Unit IV
    # historical train-only graph table and the pre-existing ring-group split.
    amount = pd.read_parquet(spark_features_path)
    graph_path = root / "data/processed/unit4/provider_features" / f"{profile}_historical_train_only.parquet"
    graph = pd.read_parquet(graph_path)
    group_path = root / "data/splits" / f"{profile}_provider_groups.csv"
    labels_path = root / "data/labels" / f"SYNTH_{profile.upper()}" / "billing_ring_labels.parquet"
    roster = pd.read_parquet(root / "data/synthetic" / profile / "providers.parquet")
    groups = pd.read_csv(group_path)
    ring_labels = pd.read_parquet(labels_path)
    trackc = assemble_trackc_features(amount, graph, groups, ring_labels, roster)
    ring_coverage = trackc.groupby("partition").ring_member.agg(["count", "sum", "mean"]).to_dict("index")
    peer_unit3_compatible = {
        "definitions": "same specialty/code/service-year/setting cells; equal provider weighting; population SD; five other peers",
        "feature_asof": "chronological train claim lines ending no later than 2025-05-31",
        "historical_unit3_artifact": "data/processed/unit3/main/divergence_scores/historical_provider_procedure_validation_test.parquet",
        "feature_source": str(spark_features_path.relative_to(root)),
    }
    trackc_provenance = {
        "amount_features": str(spark_features_path.relative_to(root)),
        "graph_features": str(graph_path.relative_to(root)),
        "provider_group_split": str(group_path.relative_to(root)),
        "ring_labels": str(labels_path.relative_to(root)),
        "ring_label_coverage_by_partition": ring_coverage,
        "group_integrity": "every ring_id maps to one partition and equals its group_key",
        "graph_evaluation_mode": "transductive historical graph; the shared pre-cutoff graph contains held-out providers' historical edges, but no future edges or held-out labels",
        "graph_cutoff": "2025-05-31",
        "graph_features_excluded": ["component_id", "component_size", "provider_count_in_component", "patient_count_in_component"],
        "peer_compatibility": peer_unit3_compatible,
        "target_semantics": "synthetic provider ring membership; not proof of coordinated billing or fraud",
    }
    configurations = [
        ("trackc_amount_utilization", AMOUNT_FEATURES),
        ("trackc_peer_graph_augmented", AMOUNT_FEATURES + PEER_FEATURES + GRAPH_FEATURES),
    ]
    for experiment, feature_columns in configurations:
        missing = sorted(set(feature_columns) - set(trackc.columns))
        if missing:
            raise ValueError(f"Spark/Track C features missing for {experiment}: {missing}")
        if any(token in feature_columns for token in ("provider_id", "ring_id", "component_id", "group_key", "partition", "ring_member")):
            raise AssertionError(f"Identifier or target leakage in {experiment} feature list.")
        report, history, details = _fit_torch_experiment(
            root=root,
            experiment=experiment,
            profile=profile,
            frame=trackc,
            feature_columns=feature_columns,
            target_column="ring_member",
            identifier="provider_id",
            model_dir=root / "models/unit5/TrackC" / profile / experiment,
            provenance=trackc_provenance,
            force=force,
        )
        report["model"] = "pytorch_mlp"
        report["retrained"] = not details.get("cached", False)
        model_reports.append(report)
        if not history.empty:
            history_frames.append(history)
        if "test_labels" in details:
            curves.append((experiment, details["test_labels"], details["test_scores"]))
        metric_rows.append({
            "experiment": experiment, "profile": profile, "model": "pytorch_mlp",
            "model_kind": "PyTorch MLP; synthetic ring membership", "split": "test",
            "retrained": not details.get("cached", False), "feature_count": report["feature_count"],
            "epochs_run": report["fit"]["epochs_run"], **report["metrics"],
        })

    metrics_path = neural_reports / "neural_model_metrics.csv"
    _write_merged_csv(metrics_path, metric_rows, ["experiment", "profile", "model", "split"])
    if history_frames:
        _write_merged_csv(neural_reports / "training_history.csv", pd.concat(history_frames, ignore_index=True).to_dict("records"), ["experiment", "profile", "epoch"])
    _plot_loss(history_frames, figures / f"unit5_training_loss_{profile}.png")
    _plot_pr(curves, figures / f"unit5_precision_recall_{profile}.png")
    _plot_confusion(model_reports, figures / f"unit5_confusion_matrices_{profile}.png")
    _plot_reconstruction_distribution(root, figures / "d01_autoencoder_reconstruction_error_test.png")

    # Ring-model comparison is intentionally based on the exact same provider split.
    ring_metrics = pd.DataFrame(metric_rows)
    ring_metrics = ring_metrics.loc[ring_metrics.experiment.isin(["trackc_amount_utilization", "trackc_peer_graph_augmented"])]
    if len(ring_metrics) == 2:
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        metrics_to_plot = ["average_precision", "f1", "review_rate"]
        x = np.arange(len(metrics_to_plot))
        width = 0.34
        for index, (_, row) in enumerate(ring_metrics.iterrows()):
            values = [row[column] for column in metrics_to_plot]
            ax.bar(x + (index - 0.5) * width, values, width, label=row.experiment)
        ax.set_xticks(x, metrics_to_plot)
        ax.set_title(f"Synthetic ring model comparison — {profile} split")
        ax.legend(fontsize=8)
        fig.savefig(figures / f"trackc_graph_comparison_{profile}.png", dpi=150)
        plt.close(fig)

    summary = {
        "profile": profile,
        "status": "complete",
        "elapsed_seconds": __import__("time").perf_counter() - started,
        "model_runs": model_reports,
        "features": {"D01": d01_features, "TrackC_amount_utilization": AMOUNT_FEATURES, "TrackC_peer_graph_augmented": AMOUNT_FEATURES + PEER_FEATURES + GRAPH_FEATURES},
        "class_support": {"D01": d01_provenance["split_counts"], "TrackC": ring_coverage},
        "transductive_note": trackc_provenance["graph_evaluation_mode"],
        "metrics_path": str(metrics_path.relative_to(root)),
    }
    _write_json(neural_reports / f"neural_execution_{profile}.json", summary)
    _write_json(neural_reports / "model_artifact_manifest.json", _artifact_manifest(root))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "main"), default="main")
    parser.add_argument("--force", action="store_true", help="Retrain models even when verified artifacts exist.")
    args = parser.parse_args()
    result = run_neural_profile(args.profile, ROOT, force=args.force)
    print(json.dumps({
        "profile": args.profile,
        "status": result["status"],
        "elapsed_seconds": result["elapsed_seconds"],
        "experiments": [run["experiment"] for run in result["model_runs"]],
        "metrics_path": result["metrics_path"],
    }, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
