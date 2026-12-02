#!/usr/bin/env python3
"""Build D01 provider features and run the Unit II provider models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "payer-audit-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "payer-audit-cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import yaml
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from payer_audit.anomaly import (
    build_anomaly_pipelines,
    combine_anomaly_scores,
    fit_ensemble_normalizers,
    oriented_anomaly_score,
)
from payer_audit.classifier import build_provider_classifiers
from payer_audit.evaluation import evaluate_binary_scores, select_f1_threshold
from payer_audit.features import D01_FEATURE_COLUMNS, build_d01_provider_features, feature_dictionary
from payer_audit.ingest import KaggleAdapter


CONFIG_PATH = ROOT / "configs/unit2.yaml"
UNIT2_CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
SEED = int(UNIT2_CONFIG["random_seed"])
MODEL_VERSION = "unit2-d01-provider-v1"
REVIEW_BUDGET_FRACTION = float(UNIT2_CONFIG["thresholds"]["top_k_review_fraction"])


def _report_dir(profile: str) -> Path:
    return ROOT / "reports/phase4" if profile == "main" else ROOT / "reports/phase4/profiles" / profile


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str, allow_nan=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_features(cohort: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    batch = KaggleAdapter(ROOT, cohort=cohort).normalize()
    claims = batch.claims
    result = build_d01_provider_features(claims, batch.diagnoses, batch.procedure_slots)
    result.metadata["cohort"] = cohort
    return result.features, result.metadata


def _beneficiary_overlap(claims: pd.DataFrame, split: pd.DataFrame) -> dict[str, Any]:
    needed = claims[["provider_id", "patient_id"]].merge(
        split[["provider_id", "partition"]], on="provider_id", how="left", validate="many_to_one"
    )
    if needed["partition"].isna().any():
        raise ValueError("A D01 provider claim was absent from the supplied provider split manifest.")
    patients = {str(name): set(group["patient_id"].dropna().astype(str)) for name, group in needed.groupby("partition")}
    rows = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = patients.get(left, set()) & patients.get(right, set())
        rows[f"{left}_vs_{right}"] = {"shared_beneficiaries": len(shared), "shared_ids_used_as_predictors": False}
    return {
        "beneficiary_set_sizes": {name: len(values) for name, values in patients.items()},
        "pairwise_overlap": rows,
        "mitigation": "D01 models contain only provider-level aggregates; beneficiary IDs are used only for within-provider unique counts, never predictors or cross-provider joined features.",
        "limitation": "Provider-disjoint does not mean beneficiary-disjoint; shared beneficiaries leave residual dependence between provider observations.",
    }


def _get_scores(pipeline: Any, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(pipeline.predict_proba(X)[:, 1], dtype=np.float64)


def _score_distribution(values: Any) -> dict[str, float | int]:
    scores = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Score summary requires non-empty finite values.")
    return {
        "count": int(len(scores)),
        "minimum": float(np.min(scores)),
        "p25": float(np.quantile(scores, 0.25)),
        "median": float(np.median(scores)),
        "p75": float(np.quantile(scores, 0.75)),
        "maximum": float(np.max(scores)),
        "mean": float(np.mean(scores)),
        "standard_deviation": float(np.std(scores)),
    }


def _classification_metric_record(labels: Any, scores: Any, *, threshold: float) -> dict[str, Any]:
    """Flatten confusion counts so CSV/JSON outputs remain directly machine-readable."""
    metrics = evaluate_binary_scores(
        labels, scores, threshold=threshold,
        review_budget_fraction=REVIEW_BUDGET_FRACTION,
    )
    confusion = metrics.pop("confusion_matrix")
    metrics.update({f"confusion_{name}": int(count) for name, count in confusion.items()})
    return metrics


def _write_figures(
    output: Path,
    test_labels: np.ndarray,
    test_scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
    validation_labels: np.ndarray,
    validation_scores: dict[str, np.ndarray],
    pipelines: dict[str, Any],
    feature_names: list[str],
) -> list[str]:
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    figure_paths: list[str] = []

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, scores in test_scores.items():
        fpr, tpr, _ = roc_curve(test_labels, scores)
        ax.plot(fpr, tpr, label=name.replace("_", " ").title())
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="D01 provider test ROC curves")
    ax.legend(loc="lower right", fontsize=8)
    path = output / "provider_roc_test.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); figure_paths.append(str(path))

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, scores in test_scores.items():
        precision, recall, _ = precision_recall_curve(test_labels, scores)
        ax.plot(recall, precision, label=name.replace("_", " ").title())
    ax.axhline(float(np.mean(test_labels)), linestyle="--", color="gray", label="Test prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", title="D01 provider test precision-recall curves")
    ax.legend(loc="upper right", fontsize=8)
    path = output / "provider_precision_recall_test.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); figure_paths.append(str(path))

    model_names = [name for name in test_scores if name != "majority_prevalence_baseline"]
    ap_values = []
    from sklearn.metrics import average_precision_score, roc_auc_score
    for name in test_scores:
        ap_values.append((name, average_precision_score(test_labels, test_scores[name])))
    fig, ax = plt.subplots(figsize=(9, 5))
    display_names = [name.replace("_", " ").title() for name, _ in ap_values]
    ax.bar(display_names, [value for _, value in ap_values], color=sns.color_palette("deep", len(ap_values)))
    ax.set(ylabel="Average Precision", title="D01 provider model comparison (test)")
    ax.tick_params(axis="x", rotation=25)
    path = output / "provider_model_comparison_test.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); figure_paths.append(str(path))

    matrix_scores = {
        "logistic_regression": "logistic_regression",
        "hist_gradient_boosting": "hist_gradient_boosting",
        "isolation_forest": "isolation_forest_normalized_score",
        "lof_novelty": "lof_normalized_score",
        "anomaly_ensemble": "ensemble_score",
    }
    matrix_names = [name for name in matrix_scores if name in thresholds and matrix_scores[name] in test_scores]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, name in zip(axes.flat, matrix_names):
        predicted = test_scores[matrix_scores[name]] >= thresholds[name]
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(test_labels, predicted, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Predicted 0", "Predicted 1"], yticklabels=["Actual 0", "Actual 1"])
        ax.set_title(name.replace("_", " ").title(), fontsize=9)
    for ax in axes.flat[len(matrix_names):]: ax.axis("off")
    fig.suptitle("D01 provider test confusion matrices at validation-frozen thresholds")
    path = output / "provider_confusion_matrices_test.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); figure_paths.append(str(path))

    anomaly_names = [name for name in ("isolation_forest", "lof_novelty", "anomaly_ensemble") if name in test_scores]
    fig, axes = plt.subplots(1, len(anomaly_names), figsize=(5 * len(anomaly_names), 4), squeeze=False)
    plot_frame = pd.DataFrame({"label": test_labels})
    for name in anomaly_names:
        plot_frame[name] = test_scores[name]
    for ax, name in zip(axes[0], anomaly_names):
        sns.histplot(data=plot_frame, x=name, hue="label", stat="density", common_norm=False,
                     element="step", fill=False, bins=35, ax=ax)
        ax.set(title=name.replace("_", " ").title(), xlabel="Higher score = more anomalous")
    fig.suptitle("D01 held-out anomaly score distributions by provider target")
    path = output / "anomaly_score_distributions_test.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); figure_paths.append(str(path))

    if "isolation_forest" in test_scores and "lof_novelty" in test_scores:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(test_scores["isolation_forest"], test_scores["lof_novelty"], c=test_labels,
                   cmap="coolwarm", alpha=0.65, s=20)
        ax.set(xlabel="Isolation Forest validation-CDF score", ylabel="LOF validation-CDF score",
               title="Isolation Forest vs LOF (test; color is provider label)")
        path = output / "isolation_forest_vs_lof_test.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); figure_paths.append(str(path))

    fig, ax = plt.subplots(figsize=(9, 6))
    for name, scores in validation_scores.items():
        p, r, _ = precision_recall_curve(validation_labels, scores)
        rate = np.linspace(0, 1, len(scores) + 1)
        # Threshold sweep is calculated from each validation score directly.
        thresholds_grid = np.unique(np.quantile(scores, np.linspace(0, 1, min(101, len(scores)))))
        review_rates = []; recalls = []
        for threshold in thresholds_grid:
            chosen = scores >= threshold
            review_rates.append(float(chosen.mean()))
            positive = int(validation_labels.sum())
            recalls.append(float(validation_labels[chosen].sum() / positive) if positive else math.nan)
        ax.plot(review_rates, recalls, label=name.replace("_", " ").title())
    ax.set(xlabel="Validation review rate", ylabel="Validation recall", title="Validation review burden vs recall")
    ax.legend(fontsize=8)
    path = output / "review_rate_vs_recall_validation.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); figure_paths.append(str(path))

    logistic = pipelines.get("logistic_regression")
    if logistic is not None:
        classifier = logistic.named_steps["classifier"]
        transformed_names = logistic.named_steps["preprocessor"].get_feature_names_out().tolist()
        coefficients = np.asarray(classifier.coef_[0])
        order = np.argsort(np.abs(coefficients))[-20:]
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(np.asarray(transformed_names)[order], coefficients[order], color=np.where(coefficients[order] >= 0, "#d95f02", "#1b9e77"))
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(xlabel="Coefficient (standardized numeric features)", title="Logistic Regression largest absolute coefficients")
        path = output / "logistic_regression_coefficients.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); figure_paths.append(str(path))
    return figure_paths


def run(profile: str) -> dict[str, Any]:
    start_time = time.perf_counter()
    output_root = ROOT / "data/processed/unit2" / profile
    feature_dir = output_root / "provider_features"; prediction_dir = output_root / "provider_predictions"
    evaluation_dir = output_root / "evaluation"; model_dir = ROOT / "models/unit2" / profile / "D01"
    report_dir = _report_dir(profile)
    for folder in (feature_dir, prediction_dir, evaluation_dir, model_dir, report_dir): folder.mkdir(parents=True, exist_ok=True)

    features, feature_metadata = _load_features("train")
    feature_path = feature_dir / "D01_labeled_provider_features.parquet"
    features.to_parquet(feature_path, index=False, compression="zstd")
    feature_dictionary().to_csv(_report_dir(profile) / "feature_dictionary.csv", index=False)
    availability_rows = []
    for feature in D01_FEATURE_COLUMNS:
        values = pd.to_numeric(features[feature], errors="coerce")
        availability_rows.append({
            "source": "D01", "feature": feature, "observation_grain": "provider",
            "rows": len(features), "missing_count": int(values.isna().sum()),
            "missing_fraction": float(values.isna().mean()), "nonfinite_count": int((~np.isfinite(values.dropna())).sum()),
            "dtype": str(features[feature].dtype), "eligible_for_model": True,
            "availability": "retrospective cohort aggregate; reimbursement and deductible fields are post-adjudication",
        })
    pd.DataFrame(availability_rows).to_csv(_report_dir(profile) / "feature_availability_report.csv", index=False)

    labels = pd.read_parquet(ROOT / "data/labels/D01/provider_labels_train.parquet")
    splits_path = ROOT / "data/splits/D01_labeled_provider_splits.csv"
    splits = pd.read_csv(splits_path, dtype={"source": "string", "provider_id": "string", "partition": "string"})
    labeled = features.merge(labels[["source", "provider_id", "potential_fraud"]], on=["source", "provider_id"], how="inner", validate="one_to_one")
    labeled = labeled.merge(splits[["source", "provider_id", "partition"]], on=["source", "provider_id"], how="left", validate="one_to_one")
    if len(labeled) != len(labels) or labeled["partition"].isna().any():
        raise ValueError("D01 provider features do not fully reconcile with labels and supplied split manifest.")
    if labeled["provider_id"].duplicated().any():
        raise ValueError("D01 provider feature grain is not one row per provider.")
    batch = KaggleAdapter(ROOT, cohort="train").normalize()
    overlap = _beneficiary_overlap(batch.claims, splits)
    split_counts = labeled.groupby("partition").agg(provider_count=("provider_id", "size"), positive_count=("potential_fraud", "sum")).to_dict("index")
    if set(split_counts) != {"train", "validation", "test"}:
        raise ValueError(f"Unexpected D01 provider partitions: {sorted(split_counts)}")
    _write_json(_report_dir(profile) / "split_validation.json", {
        "manifest": "data/splits/D01_labeled_provider_splits.csv",
        "manifest_sha256": _sha256(splits_path),
        "providers_by_partition": split_counts,
        "providers_disjoint": bool(all(not set(labeled.loc[labeled.partition == a, "provider_id"]) & set(labeled.loc[labeled.partition == b, "provider_id"]) for a,b in (("train","validation"),("train","test"),("validation","test")))),
        "provider_label_grain": "provider-level PotentialFraud; never assigned to individual claims",
        "original_unlabeled_test_cohort_scored_separately": True,
        "beneficiary_overlap": overlap,
    })

    partitions = {name: labeled.loc[labeled["partition"].eq(name)].copy() for name in ("train", "validation", "test")}
    X = {name: frame[D01_FEATURE_COLUMNS].copy() for name, frame in partitions.items()}
    y = {name: frame["potential_fraud"].astype(int).to_numpy() for name, frame in partitions.items()}
    train_prevalence = float(np.mean(y["train"]))
    val_scores: dict[str, np.ndarray] = {"majority_prevalence_baseline": np.full(len(y["validation"]), train_prevalence)}
    test_scores: dict[str, np.ndarray] = {"majority_prevalence_baseline": np.full(len(y["test"]), train_prevalence)}
    thresholds: dict[str, float] = {"majority_prevalence_baseline": 0.5}
    threshold_selection: dict[str, Any] = {
        "majority_prevalence_baseline": {"threshold": 0.5, "selection_metric": "fixed majority threshold", "validation_tuning": False,
                                          "training_prevalence_score": train_prevalence},
    }
    metric_rows: list[dict[str, Any]] = []
    fit_runtime_seconds: dict[str, float] = {}
    fit_warnings: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("validation", "test"):
        metric_rows.append({"model": "majority_prevalence_baseline", "split": split_name,
                            **_classification_metric_record(y[split_name], val_scores["majority_prevalence_baseline"] if split_name == "validation" else test_scores["majority_prevalence_baseline"], threshold=0.5)})

    provider_config = UNIT2_CONFIG["provider_models"]
    logistic_config = provider_config["logistic_regression"]
    pipelines = build_provider_classifiers(
        D01_FEATURE_COLUMNS,
        random_state=SEED,
        logistic_class_weight=logistic_config["class_weight"],
        logistic_max_iter=int(logistic_config["max_iter"]),
    )
    with threadpool_limits(limits=2):
        for name, pipeline in pipelines.items():
            sample_weight = compute_sample_weight("balanced", y["train"])
            fit_started = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pipeline.fit(X["train"], y["train"], classifier__sample_weight=sample_weight) if name == "hist_gradient_boosting" else pipeline.fit(X["train"], y["train"])
            fit_warnings[name] = [
                {"category": item.category.__name__, "message": str(item.message),
                 "source": Path(item.filename).name, "line": int(item.lineno)}
                for item in caught
            ]
            fit_runtime_seconds[name] = float(time.perf_counter() - fit_started)
            val_scores[name] = _get_scores(pipeline, X["validation"])
            test_scores[name] = _get_scores(pipeline, X["test"])
            selected = select_f1_threshold(y["validation"], val_scores[name])
            thresholds[name] = float(selected["threshold"])
            threshold_selection[name] = {**selected, "threshold_source": "D01 provider validation split only", "frozen_before_test": True}
            joblib_path = model_dir / f"{name}.joblib"
            joblib.dump(pipeline, joblib_path, compress=3)
            loaded = joblib.load(joblib_path)
            reloaded = _get_scores(loaded, X["validation"])
            if not np.allclose(reloaded, val_scores[name], rtol=1e-10, atol=1e-12):
                raise AssertionError(f"Reloaded {name} predictions differ from in-memory predictions.")
            threshold_selection[name]["reload_prediction_max_absolute_difference"] = float(np.max(np.abs(reloaded - val_scores[name])))
            for split_name in ("validation", "test"):
                metric_rows.append({"model": name, "split": split_name,
                                    **_classification_metric_record(y[split_name], val_scores[name] if split_name == "validation" else test_scores[name], threshold=thresholds[name])})

    isolation_config = provider_config["isolation_forest"]
    lof_config = provider_config["lof_novelty"]
    anomaly = build_anomaly_pipelines(
        D01_FEATURE_COLUMNS,
        random_state=SEED,
        isolation_forest_n_estimators=int(isolation_config["n_estimators"]),
        isolation_forest_contamination=isolation_config["contamination"],
        lof_n_neighbors=int(lof_config["n_neighbors"]),
    )
    for name, pipeline in anomaly.items():
        with threadpool_limits(limits=2):
            fit_started = time.perf_counter()
            pipeline.fit(X["train"])
        fit_runtime_seconds[name] = float(time.perf_counter() - fit_started)
        model_path = model_dir / f"{name}.joblib"
        joblib.dump(pipeline, model_path, compress=3)
        loaded = joblib.load(model_path)
        for split_name in ("validation", "test"):
            raw = oriented_anomaly_score(loaded, X[split_name])
            if split_name == "validation": val_scores[name] = raw
            else: test_scores[name] = raw
        check = oriented_anomaly_score(loaded, X["validation"])
        if not np.allclose(check, val_scores[name], rtol=1e-10, atol=1e-12):
            raise AssertionError(f"Reloaded {name} scores differ from in-memory scores.")

    if_normalizer, lof_normalizer = fit_ensemble_normalizers(val_scores["isolation_forest"], val_scores["lof_novelty"])
    ensemble_config = provider_config["anomaly_ensemble"]
    if_weight = float(ensemble_config["weights"]["isolation_forest"])
    lof_weight = float(ensemble_config["weights"]["lof_novelty"])
    val_ensemble = combine_anomaly_scores(val_scores["isolation_forest"], val_scores["lof_novelty"], if_normalizer, lof_normalizer,
                                          if_weight=if_weight, lof_weight=lof_weight)
    test_ensemble = combine_anomaly_scores(test_scores["isolation_forest"], test_scores["lof_novelty"], if_normalizer, lof_normalizer,
                                           if_weight=if_weight, lof_weight=lof_weight)
    for name, ensemble_frame in (("validation", val_ensemble), ("test", test_ensemble)):
        for column in ensemble_frame:
            (val_scores if name == "validation" else test_scores)[column] = ensemble_frame[column].to_numpy(dtype=np.float64)
    anomaly_threshold_names = {"isolation_forest": "isolation_forest_normalized_score", "lof_novelty": "lof_normalized_score", "anomaly_ensemble": "ensemble_score"}
    for model_name, score_name in anomaly_threshold_names.items():
        selected = select_f1_threshold(y["validation"], val_scores[score_name])
        thresholds[model_name] = float(selected["threshold"])
        threshold_selection[model_name] = {
            **selected,
            "threshold_source": "D01 provider validation split only",
            "frozen_before_test": True,
            "score_orientation": "higher means more anomalous; not a fraud probability",
        }
        for split_name in ("validation", "test"):
            metric_rows.append({"model": model_name, "split": split_name,
                                **_classification_metric_record(y[split_name], val_scores[score_name] if split_name == "validation" else test_scores[score_name], threshold=thresholds[model_name])})
    _write_json(model_dir / "ensemble_normalization.json", {
        "isolation_forest": if_normalizer.to_dict(), "lof_novelty": lof_normalizer.to_dict(),
        "ensemble": f"{if_weight} * isolation_forest_percentile + {lof_weight} * lof_percentile",
        "weights": {"isolation_forest": if_weight, "lof_novelty": lof_weight},
        "threshold": thresholds["anomaly_ensemble"],
        "threshold_selected_on": "D01 validation providers only",
    })

    metrics = pd.DataFrame(metric_rows)
    metrics["source"] = "D01"
    metrics["observation_grain"] = "provider"
    metrics["target"] = "PotentialFraud"
    metrics["model_version"] = MODEL_VERSION
    metrics.to_csv(_report_dir(profile) / "provider_model_metrics.csv", index=False)
    metrics.to_csv(evaluation_dir / "D01_provider_metrics.csv", index=False)
    threshold_path = report_dir / "threshold_selection.json"
    existing_thresholds = json.loads(threshold_path.read_text()) if threshold_path.exists() else {}
    existing_thresholds["D01_provider_models"] = threshold_selection
    existing_thresholds["D01_frozen_test_thresholds"] = thresholds
    existing_thresholds["D01_selection_rule"] = "maximum validation F1, ties resolved to the highest (more conservative) threshold; prevalence baseline retains fixed 0.5 threshold"
    _write_json(threshold_path, existing_thresholds)

    prediction_records = []
    for split_name in ("validation", "test"):
        source_rows = partitions[split_name]
        row_frame = pd.DataFrame({
            "source": "D01", "provider_id": source_rows["provider_id"].astype(str).to_numpy(),
            "observation_grain": "provider", "split": split_name,
            "observation_cutoff": feature_metadata["observation_cutoff"], "model_version": MODEL_VERSION,
            "retrospective_provider_classification": True,
        })
        row_frame["isolation_forest_raw_score"] = (
            oriented_anomaly_score(anomaly["isolation_forest"], X[split_name])
        )
        row_frame["lof_raw_score"] = oriented_anomaly_score(anomaly["lof_novelty"], X[split_name])
        score_map = test_scores if split_name == "test" else val_scores
        for column in ("isolation_forest_normalized_score", "lof_normalized_score", "ensemble_score"):
            row_frame[column] = score_map[column]
        row_frame["logistic_regression_score"] = score_map["logistic_regression"]
        row_frame["hist_gradient_boosting_score"] = score_map["hist_gradient_boosting"]
        row_frame["ensemble_review_threshold"] = thresholds["anomaly_ensemble"]
        row_frame["ensemble_review_status"] = np.where(row_frame["ensemble_score"] >= thresholds["anomaly_ensemble"], "REVIEW", "NO_REVIEW_SIGNAL")
        for model_name in ("logistic_regression", "hist_gradient_boosting", "isolation_forest", "lof_novelty"):
            score_column = {
                "logistic_regression": "logistic_regression_score",
                "hist_gradient_boosting": "hist_gradient_boosting_score",
                "isolation_forest": "isolation_forest_normalized_score",
                "lof_novelty": "lof_normalized_score",
            }[model_name]
            row_frame[f"{model_name}_threshold"] = thresholds[model_name]
            row_frame[f"{model_name}_review_status"] = np.where(row_frame[score_column] >= thresholds[model_name], "REVIEW", "NO_REVIEW_SIGNAL")
        prediction_records.append(row_frame)
    predictions = pd.concat(prediction_records, ignore_index=True)

    # Keep the original unlabeled Kaggle test cohort isolated; scoring is not evaluation.
    unlabeled_features, unlabeled_metadata = _load_features("test")
    unlabeled_features.to_parquet(feature_dir / "D01_original_unlabeled_test_provider_features.parquet", index=False, compression="zstd")
    original_claims = KaggleAdapter(ROOT, cohort="test").normalize().claims
    original_provider_count = len(unlabeled_features)
    unlabeled_scores = pd.DataFrame({
        "source": "D01", "provider_id": unlabeled_features["provider_id"].astype(str),
        "observation_grain": "provider", "split": "original_unlabeled_test",
        "observation_cutoff": unlabeled_metadata["observation_cutoff"], "model_version": MODEL_VERSION,
        "retrospective_provider_classification": True,
    })
    if_models = {"isolation_forest": anomaly["isolation_forest"], "lof_novelty": anomaly["lof_novelty"]}
    if_raw_test = oriented_anomaly_score(if_models["isolation_forest"], unlabeled_features[D01_FEATURE_COLUMNS])
    lof_raw_test = oriented_anomaly_score(if_models["lof_novelty"], unlabeled_features[D01_FEATURE_COLUMNS])
    unlabeled_anomaly = combine_anomaly_scores(if_raw_test, lof_raw_test, if_normalizer, lof_normalizer,
                                               if_weight=if_weight, lof_weight=lof_weight)
    for column in unlabeled_anomaly: unlabeled_scores[column] = unlabeled_anomaly[column].to_numpy()
    for name, pipeline in pipelines.items(): unlabeled_scores[f"{name}_score"] = _get_scores(pipeline, unlabeled_features[D01_FEATURE_COLUMNS])
    unlabeled_scores["ensemble_review_threshold"] = thresholds["anomaly_ensemble"]
    unlabeled_scores["ensemble_review_status"] = np.where(unlabeled_scores["ensemble_score"] >= thresholds["anomaly_ensemble"], "REVIEW", "NO_REVIEW_SIGNAL")
    for model_name, score_column in (
        ("logistic_regression", "logistic_regression_score"),
        ("hist_gradient_boosting", "hist_gradient_boosting_score"),
        ("isolation_forest", "isolation_forest_normalized_score"),
        ("lof_novelty", "lof_normalized_score"),
    ):
        unlabeled_scores[f"{model_name}_threshold"] = thresholds[model_name]
        unlabeled_scores[f"{model_name}_review_status"] = np.where(
            unlabeled_scores[score_column] >= thresholds[model_name], "REVIEW", "NO_REVIEW_SIGNAL"
        )
    predictions = pd.concat([predictions, unlabeled_scores], ignore_index=True)
    predictions.to_parquet(prediction_dir / "D01_provider_scores.parquet", index=False, compression="zstd")
    predictions.to_csv(prediction_dir / "D01_provider_scores.csv", index=False)

    # Save feature ordering and source/split provenance beside fitted pipelines.
    metadata = {
        "source": "D01 Kaggle Healthcare Provider Fraud Detection",
        "source_file_cohort": "normalized labeled train; original test scored separately and never evaluated",
        "target": "PotentialFraud, provider-level only",
        "target_is_claim_label": False,
        "feature_order": D01_FEATURE_COLUMNS,
        "feature_grain": "one row per provider",
        "observation_window_start": feature_metadata["observation_window_start"],
        "observation_cutoff": feature_metadata["observation_cutoff"],
        "prediction_type": "retrospective provider classification; reimbursement is post-adjudication",
        "provider_split_sha256": _sha256(splits_path),
        "configuration_path": str(CONFIG_PATH.relative_to(ROOT)),
        "configuration_sha256": _sha256(CONFIG_PATH),
        "model_configuration": provider_config,
        "validation_selected_thresholds": thresholds,
        "training_provider_count": int(len(partitions["train"])),
        "validation_provider_count": int(len(partitions["validation"])),
        "test_provider_count": int(len(partitions["test"])),
        "positive_counts": {name: int(y[name].sum()) for name in y},
        "fit_runtime_seconds": fit_runtime_seconds,
        "fit_warnings": fit_warnings,
        "score_distributions": {
            split_name: {score_name: _score_distribution(values)
                         for score_name, values in scores.items()}
            for split_name, scores in (("validation", val_scores), ("test", test_scores))
        },
        "random_seed": SEED,
        "feature_engineering": feature_metadata,
        "beneficiary_overlap": overlap,
        "software_versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
        "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "labels_used_for_fitting": "D01 provider labels only for supervised models; never supplied to anomaly detector fitting",
    }
    _write_json(model_dir / "model_metadata.json", metadata)

    scores_for_figures = {
        "majority_prevalence_baseline": test_scores["majority_prevalence_baseline"],
        "logistic_regression": test_scores["logistic_regression"],
        "hist_gradient_boosting": test_scores["hist_gradient_boosting"],
        "isolation_forest": test_scores["isolation_forest_normalized_score"],
        "lof_novelty": test_scores["lof_normalized_score"],
        "anomaly_ensemble": test_scores["ensemble_score"],
    }
    validation_for_figures = {
        "logistic_regression": val_scores["logistic_regression"],
        "hist_gradient_boosting": val_scores["hist_gradient_boosting"],
        "isolation_forest": val_scores["isolation_forest_normalized_score"],
        "lof_novelty": val_scores["lof_normalized_score"],
        "anomaly_ensemble": val_scores["ensemble_score"],
    }
    figure_thresholds = {
        "logistic_regression": thresholds["logistic_regression"],
        "hist_gradient_boosting": thresholds["hist_gradient_boosting"],
        "isolation_forest": thresholds["isolation_forest"],
        "lof_novelty": thresholds["lof_novelty"],
        "anomaly_ensemble": thresholds["anomaly_ensemble"],
    }
    figure_paths = _write_figures(
        _report_dir(profile) / "figures", y["test"], scores_for_figures,
        figure_thresholds, y["validation"], validation_for_figures,
        pipelines, D01_FEATURE_COLUMNS,
    )
    summary = {
        "source": "D01",
        "profile": profile,
        "claims_in_labeled_cohort": int(len(batch.claims)),
        "provider_feature_rows": int(len(features)),
        "provider_splits": split_counts,
        "positive_counts": {name: int(y[name].sum()) for name in y},
        "fit_runtime_seconds": fit_runtime_seconds,
        "fit_warnings": fit_warnings,
        "score_distributions": {
            split_name: {score_name: _score_distribution(values)
                         for score_name, values in scores.items()}
            for split_name, scores in (("validation", val_scores), ("test", test_scores))
        },
        "original_unlabeled_test_claims": int(len(original_claims)),
        "original_unlabeled_test_providers": original_provider_count,
        "original_unlabeled_test_evaluation": "not computed; labels are unavailable",
        "provider_model_test_metrics": metrics.loc[metrics["split"].eq("test")].to_dict(orient="records"),
        "validation_thresholds": thresholds,
        "runtime_seconds": float(time.perf_counter() - start_time),
        "figures": figure_paths,
        "model_directory": str(model_dir.relative_to(ROOT)),
        "feature_output": str(feature_path.relative_to(ROOT)),
        "prediction_output": str((prediction_dir / "D01_provider_scores.parquet").relative_to(ROOT)),
        "metric_grain": "provider; Phase 3 aggregate finding counts are not used as label counts",
    }
    _write_json(_report_dir(profile) / "provider_model_summary.json", summary)
    _write_json(evaluation_dir / "D01_provider_model_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "main"), default="pilot")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run(args.profile)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
