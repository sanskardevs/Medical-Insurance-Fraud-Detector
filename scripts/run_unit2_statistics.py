#!/usr/bin/env python3
"""Run the Track C Patsy/Statsmodels charge model and synthetic evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "payer-audit-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "payer-audit-cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import scipy
import seaborn as sns
import statsmodels
import yaml
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from payer_audit.anomaly import EmpiricalPercentileMap
from payer_audit.evaluation import aggregate_line_scores_to_claim, evaluate_binary_scores, select_f1_threshold
from payer_audit.preprocessing import make_trackc_categorical_encoder
from payer_audit.rules import observable_documentation_signals
from payer_audit.statistics import (
    REQUIRED_CHARGE_FORMULA,
    fit_charge_ols,
    heteroskedasticity_diagnostic,
    predict_charge_ols,
    predict_from_saved_charge_artifact,
    regression_metrics,
    serialize_charge_artifact,
)


CONFIG_PATH = ROOT / "configs/unit2.yaml"
UNIT2_CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
SEED = int(UNIT2_CONFIG["random_seed"])
MODEL_VERSION = "unit2-trackc-charge-ols-v1"
PARTITIONS = ("train", "validation", "test")
CHARGE_CONFIG = UNIT2_CONFIG["charge_model"]
REVIEW_SIGNAL_WEIGHTS = UNIT2_CONFIG["synthetic_review_signals"]
REVIEW_BUDGET_FRACTION = float(UNIT2_CONFIG["thresholds"]["top_k_review_fraction"])
if CHARGE_CONFIG["formula"] != REQUIRED_CHARGE_FORMULA:
    raise ValueError("configs/unit2.yaml formula does not match the required Unit II formula.")


def combine_observable_review_scores(documentation_signal: Any, charge_percentile: Any) -> np.ndarray:
    """Combine time-aware documentation and normalized charge review signals."""
    documentation = np.asarray(documentation_signal, dtype=np.float64).reshape(-1)
    charge = np.asarray(charge_percentile, dtype=np.float64).reshape(-1)
    if len(documentation) != len(charge):
        raise ValueError("Documentation and charge score counts differ.")
    if not np.isfinite(documentation).all() or not np.isfinite(charge).all():
        raise ValueError("Observable review signals must be finite.")
    doc_weight = float(REVIEW_SIGNAL_WEIGHTS["phantom_documentation_rule_weight"])
    charge_weight = float(REVIEW_SIGNAL_WEIGHTS["phantom_charge_residual_percentile_weight"])
    if not np.isclose(doc_weight + charge_weight, 1.0):
        raise ValueError("Configured observable review signal weights must sum to one.")
    return doc_weight * documentation + charge_weight * charge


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


def _load_profile(profile: str, *, holdout: bool = False) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Path]]:
    base = ROOT / "data/synthetic" / profile
    lines = pd.read_parquet(base / "claim_lines.parquet")
    lines["claim_id"] = lines["claim_id"].astype("string")
    lines["line_id"] = lines["line_id"].astype("string")
    split_root = ROOT / "data/splits"
    suffix = "provider_holdout" if holdout else "chronological"
    if profile == "external_validation":
        split_stem = "external_validation"
    else:
        split_stem = profile
    line_manifest = split_root / f"{split_stem}_{suffix}_lines.csv"
    claim_manifest = split_root / f"{split_stem}_{suffix}_claims.csv"
    if holdout:
        line_partition_column = "provider_group_partition"
    else:
        line_partition_column = "partition"
    manifest = pd.read_csv(line_manifest, dtype={"claim_id": "string", "dataset_id": "string"})
    manifest["line_id"] = manifest["line_id"].astype("string")
    keys = ["claim_id", "line_id"]
    line_manifest = manifest[keys + [line_partition_column]].rename(columns={line_partition_column: "partition"})
    if line_manifest.duplicated(keys).any() or lines.duplicated(keys).any():
        raise ValueError(f"{profile} line split manifest or source line table has duplicate claim/line keys.")
    tagged = lines.merge(line_manifest, on=keys, how="left", validate="one_to_one")
    if len(tagged) != len(lines) or tagged["partition"].isna().any():
        raise ValueError(f"{profile} line manifest is incomplete or multiplies source rows.")
    claim_splits = pd.read_csv(claim_manifest, dtype={"claim_id": "string"})
    claim_partition_column = "provider_group_partition" if holdout else "partition"
    if claim_splits["claim_id"].duplicated().any():
        raise ValueError(f"{profile} claim split has duplicate claim identifiers.")
    per_claim = tagged.groupby("claim_id")["partition"].nunique()
    if int((per_claim > 1).sum()):
        raise ValueError(f"{profile} line splits break claim groups.")
    if set(tagged["partition"].unique()) != set(PARTITIONS):
        raise ValueError(f"Unexpected partitions in {line_manifest}: {sorted(tagged['partition'].unique())}")
    data = {part: tagged.loc[tagged["partition"].eq(part)].copy() for part in PARTITIONS}
    info = {
        "line_manifest_path": split_root / f"{split_stem}_{suffix}_lines.csv",
        "claim_manifest_path": split_root / f"{split_stem}_{suffix}_claims.csv",
        "split_method": "provider_group_holdout" if holdout else "chronological",
        "line_rows_by_partition": {part: int(len(data[part])) for part in PARTITIONS},
        "claim_rows_by_partition": {part: int((claim_splits[claim_partition_column] == part).sum()) for part in PARTITIONS},
        "line_partition_unique_per_claim": True,
        "label_or_truth_columns_loaded": False,
    }
    return tagged, data, info


def _load_labels(profile: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    label_dir = ROOT / "data/labels" / f"SYNTH_{profile.upper()}"
    return (
        pd.read_parquet(label_dir / "line_labels.parquet"),
        pd.read_parquet(label_dir / "claim_labels.parquet"),
    )


def _write_residual_figures(report_dir: Path, fit: Any, validation: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    paths = []
    training = fit.training_predictions
    raw = training["raw_residual"].to_numpy(dtype=float)
    internal = training["internally_studentized_training_residual"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(raw, bins=60, kde=False, ax=ax, color="#457b9d")
    ax.axvline(0, color="black", linestyle="--")
    ax.set(xlabel="Actual billed amount − expected billed amount (USD)", ylabel="Training line count",
           title="Track C training residual histogram")
    path = figure_dir / "ols_residual_histogram.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); paths.append(str(path))

    sample = training.sample(min(len(training), 12000), random_state=SEED) if len(training) > 12000 else training
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(sample["expected_billed_amt"], sample["actual_billed_amt"], alpha=0.22, s=8, color="#2a9d8f")
    lower = min(sample["expected_billed_amt"].min(), sample["actual_billed_amt"].min())
    upper = max(sample["expected_billed_amt"].max(), sample["actual_billed_amt"].max())
    ax.plot([lower, upper], [lower, upper], color="#e76f51", linestyle="--", label="Perfect prediction")
    ax.set(xlabel="Expected billed amount (USD)", ylabel="Actual billed amount (USD)", title="OLS actual versus predicted (training sample)")
    ax.legend()
    path = figure_dir / "ols_actual_vs_predicted.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); paths.append(str(path))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sample["expected_billed_amt"], sample["raw_residual"], alpha=0.22, s=8, color="#6a4c93")
    ax.axhline(0, color="#e76f51", linestyle="--")
    ax.set(xlabel="Fitted billed amount (USD)", ylabel="Raw residual (USD)", title="OLS fitted values versus training residuals")
    path = figure_dir / "ols_fitted_vs_residual.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); paths.append(str(path))

    # Q-Q plot uses Statsmodels internally studentized training residuals.
    fig, ax = plt.subplots(figsize=(7, 6))
    qq_sample = np.sort(internal[np.isfinite(internal)])
    qq_probabilities = (np.arange(1, len(qq_sample) + 1, dtype=float) - 0.5) / len(qq_sample)
    theoretical = norm.ppf(qq_probabilities)
    ax.scatter(theoretical, qq_sample, s=8, alpha=0.5, color="#457b9d")
    qq_lower = min(float(theoretical.min()), float(qq_sample.min()))
    qq_upper = max(float(theoretical.max()), float(qq_sample.max()))
    ax.plot([qq_lower, qq_upper], [qq_lower, qq_upper], color="#e76f51", linestyle="--")
    ax.set_title("Q-Q plot of internally studentized training residuals")
    ax.set_xlabel("Theoretical normal quantiles"); ax.set_ylabel("Observed internal studentized residual")
    path = figure_dir / "ols_qq_plot.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); paths.append(str(path))

    residual_by_specialty = training[["specialty", "raw_residual"]].copy()
    top_specialties = residual_by_specialty["specialty"].value_counts().head(20).index
    residual_by_specialty = residual_by_specialty.loc[residual_by_specialty["specialty"].isin(top_specialties)]
    fig, ax = plt.subplots(figsize=(12, 6))
    specialty_order = residual_by_specialty["specialty"].drop_duplicates().tolist()
    specialty_values = [
        residual_by_specialty.loc[residual_by_specialty["specialty"].eq(name), "raw_residual"].to_numpy()
        for name in specialty_order
    ]
    ax.boxplot(specialty_values, tick_labels=specialty_order, showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#90be6d"})
    ax.axhline(0, color="#e76f51", linestyle="--")
    ax.set(xlabel="Synthetic specialty", ylabel="Raw residual (USD)", title="Training residual distribution by specialty")
    ax.tick_params(axis="x", rotation=35)
    path = figure_dir / "ols_residual_by_specialty.png"; fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig); paths.append(str(path))
    return paths


def _evaluate_subtype(
    score: np.ndarray,
    labels: np.ndarray,
    *,
    profile: str,
    split_method: str,
    split: str,
    observation_grain: str,
    subtype: str,
    signal: str,
    frozen_threshold: float | None = None,
    threshold_source: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if frozen_threshold is None:
        selection = select_f1_threshold(labels, score)
        threshold = float(selection["threshold"])
        threshold_source = f"{profile} {split_method} validation labels only"
    else:
        selection = {"threshold": float(frozen_threshold), "selection_metric": "frozen_validation_threshold", "frozen_before_evaluation": True}
        threshold = float(frozen_threshold)
    metrics = evaluate_binary_scores(labels, score, threshold=threshold,
                                     review_budget_fraction=REVIEW_BUDGET_FRACTION)
    row = {
        "source": "Track C synthetic", "profile": profile, "split_method": split_method, "split": split,
        "observation_grain": observation_grain, "target": subtype, "signal": signal,
        **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
        "threshold_source": threshold_source,
        "confusion_tn": metrics["confusion_matrix"]["tn"], "confusion_fp": metrics["confusion_matrix"]["fp"],
        "confusion_fn": metrics["confusion_matrix"]["fn"], "confusion_tp": metrics["confusion_matrix"]["tp"],
        "label_provenance": "synthetic scenario label, used only after predictions for evaluation",
    }
    return row, {**selection, "threshold": threshold, "signal": signal, "split_method": split_method,
                 "observation_grain": observation_grain, "target": subtype, "validation_only": frozen_threshold is None}


def _merge_eval_labels(pred: pd.DataFrame, line_labels: pd.DataFrame, profile: str, split: str) -> pd.DataFrame:
    selected = line_labels[["source", "claim_id", "line_id", "is_upcoding", "is_phantom_billing"]]
    joined = pred.merge(selected, on=["source", "claim_id", "line_id"], how="inner", validate="one_to_one")
    if len(joined) != len(pred):
        raise ValueError(f"{profile}/{split} statistical predictions did not reconcile one-to-one to source labels.")
    return joined


def _write_categorical_demo(train_lines: pd.DataFrame, report_dir: Path) -> dict[str, Any]:
    encoder = make_trackc_categorical_encoder()
    source = train_lines[["specialty", "cpt_code", "setting"]].copy()
    transformed = encoder.fit_transform(source)
    result = {
        "source": "Track C DEMO training lines only",
        "rows_fit": int(len(source)),
        "categorical_columns": ["specialty", "cpt_code", "setting"],
        "level_counts": {col: int(source[col].nunique()) for col in source},
        "one_hot_output_columns": int(transformed.shape[1]),
        "transformed_shape": [int(x) for x in transformed.shape],
        "encoder": "ColumnTransformer + SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown='ignore')",
        "purpose": "syllabus demonstration only; D01 has no observed provider specialty and this encoder is not a separate predictive model",
        "fit_partition": "chronological training only",
    }
    _write_json(report_dir / "categorical_encoding_demo.json", result)
    del transformed, encoder, source
    return result


def _write_figures(report_dir: Path, fit: Any, validation: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    return _write_residual_figures(report_dir, fit, validation, test)


def _run_one_split(
    profile: str,
    split_method: str,
    *,
    report_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    tagged, data, split_info = _load_profile(profile, holdout=(split_method == "provider_group_holdout"))
    train_lines = data["train"]
    fit = fit_charge_ols(train_lines, thread_limit=int(CHARGE_CONFIG["thread_limit"]))
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = serialize_charge_artifact(fit, model_dir / "charge_ols_artifact.json")
    design_info_reloaded = patsy.dmatrix(
        REQUIRED_CHARGE_FORMULA.split("~", 1)[1].strip(),
        pd.DataFrame({
            "specialty": pd.Categorical([fit.design.schema["specialty_levels"][0]], categories=fit.design.schema["specialty_levels"]),
            "cpt_code": pd.Categorical([fit.design.schema["cpt_code_levels"][0]], categories=fit.design.schema["cpt_code_levels"]),
            "patient_complexity": [0.0],
        }), return_type="dataframe",
    ).design_info
    fit.design.design_info = design_info_reloaded
    # Prediction schema and saved coefficients must reproduce Statsmodels predictions.
    val_pred, val_handling = predict_charge_ols(fit, data["validation"])
    test_pred, test_handling = predict_charge_ols(fit, data["test"])
    train_pred = fit.training_predictions.copy()
    train_pred["prediction_status"] = "TRAINING_FIT"
    train_pred["training_combination_supported"] = True
    train_pred["source"] = "SYNTH"
    train_pred["profile"] = profile
    train_pred["model_version"] = MODEL_VERSION
    train_pred["split"] = "train"
    train_pred["observation_cutoff"] = train_pred.get("submission_date")
    train_pred["review_status"] = np.where(train_pred["positive_charge_residual"] > 0, "REVIEW_SIGNAL", "NO_POSITIVE_RESIDUAL")
    train_pred["evidence_provenance"] = "Training residual; in-sample diagnostic, not a holdout prediction"
    for part, frame in (("validation", val_pred), ("test", test_pred)):
        frame["source"] = "SYNTH"; frame["profile"] = profile; frame["model_version"] = MODEL_VERSION
        frame["split"] = part; frame["observation_cutoff"] = frame.get("submission_date")
        frame["review_status"] = np.where(frame["positive_charge_residual"] > 0, "REVIEW_SIGNAL", "NO_POSITIVE_RESIDUAL")
        frame["evidence_provenance"] = "Submitted charge compared with frozen specialty-code-complexity OLS expectation; review signal only"
    train_pred.to_parquet(output_dir / f"{profile}_{split_method}_train_predictions.parquet", index=False, compression="zstd")
    val_pred.to_parquet(output_dir / f"{profile}_{split_method}_validation_predictions.parquet", index=False, compression="zstd")
    test_pred.to_parquet(output_dir / f"{profile}_{split_method}_test_predictions.parquet", index=False, compression="zstd")

    # Check saved/reconstructed schema and coefficients without serializing Patsy design_info.
    reloaded_prediction, reloaded_frame, reload_handling = predict_from_saved_charge_artifact(
        artifact, data["validation"].head(2048)
    )
    direct, _ = predict_charge_ols(fit, data["validation"].head(2048))
    if len(reloaded_prediction) != len(direct) or not np.allclose(
        reloaded_prediction, direct["expected_billed_amt"].to_numpy(dtype=float), rtol=1e-9, atol=1e-8
    ):
        raise AssertionError("Saved Statsmodels/Patsy schema reload changed held-out charge predictions.")
    reload_info = {
        "artifact_strategy": "JSON formula + frozen categorical levels/contrasts + ordered coefficients + training residual scale; Patsy design_info rebuilt at load",
        "reload_rows": int(len(reloaded_prediction)),
        "reload_unknown_category_rows": int(reload_handling["unknown_category_rows"]),
        "maximum_absolute_prediction_difference": float(np.max(np.abs(reloaded_prediction - direct["expected_billed_amt"].to_numpy(dtype=float)))) if len(reloaded_prediction) else 0.0,
    }
    _write_json(model_dir / "reload_prediction_check.json", reload_info)
    coefficient_frame = pd.DataFrame({
        "feature": fit.design.schema["feature_names"],
        "coefficient": np.asarray(fit.result.params, dtype=float),
        "standard_error_hc3": np.asarray(fit.robust_result.bse, dtype=float),
        "p_value_hc3": np.asarray(fit.robust_result.pvalues, dtype=float),
    })
    coefficient_frame.to_csv(model_dir / "coefficients_hc3.csv", index=False)
    summary_text = fit.result.summary().as_text()
    robust_text = coefficient_frame[["feature", "coefficient", "standard_error_hc3", "p_value_hc3"]].to_string(index=False)
    (report_dir / "ols_summary.txt").write_text(
        summary_text
        + "\n\nHC3 robust coefficient inference (authoritative standard errors and p-values):\n"
        + robust_text
        + "\n\nThe overall F statistic above uses classical OLS covariance; HC3 values are listed separately.\n",
        encoding="utf-8",
    )

    metrics_rows = []
    for split, pred in (("train", train_pred), ("validation", val_pred), ("test", test_pred)):
        values = regression_metrics(pred, include_unseen_pairs=False)
        metrics_rows.append({"profile": profile, "split_method": split_method, "split": split, **values,
                             "observation_grain": "synthetic claim line", "target": "submitted billed_amt in USD",
                             "model_version": MODEL_VERSION})
    diagnostics = {
        "training_influence": fit.metadata["training_influence"],
        "residual_scale_training_sqrt_mse": fit.metadata["residual_scale_training_sqrt_mse"],
        "zero_or_invalid_residual_scale": bool(fit.metadata["residual_scale_training_sqrt_mse"] <= 0),
        "internal_studentized_residual_source": "training observations only; Statsmodels OLSInfluence",
        "heldout_scaled_residual_definition": "(actual_billed_amt - expected_billed_amt) / sqrt(training OLS residual MSE)",
        "validation_prediction_coverage": val_handling,
        "test_prediction_coverage": test_handling,
        "validation_heteroskedasticity": heteroskedasticity_diagnostic(val_pred["actual_billed_amt"], val_pred["expected_billed_amt"]) if not val_pred.empty else {"status": "NOT_EVALUABLE"},
        "test_heteroskedasticity": heteroskedasticity_diagnostic(test_pred["actual_billed_amt"], test_pred["expected_billed_amt"]) if not test_pred.empty else {"status": "NOT_EVALUABLE"},
        "interpretation": "positive residuals are charge deviation review signals, not confirmation of upcoding",
        "heldout_scale_refit": False,
    }
    return {
        "profile": profile,
        "split_method": split_method,
        "fit": fit,
        "train_predictions": train_pred,
        "validation_predictions": val_pred,
        "test_predictions": test_pred,
        "split_info": split_info,
        "regression_metrics": metrics_rows,
        "diagnostics": diagnostics,
        "categorical_encoder_demo": _write_categorical_demo(train_lines, report_dir) if split_method == "chronological" else None,
        "reload_check": reload_info,
        "artifact": artifact,
        "tagged_lines": tagged,
        "data": data,
    }


def _time_aware_rule_signal(profile: str, split_data: dict[str, pd.DataFrame], labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    documents = pd.read_parquet(ROOT / "data/synthetic" / profile / "service_documentation_demo.parquet")
    signals = {}
    for split, lines in split_data.items():
        if lines.empty:
            signals[split] = pd.DataFrame(columns=["source", "claim_id", "line_id", "documentation_review_signal", "documentation_reason"])
            continue
        signals[split] = observable_documentation_signals(lines, documents, cutoff_column="submission_date")
    return signals


def _join_predictions_and_docs(prediction: pd.DataFrame, signal: pd.DataFrame) -> pd.DataFrame:
    right = signal[["source", "claim_id", "line_id", "documentation_review_signal", "documentation_reason",
                    "documentation_observed_at", "documentation_available_at_cutoff", "documentation_cutoff", "rule_provenance"]]
    result = prediction.merge(right, on=["source", "claim_id", "line_id"], how="left", validate="one_to_one")
    result["documentation_review_signal"] = result["documentation_review_signal"].fillna(0).astype("int8")
    result["training_combination_supported"] = result.get("training_combination_supported", pd.Series(True, index=result.index)).fillna(False).astype(bool)
    return result


def _evaluate_trackc_profile(
    *,
    profile: str,
    split_method: str,
    report_dir: Path,
    pred_sets: dict[str, pd.DataFrame],
    split_data: dict[str, pd.DataFrame],
    include_test: bool,
    frozen_thresholds: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    line_labels, claim_labels = _load_labels(profile)
    doc_signals = _time_aware_rule_signal(profile, split_data, line_labels)
    full: dict[str, pd.DataFrame] = {}
    for split in pred_sets:
        full[split] = _join_predictions_and_docs(pred_sets[split], doc_signals[split])
    eligible = {split: frame.loc[frame["training_combination_supported"].astype(bool)].copy() for split, frame in full.items()}
    line_targets: dict[str, dict[str, np.ndarray]] = {}
    for split, frame in eligible.items():
        labeled = _merge_eval_labels(frame, line_labels, profile, split)
        positive_charge = np.maximum(labeled["scaled_residual"].to_numpy(dtype=float), 0)
        line_targets[split] = {
            "line_frame": labeled,
            "positive_charge_residual": positive_charge,
        }

    # Normalization uses only validation scores and is frozen for test/external data.
    val_positive = line_targets["validation"]["positive_charge_residual"]
    charge_normalizer = EmpiricalPercentileMap().fit(val_positive)
    line_val = line_targets["validation"]["line_frame"]
    doc_val = line_val["documentation_review_signal"].to_numpy(dtype=float)
    val_charge_percentile = charge_normalizer.transform(val_positive)
    validation_scores = {
        "is_upcoding:positive_charge_residual:line": val_positive,
        "is_phantom_billing:unit1_documentation_rule:line": doc_val,
        "is_phantom_billing:statistical_charge_residual:line": val_charge_percentile,
        "is_phantom_billing:combined_observable_review:line": combine_observable_review_scores(doc_val, val_charge_percentile),
    }
    selected: dict[str, Any] = {}
    subtype_rows: list[dict[str, Any]] = []
    validation_labels = line_val
    for key, score in validation_scores.items():
        target, _, grain = key.split(":")
        row, selection = _evaluate_subtype(score, validation_labels[target].astype(int).to_numpy(), profile=profile,
                                           split_method=split_method, split="validation", observation_grain=grain,
                                           subtype=target, signal=key.split(":")[1])
        subtype_rows.append(row)
        selected[key] = {
            **selection,
            "threshold_source": f"{profile} {split_method} validation line labels only",
            "score_definition": key.split(":")[1],
        }

    def build_claim_eval(frame: pd.DataFrame, score_name: str, target: str, score: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        temp = frame[["source", "claim_id", "line_id", target]].copy()
        temp[score_name] = score
        agg = aggregate_line_scores_to_claim(temp, score_column=score_name, label_column=target)
        claim_truth = claim_labels[["source", "claim_id", target]].drop_duplicates(["source", "claim_id"])
        joined = agg.merge(claim_truth, on=["source", "claim_id"], how="inner", validate="one_to_one", suffixes=("_line_agg", "_claim_label"))
        agree = bool(joined[f"{target}_line_agg"].equals(joined[f"{target}_claim_label"]))
        return joined, joined[score_name].to_numpy(dtype=float), joined[f"{target}_claim_label"].astype(int).to_numpy()

    # Claim-level thresholds are independently selected on validation claim labels.
    claim_thresholds: dict[str, float] = {}
    for target, signals in (("is_upcoding", ["positive_charge_residual"]),
                            ("is_phantom_billing", ["unit1_documentation_rule", "statistical_charge_residual", "combined_observable_review"])):
        frame = line_val
        for signal_name in signals:
            key = f"{target}:{signal_name}:claim"
            if target == "is_upcoding":
                line_score = val_positive
            elif signal_name == "unit1_documentation_rule":
                line_score = doc_val
            elif signal_name == "statistical_charge_residual":
                line_score = val_charge_percentile
            else:
                line_score = combine_observable_review_scores(doc_val, val_charge_percentile)
            claim_frame, claim_score, claim_y = build_claim_eval(frame, signal_name, target, line_score)
            claim_thresholds[key] = float(select_f1_threshold(claim_y, claim_score)["threshold"])
            selected[key] = {"threshold": claim_thresholds[key], "selection_metric": "validation_f1", "selection_grain": "claim",
                             "threshold_source": f"{profile} {split_method} validation claims only", "aggregation": "maximum eligible line score; any-positive claim label"}
            if signal_name == signals[0]:
                selected[f"{target}:claim_label_agreement"] = {
                    "claim_rows_compared": len(claim_frame),
                    "line_any_positive_matches_claim_label": bool(claim_frame[f"{target}_line_agg"].equals(claim_frame[f"{target}_claim_label"])),
                }
            metrics = evaluate_binary_scores(claim_y, claim_score, threshold=claim_thresholds[key],
                                             review_budget_fraction=REVIEW_BUDGET_FRACTION)
            subtype_rows.append({
                "source": "Track C synthetic", "profile": profile, "split_method": split_method, "split": "validation",
                "observation_grain": "claim", "target": target, "signal": signal_name,
                **{k:v for k,v in metrics.items() if k != "confusion_matrix"},
                "threshold_source": "chronological validation claim labels only",
                "confusion_tn": metrics["confusion_matrix"]["tn"], "confusion_fp": metrics["confusion_matrix"]["fp"],
                "confusion_fn": metrics["confusion_matrix"]["fn"], "confusion_tp": metrics["confusion_matrix"]["tp"],
                "label_provenance": "synthetic scenario label used after predictions for evaluation",
            })

    external_norm = {**charge_normalizer.to_dict(), "reference_sorted_values": charge_normalizer.sorted_reference.tolist()}
    test_splits = ["test"] if include_test and "test" in eligible else []
    if profile == "main" and split_method == "chronological" and include_test:
        external_norm["external_validation_profile"] = "independently simulated using the same simulator family; not real-world validation"

    for split in test_splits:
        frame = line_targets[split]["line_frame"]
        score_positive = line_targets[split]["positive_charge_residual"]
        charge_pct = charge_normalizer.transform(score_positive)
        doc = frame["documentation_review_signal"].to_numpy(dtype=float)
        scores_by_target = {
            "is_upcoding": {"positive_charge_residual": score_positive},
            "is_phantom_billing": {
                "unit1_documentation_rule": doc,
                "statistical_charge_residual": charge_pct,
                "combined_observable_review": combine_observable_review_scores(doc, charge_pct),
            },
        }
        for target, signals in scores_by_target.items():
            y_line = frame[target].astype(int).to_numpy()
            for signal_name, score in signals.items():
                key = f"{target}:{signal_name}:line"
                metrics = evaluate_binary_scores(y_line, score, threshold=float(selected[key]["threshold"]),
                                                 review_budget_fraction=REVIEW_BUDGET_FRACTION)
                subtype_rows.append({
                    "source": "Track C synthetic", "profile": profile, "split_method": split_method, "split": split,
                    "observation_grain": "line", "target": target, "signal": signal_name,
                    **{k:v for k,v in metrics.items() if k != "confusion_matrix"},
                    "threshold_source": f"{profile} {split_method} validation lines only",
                    "confusion_tn": metrics["confusion_matrix"]["tn"], "confusion_fp": metrics["confusion_matrix"]["fp"],
                    "confusion_fn": metrics["confusion_matrix"]["fn"], "confusion_tp": metrics["confusion_matrix"]["tp"],
                    "label_provenance": "synthetic scenario label used after predictions for evaluation",
                })
        for target, signals in (("is_upcoding", ["positive_charge_residual"]),
                                ("is_phantom_billing", ["unit1_documentation_rule", "statistical_charge_residual", "combined_observable_review"])):
            for signal_name in signals:
                if target == "is_upcoding": line_score = score_positive
                elif signal_name == "unit1_documentation_rule": line_score = doc
                elif signal_name == "statistical_charge_residual": line_score = charge_pct
                else: line_score = combine_observable_review_scores(doc, charge_pct)
                claim_frame, claim_score, claim_y = build_claim_eval(frame, signal_name, target, line_score)
                key = f"{target}:{signal_name}:claim"
                metrics = evaluate_binary_scores(claim_y, claim_score, threshold=float(selected[key]["threshold"]),
                                                 review_budget_fraction=REVIEW_BUDGET_FRACTION)
                subtype_rows.append({
                    "source": "Track C synthetic", "profile": profile, "split_method": split_method, "split": split,
                    "observation_grain": "claim", "target": target, "signal": signal_name,
                    **{k:v for k,v in metrics.items() if k != "confusion_matrix"},
                    "threshold_source": f"{profile} {split_method} validation claims only",
                    "confusion_tn": metrics["confusion_matrix"]["tn"], "confusion_fp": metrics["confusion_matrix"]["fp"],
                    "confusion_fn": metrics["confusion_matrix"]["fn"], "confusion_tp": metrics["confusion_matrix"]["tp"],
                    "label_provenance": "synthetic scenario label used after predictions for evaluation",
                })

    # Persist operational prediction evidence without evaluation labels.
    operational_root = ROOT / "data/processed/unit2" / profile / "statistical_predictions"
    operational_root.mkdir(parents=True, exist_ok=True)
    for split, frame in full.items():
        score_raw = np.maximum(frame["scaled_residual"].to_numpy(dtype=float), 0)
        charge_pct = charge_normalizer.transform(score_raw)
        doc_score = frame["documentation_review_signal"].to_numpy(dtype=float)
        frame["charge_residual_percentile"] = charge_pct
        frame["combined_observable_review_score"] = combine_observable_review_scores(doc_score, charge_pct)
        up_key = "is_upcoding:positive_charge_residual:line"
        doc_key = "is_phantom_billing:unit1_documentation_rule:line"
        combined_key = "is_phantom_billing:combined_observable_review:line"
        if up_key in selected:
            up_threshold = float(selected[up_key]["threshold"])
            frame["upcoding_residual_threshold"] = up_threshold
            frame["upcoding_residual_review_status"] = np.where(score_raw >= up_threshold, "REVIEW", "NO_REVIEW_SIGNAL")
        if doc_key in selected:
            frame["phantom_documentation_threshold"] = float(selected[doc_key]["threshold"])
            frame["phantom_documentation_review_status"] = np.where(doc_score >= float(selected[doc_key]["threshold"]), "REVIEW", "NO_REVIEW_SIGNAL")
        if combined_key in selected:
            frame["combined_observable_review_threshold"] = float(selected[combined_key]["threshold"])
            frame["combined_observable_review_status"] = np.where(frame["combined_observable_review_score"] >= float(selected[combined_key]["threshold"]), "REVIEW", "NO_REVIEW_SIGNAL")
        frame["review_status"] = frame.get("upcoding_residual_review_status", "NOT_EVALUABLE")
        unsupported = ~frame["training_combination_supported"].astype(bool)
        frame.loc[unsupported, "review_status"] = "NOT_EVALUABLE_UNSEEN_TRAINING_COMBINATION"
        frame["review_threshold_source"] = f"{profile} {split_method} validation only"
        frame["review_status_provenance"] = "Review status summarizes an observable review signal; it is not a fraud adjudication"
        frame.to_parquet(operational_root / f"{profile}_{split_method}_{split}_predictions.parquet", index=False, compression="zstd")

        scored = frame.loc[frame["training_combination_supported"].astype(bool)].copy()
        if not scored.empty:
            claim_keys = ["source", "claim_id"]
            claim_rows = (
                scored.groupby(claim_keys, as_index=False, sort=False)
                .agg(
                    provider_id=("provider_id", "first"),
                    observation_cutoff=("submission_date", "max"),
                    expected_billed_amt=("expected_billed_amt", "sum"),
                    actual_billed_amt=("actual_billed_amt", "sum"),
                    raw_residual=("raw_residual", "sum"),
                    training_residual_scale=("training_residual_scale", "first"),
                    positive_charge_residual=("positive_charge_residual", "max"),
                    documentation_review_signal=("documentation_review_signal", "max"),
                    charge_residual_percentile=("charge_residual_percentile", "max"),
                    combined_observable_review_score=("combined_observable_review_score", "max"),
                    scored_line_count=("line_id", "size"),
                )
            )
            claim_rows["scaled_residual"] = claim_rows["raw_residual"] / claim_rows["training_residual_scale"].replace(0, np.nan)
            claim_rows["observation_grain"] = "claim"
            claim_rows["profile"] = profile
            claim_rows["split"] = split
            claim_rows["model_version"] = MODEL_VERSION
            claim_rows["training_combination_supported"] = True
            claim_up_key = "is_upcoding:positive_charge_residual:claim"
            claim_doc_key = "is_phantom_billing:unit1_documentation_rule:claim"
            claim_combined_key = "is_phantom_billing:combined_observable_review:claim"
            if claim_up_key in selected:
                claim_rows["upcoding_residual_threshold"] = float(selected[claim_up_key]["threshold"])
                claim_rows["upcoding_residual_review_status"] = np.where(claim_rows["positive_charge_residual"] >= float(selected[claim_up_key]["threshold"]), "REVIEW", "NO_REVIEW_SIGNAL")
            if claim_doc_key in selected:
                claim_rows["phantom_documentation_threshold"] = float(selected[claim_doc_key]["threshold"])
                claim_rows["phantom_documentation_review_status"] = np.where(claim_rows["documentation_review_signal"] >= float(selected[claim_doc_key]["threshold"]), "REVIEW", "NO_REVIEW_SIGNAL")
            if claim_combined_key in selected:
                claim_rows["combined_observable_review_threshold"] = float(selected[claim_combined_key]["threshold"])
                claim_rows["combined_observable_review_status"] = np.where(claim_rows["combined_observable_review_score"] >= float(selected[claim_combined_key]["threshold"]), "REVIEW", "NO_REVIEW_SIGNAL")
            claim_rows["review_status"] = claim_rows.get("upcoding_residual_review_status", "NOT_EVALUABLE")
            claim_rows["review_status_provenance"] = "Maximum supported line review score aggregated to claim; no evaluation label included"
            claim_rows.to_parquet(operational_root / f"{profile}_{split_method}_{split}_claim_predictions.parquet", index=False, compression="zstd")

    _write_json(report_dir / f"{profile}_{split_method}_documentation_rule_summary.json", {
        "rule": "Unit I observable documentation signal evaluated at each line submission_date cutoff",
        "hidden_service_truth_loaded": False,
        "service_events_table_loaded": False,
        "documentation_rows": int(sum(len(x) for x in doc_signals.values())),
        "review_signals_by_split": {split: int(frame["documentation_review_signal"].sum()) for split, frame in doc_signals.items()},
        "interpretation": "missing or mismatched documentation is a review signal and does not establish service non-occurrence",
        "timestamp_policy": "observed_at must be on or before the line's submission_date; service_date must be on or before submission_date",
        "normalization": {"method": "empirical validation CDF of positive scaled charge residual", "reference_count": len(val_positive),
                          "reference_sorted_values": np.sort(val_positive).tolist()},
        "label_grain": "line for line metrics; claim label is compared with any-positive aggregation of eligible line labels",
    })
    return pd.DataFrame(subtype_rows), selected, external_norm


def run(profile: str) -> dict[str, Any]:
    started = time.perf_counter()
    report_dir = _report_dir(profile); report_dir.mkdir(parents=True, exist_ok=True)
    output_dir = ROOT / "data/processed/unit2" / profile / "statistical_predictions"
    model_dir = ROOT / "models/unit2" / profile / "TrackC"
    primary = _run_one_split(profile, "chronological", report_dir=report_dir, model_dir=model_dir,
                             output_dir=output_dir)
    _write_json(report_dir / "design_matrix_summary.json", {
        **primary["fit"].metadata,
        "split_manifest": str(primary["split_info"]["line_manifest_path"].relative_to(ROOT)),
        "split_manifest_sha256": _sha256(primary["split_info"]["line_manifest_path"]),
        "split_counts": primary["split_info"],
        "categorical_encoding_demo": primary["categorical_encoder_demo"],
        "unknown_category_policy": "rows with category levels unseen in training receive no prediction; known levels with a pair not observed in training are flagged and excluded from primary metrics",
    })
    _write_json(report_dir / "residual_diagnostics.json", primary["diagnostics"])
    regression_rows = list(primary["regression_metrics"])
    figures = _write_figures(report_dir, primary["fit"], primary["validation_predictions"], primary["test_predictions"])
    subtype_rows, thresholds, normalization = _evaluate_trackc_profile(
        profile=profile, split_method="chronological", report_dir=report_dir,
        pred_sets={"validation": primary["validation_predictions"], "test": primary["test_predictions"]},
        split_data=primary["data"], include_test=True,
    )
    subtype_frames = [subtype_rows]
    _write_json(model_dir / "statistical_score_normalization.json", normalization)
    # Pilot is a development profile. Main adds provider-group robustness and a frozen independent simulation.
    robustness: dict[str, Any] = {}
    if profile == "main":
        holdout_report_dir = report_dir / "provider_group_holdout"
        holdout_report_dir.mkdir(parents=True, exist_ok=True)
        holdout = _run_one_split(profile, "provider_group_holdout", report_dir=holdout_report_dir,
                                 model_dir=model_dir / "provider_group_holdout",
                                 output_dir=output_dir / "provider_group_holdout")
        _write_json(holdout_report_dir / "design_matrix_summary.json", holdout["fit"].metadata)
        _write_json(holdout_report_dir / "residual_diagnostics.json", holdout["diagnostics"])
        regression_rows.extend(holdout["regression_metrics"])
        holdout_rows, holdout_thresholds, _ = _evaluate_trackc_profile(
            profile=profile, split_method="provider_group_holdout", report_dir=holdout_report_dir,
            pred_sets={"validation": holdout["validation_predictions"], "test": holdout["test_predictions"]},
            split_data=holdout["data"], include_test=True,
        )
        _write_json(model_dir / "provider_group_holdout" / "threshold_selection.json", holdout_thresholds)
        subtype_frames.append(holdout_rows)
        thresholds["provider_group_holdout"] = holdout_thresholds
        robustness["provider_group_holdout"] = {
            "regression_metrics": holdout["regression_metrics"],
            "test_rows": holdout["split_info"]["line_rows_by_partition"]["test"],
            "interpretation": "separate provider-group generalization experiment; date ranges overlap and it is not a prospective temporal estimate",
        }

        # Frozen main model is applied to all independently generated external lines; labels are loaded only for scoring.
        ext_tagged = pd.read_parquet(ROOT / "data/synthetic/external_validation/claim_lines.parquet")
        ext_predictions, ext_handling = predict_charge_ols(primary["fit"], ext_tagged)
        ext_predictions["source"] = "SYNTH"; ext_predictions["profile"] = "external_validation"
        ext_predictions["model_version"] = MODEL_VERSION; ext_predictions["split"] = "external_validation"
        ext_predictions["observation_cutoff"] = ext_predictions.get("submission_date")
        ext_predictions["evidence_provenance"] = "Frozen main chronological OLS; independent simulator-family profile"
        ext_dir = ROOT / "data/processed/unit2/external_validation/statistical_predictions"; ext_dir.mkdir(parents=True, exist_ok=True)
        ext_rule = observable_documentation_signals(
            ext_tagged,
            pd.read_parquet(ROOT / "data/synthetic/external_validation/service_documentation_demo.parquet"),
            cutoff_column="submission_date",
        )
        ext_full = ext_predictions.merge(ext_rule[["source", "claim_id", "line_id", "documentation_review_signal", "documentation_reason",
                                                  "documentation_observed_at", "documentation_available_at_cutoff", "documentation_cutoff", "rule_provenance"]],
                                         on=["source", "claim_id", "line_id"], how="left", validate="one_to_one")
        ext_full["documentation_review_signal"] = ext_full["documentation_review_signal"].fillna(0).astype("int8")
        ext_labels, ext_claim_labels = _load_labels("external_validation")
        ext_labeled = _merge_eval_labels(ext_full, ext_labels, "external_validation", "external_validation")
        ext_supported = ext_labeled.loc[ext_labeled["training_combination_supported"].astype(bool)].copy()
        external_rows = []
        ext_positive = np.maximum(ext_supported["scaled_residual"].to_numpy(dtype=float), 0)
        ext_charge_percentile = EmpiricalPercentileMap(np.asarray(normalization["reference_sorted_values"], dtype=float)).transform(ext_positive)
        ext_doc = ext_supported["documentation_review_signal"].to_numpy(dtype=float)
        ext_full["charge_residual_percentile"] = 0.0
        ext_full["combined_observable_review_score"] = 0.0
        ext_full.loc[ext_supported.index, "charge_residual_percentile"] = ext_charge_percentile
        ext_full.loc[ext_supported.index, "combined_observable_review_score"] = combine_observable_review_scores(ext_doc, ext_charge_percentile)
        ext_line_threshold_keys = {
            "upcoding_residual": ("is_upcoding:positive_charge_residual:line", "positive_charge_residual"),
            "phantom_documentation": ("is_phantom_billing:unit1_documentation_rule:line", "documentation_review_signal"),
            "combined_observable": ("is_phantom_billing:combined_observable_review:line", "combined_observable_review_score"),
        }
        ext_full["review_status_provenance"] = "Frozen main validation threshold; external simulated evaluation only"
        for name, (threshold_key, score_column) in ext_line_threshold_keys.items():
            threshold_record = thresholds.get(threshold_key)
            if threshold_record:
                threshold = float(threshold_record["threshold"])
                ext_full[f"{name}_threshold"] = threshold
                ext_full[f"{name}_review_status"] = np.where(ext_full[score_column] >= threshold, "REVIEW", "NO_REVIEW_SIGNAL")
        ext_full["review_status"] = ext_full.get("upcoding_residual_review_status", "NOT_EVALUABLE")
        ext_full.to_parquet(ext_dir / "external_validation_frozen_charge_predictions.parquet", index=False, compression="zstd")
        for target, scores in (
            ("is_upcoding", {"positive_charge_residual": ext_positive}),
            ("is_phantom_billing", {"unit1_documentation_rule": ext_doc,
                                     "statistical_charge_residual": ext_charge_percentile,
                                     "combined_observable_review": combine_observable_review_scores(ext_doc, ext_charge_percentile)}),
        ):
            for signal_name, score_values in scores.items():
                key = f"{target}:{signal_name}:line"
                if key not in thresholds:
                    continue
                row, _ = _evaluate_subtype(score_values, ext_supported[target].astype(int).to_numpy(),
                                           profile="external_validation", split_method="frozen_main_model",
                                           split="external_validation", observation_grain="line", subtype=target,
                                           signal=signal_name, frozen_threshold=float(thresholds[key]["threshold"]),
                                           threshold_source="main chronological validation; no external threshold selection")
                external_rows.append(row)
        # Claim-level external metrics use the frozen main validation claim thresholds.
        external_claim_rows = []
        for target, signals in (
            ("is_upcoding", {"positive_charge_residual": ext_positive}),
            ("is_phantom_billing", {"unit1_documentation_rule": ext_doc,
                                     "statistical_charge_residual": ext_charge_percentile,
                                     "combined_observable_review": combine_observable_review_scores(ext_doc, ext_charge_percentile)}),
        ):
            for signal_name, line_score in signals.items():
                temp = ext_supported[["source", "claim_id", "line_id", target]].copy()
                temp[signal_name] = line_score
                claim_agg = aggregate_line_scores_to_claim(temp, score_column=signal_name, label_column=target)
                claim_truth = ext_claim_labels[["source", "claim_id", target]].drop_duplicates(["source", "claim_id"])
                joined_claims = claim_agg.merge(claim_truth, on=["source", "claim_id"], how="inner", validate="one_to_one", suffixes=("_line_agg", "_claim_label"))
                key = f"{target}:{signal_name}:claim"
                if key not in thresholds:
                    continue
                claim_score = joined_claims[signal_name].to_numpy(dtype=float)
                claim_y = joined_claims[f"{target}_claim_label"].astype(int).to_numpy()
                row, _ = _evaluate_subtype(claim_score, claim_y, profile="external_validation",
                                           split_method="frozen_main_model", split="external_validation",
                                           observation_grain="claim", subtype=target, signal=signal_name,
                                           frozen_threshold=float(thresholds[key]["threshold"]),
                                           threshold_source="main chronological validation claim labels; frozen before external simulation")
                external_claim_rows.append(row)
        external_rows.extend(external_claim_rows)
        subtype_frames.append(pd.DataFrame(external_rows))
        external_reg = regression_metrics(ext_predictions)
        regression_rows.append({"profile": "external_validation", "split_method": "frozen_main_model", "split": "external_validation", **external_reg,
                                "observation_grain": "synthetic claim line", "target": "submitted billed_amt in USD", "model_version": MODEL_VERSION})
        robustness["external_validation"] = {
            "synthetic_profile_rows": int(len(ext_tagged)),
            "prediction_coverage": ext_handling,
            "eligible_supported_rows": int(len(ext_supported)),
            "regression_metrics": external_reg,
            "independent_simulator_family_profile": True,
            "real_world_external_validation": False,
            "thresholds": "main chronological validation thresholds frozen before this evaluation",
            "claim_labels_loaded_for_scoring_only": True,
            "claim_labels_used": int(len(ext_claim_labels)),
            "claim_level_metric_rows": len(external_claim_rows),
        }

    pd.DataFrame(regression_rows).to_csv(report_dir / "regression_metrics.csv", index=False)
    subtype_frame = pd.concat(subtype_frames, ignore_index=True)
    subtype_frame.to_csv(report_dir / "synthetic_subtype_metrics.csv", index=False)
    _write_json(report_dir / "threshold_selection.json", {
        "TrackC_synthetic": thresholds,
        "threshold_selection": "validation F1 only; threshold fitted at each target and observation grain separately",
        "main_test_used_for_selection": False,
        "external_validation_used_for_selection": False,
        "combined_review_signal": "Configured weighted combination of Unit I time-aware documentation review indicator and validation-CDF percentile of positive scaled charge residual",
        "claim_aggregation": "maximum eligible line score per claim; positive claim label is any positive eligible line label; compared with provided claim label",
        "review_budget_fraction": REVIEW_BUDGET_FRACTION,
    })
    _write_json(model_dir / "threshold_selection.json", json.loads((report_dir / "threshold_selection.json").read_text(encoding="utf-8")))
    _write_json(model_dir / "environment_and_provenance.json", {
        "formula": REQUIRED_CHARGE_FORMULA,
        "configuration_path": str(CONFIG_PATH.relative_to(ROOT)),
        "configuration_sha256": _sha256(CONFIG_PATH),
        "profile": profile,
        "model_version": MODEL_VERSION,
        "seed": SEED,
        "training_rows": int(primary["fit"].metadata["training_rows"]),
        "split_manifest_sha256": _sha256(primary["split_info"]["line_manifest_path"]),
        "software_versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                               "patsy": patsy.__version__, "statsmodels": statsmodels.__version__},
        "patsy_design_info_pickled": False,
        "saved_artifact": "charge_ols_artifact.json; schema-reconstructable",
    })
    result = {
        "profile": profile,
        "formula": REQUIRED_CHARGE_FORMULA,
        "primary_split_method": "chronological",
        "design_matrix": {
            "rows": primary["fit"].metadata["matrix_rows"],
            "columns": primary["fit"].metadata["matrix_columns"],
            "rank": primary["fit"].metadata["matrix_rank"],
            "rank_deficient": primary["fit"].metadata["matrix_rank_deficient"],
            "observed_pairs": primary["fit"].metadata["observed_training_specialty_code_pairs"],
            "possible_pairs": primary["fit"].metadata["possible_training_level_combinations"],
            "interaction_columns": primary["fit"].metadata["interaction_column_count"],
        },
        "regression_metrics": regression_rows,
        "synthetic_subtype_metrics_rows": len(subtype_frame),
        "diagnostics": primary["diagnostics"],
        "robustness_experiments": robustness,
        "artifact_reload_check": primary["reload_check"],
        "figures": figures,
        "runtime_seconds": float(time.perf_counter() - started),
        "scope_notes": [
            "Synthetic charge modeling uses main chronological training rows and no hidden truth for feature selection or fitting.",
            "Potential Fraud labels are not assigned to D01 claim lines.",
            "DEMO procedure codes are fictional and do not represent licensed CPT/HCPCS codes.",
            "Phantom-billing evaluation measures review-signal association only; residuals or missing documentation cannot prove non-occurrence.",
        ],
    }
    _write_json(report_dir / "statistics_execution_summary.json", result)
    return result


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
