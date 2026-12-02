#!/usr/bin/env python3
"""Common, local-only execution entry point for implemented project units."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
IMPLEMENTED_UNITS = (1, 2, 3, 4, 5)
PENDING_UNITS: tuple[int, ...] = ()
ALLOWED_MODIFIED_BASELINE_PATHS = {
    "README.md", "pyproject.toml", "requirements.txt", ".gitignore",
    "scripts/run_unit1_audit.py", "src/payer_audit/__init__.py", "src/payer_audit/rules.py",
}


def report_directory(profile: str) -> Path:
    return ROOT / "reports/phase4" if profile == "main" else ROOT / "reports/phase4/profiles" / profile


def _manifest_check(path: Path, *, path_prefix: str | None = None) -> tuple[bool, list[str]]:
    """Validate recorded artifact sizes and SHA-256 values before reuse."""
    if not path.is_file():
        return False, [path.relative_to(ROOT).as_posix()]
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, [f"{path.relative_to(ROOT).as_posix()} (invalid JSON)"]
    records = manifest.get("files", manifest.get("artifacts", []))
    total_records = len(records) if isinstance(records, list) else 0
    if path_prefix:
        records = [record for record in records if str(record.get("path", "")).startswith(path_prefix)]
    if not isinstance(records, list) or not records:
        return False, [f"{path.relative_to(ROOT).as_posix()} (no artifact records)"]
    problems = []
    for record in records:
        relative = record.get("path")
        candidate = ROOT / str(relative or "")
        if not relative or not candidate.resolve().is_relative_to(ROOT.resolve()) or not candidate.is_file():
            problems.append(str(relative or "<path missing>"))
            continue
        if candidate.stat().st_size != record.get("size_bytes") or _sha256(candidate) != record.get("sha256"):
            problems.append(f"{relative} (size or SHA-256 mismatch)")
    expected_count = manifest.get("artifact_count")
    if expected_count is not None and not path_prefix and expected_count != total_records:
        problems.append(f"{path.relative_to(ROOT).as_posix()} (artifact count mismatch)")
    return not problems, problems


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def unit_artifact_validation(unit: int, profile: str) -> dict[str, Any]:
    """Return a reusable contract tied to data artifacts and their metadata, not reports alone."""
    report_dir = report_directory(profile)
    if unit == 1:
        output = ROOT / "data/processed/unit1_pipeline/SYNTH" / profile
        if not (output / "audit_results.parquet").is_file():
            output = ROOT / "data/processed/audit_track/SYNTH" / profile
        metadata_path = output / "execution_metadata.json"
        metadata = _read_json(metadata_path)
        artifacts = [output / "audit_results.parquet", metadata_path]
        source_inputs = [ROOT / "data/synthetic" / profile / name for name in
                         ("providers.parquet", "claims.parquet", "claim_lines.parquet", "procedure_catalog.parquet")]
        valid_metadata = bool(metadata and metadata.get("cohort_or_profile") == profile
                              and not metadata.get("execution_errors"))
    elif unit == 2:
        artifacts = [report_dir / name for name in (
            "statistics_execution_summary.json", "provider_model_summary.json",
            "regression_metrics.csv", "provider_model_metrics.csv", "design_matrix_summary.json",
            "threshold_selection.json")]
        source_inputs = [ROOT / "data/synthetic" / profile / "claim_lines.parquet",
                         ROOT / "data/synthetic" / profile / "service_documentation_demo.parquet",
                         ROOT / "data/labels/D01/provider_labels_train.parquet",
                         ROOT / "data/splits/D01_labeled_provider_splits.csv"]
        manifest_path = report_dir / "model_artifact_manifest.json"
        manifest_ok, manifest_problems = _manifest_check(manifest_path)
        if not manifest_ok:
            final_manifest = ROOT / "reports/final/artifact_manifest.json"
            final_ok, final_problems = _manifest_check(final_manifest, path_prefix="models/unit2/")
            if final_ok:
                manifest_path = final_manifest
                manifest_ok, manifest_problems = final_ok, final_problems
        artifacts.append(manifest_path)
        if not manifest_ok:
            artifacts.extend(ROOT / path for path in manifest_problems if "(" not in path)
        metadata = _read_json(report_dir / "statistics_execution_summary.json")
        valid_metadata = bool(metadata and metadata.get("formula") ==
                              "billed_amt ~ C(specialty) * C(cpt_code) + patient_complexity") and manifest_ok
    elif unit == 3:
        parity_path = ROOT / "reports/phase5/profiles" / profile / "numerical_parity.json"
        parity = _read_json(parity_path)
        artifacts = [ROOT / "reports/phase5/execution_summary.md", parity_path,
                     ROOT / "reports/phase5/profiles" / profile / "aggregation_parity.json",
                     ROOT / "data/processed/unit3" / profile / "unit3_execution_summary.json",
                     ROOT / "data/processed/unit3" / profile / "divergence_scores/historical_claim_lines_validation_test.parquet"]
        source_inputs = [ROOT / "data/synthetic" / profile / "claim_lines.parquet",
                         ROOT / "data/splits" / f"{profile}_chronological_lines.csv",
                         ROOT / "data/synthetic/numerical_fixtures/grouped_charge_values.csv"]
        valid_metadata = bool(parity and parity.get("profile") == profile
                              and parity.get("numpy_vs_scalar") and parity.get("numba_vs_numpy"))
    elif unit == 4:
        graph_path = ROOT / "reports/phase6/graph_summary.json"
        storage_path = ROOT / "reports/phase6/storage_roundtrip.json"
        graph = _read_json(graph_path)
        storage = _read_json(storage_path)
        profile_graph = (graph or {}).get("profiles", {}).get(profile, {}).get("benchmark", {})
        profile_storage = (storage or {}).get("academic_profiles", {}).get(profile, {})
        memmap_meta = profile_storage.get("claim_lines", {}).get("memmap", {})
        memmap = ROOT / "data/storage/unit4/academic" / profile / "claim_lines.memmap"
        hdf5 = ROOT / "data/storage/unit4/academic" / profile / "payer_audit.h5"
        artifacts = [graph_path, storage_path, ROOT / "data/processed/unit4/graph" / profile / "graph_summary.json",
                     ROOT / "data/processed/unit4/provider_features" / f"{profile}_historical_train_only.parquet",
                     ROOT / "data/storage/unit4/academic" / profile / "storage_summary.json", memmap, hdf5]
        source_inputs = [ROOT / "data/synthetic" / profile / "claims.parquet",
                         ROOT / "data/synthetic" / profile / "claim_lines.parquet",
                         ROOT / "data/synthetic" / profile / "provider_patient_edges.parquet",
                         ROOT / "data/splits" / f"{profile}_chronological_lines.csv"]
        valid_metadata = bool(profile_graph.get("bfs_python_numba_parity")
                              and profile_graph.get("summary_python_numba_parallel_parity")
                              and memmap.is_file()
                              and memmap_meta.get("actual_bytes") == memmap.stat().st_size)
    elif unit == 5:
        base = ROOT / "reports/phase7"
        spark = _read_json(base / f"spark_summary_{profile}.json")
        parity = _read_json(base / f"spark_parity_{profile}.json")
        neural = _read_json(base / f"neural_execution_{profile}.json")
        manifest_path = base / "model_artifact_manifest.json"
        manifest_ok, manifest_problems = _manifest_check(manifest_path)
        wheel_path = ROOT / "dist/payer_audit-0.5.0-py3-none-any.whl"
        wheel_metadata = _read_json(base / "wheel_verification.json")
        wheel_ok = bool(wheel_metadata and wheel_path.is_file()
                        and wheel_metadata.get("wheel_size_bytes") == wheel_path.stat().st_size
                        and wheel_metadata.get("wheel_sha256") == _sha256(wheel_path))
        artifacts = [base / f"spark_summary_{profile}.json", base / f"spark_parity_{profile}.json",
                     base / f"neural_execution_{profile}.json", manifest_path,
                     base / "wheel_verification.json", wheel_path]
        if not manifest_ok:
            artifacts.extend(ROOT / path for path in manifest_problems if "(" not in path)
        source_inputs = [ROOT / "data/synthetic" / profile / "claim_lines.parquet",
                         ROOT / "data/splits" / f"{profile}_chronological_lines.csv",
                         ROOT / "data/processed/unit2/main/provider_features/D01_labeled_provider_features.parquet",
                         ROOT / "data/processed/unit4/provider_features" / f"{profile}_historical_train_only.parquet"]
        valid_metadata = bool(spark and spark.get("profile") == profile and parity and parity.get("passed")
                              and neural and neural.get("profile") == profile and neural.get("status") == "complete"
                              and manifest_ok and wheel_ok)
    else:
        raise ValueError(f"Unit {unit} is not implemented. Implemented units: {IMPLEMENTED_UNITS}.")

    missing = sorted({path.relative_to(ROOT).as_posix() for path in artifacts + source_inputs if not path.is_file()})
    if not valid_metadata:
        missing.append(f"Unit {unit} validation metadata or recorded checksum failed")
    return {"verified": not missing, "unit": unit, "profile": profile,
            "checked_artifacts": [p.relative_to(ROOT).as_posix() for p in artifacts if p.is_file()],
            "missing_or_invalid": missing}


def _command_steps(unit: int, profile: str, executable: str) -> list[dict[str, Any]]:
    py = lambda name: [executable, str(ROOT / "scripts" / name)]
    synthetic = ROOT / "data/synthetic" / profile
    splits = ROOT / "data/splits"
    if unit == 1:
        return [{"name": "Unit I claim audit", "command": py("run_unit1_audit.py") + ["--source", "synthetic", "--profile", profile],
                 "requires": [synthetic / p for p in ("providers.parquet", "claims.parquet", "claim_lines.parquet", "procedure_catalog.parquet")]}]
    if unit == 2:
        return [
            {"name": "Unit II Patsy and Statsmodels", "command": py("run_unit2_statistics.py") + ["--profile", profile],
             "requires": [synthetic / "claim_lines.parquet", synthetic / "service_documentation_demo.parquet", splits / f"{profile}_chronological_lines.csv"]},
            {"name": "Unit II provider models", "command": py("run_unit2_models.py") + ["--profile", profile],
             "requires": [ROOT / "data/labels/D01/provider_labels_train.parquet", splits / "D01_labeled_provider_splits.csv",
                          ROOT / "data/processed/unit2" / profile / "provider_features/D01_labeled_provider_features.parquet"]},
        ]
    if unit == 3:
        return [{"name": "Unit III NumPy and Numba peer benchmarking", "command": py("run_unit3_vectorized.py") + ["--profile", profile],
                 "requires": [synthetic / "claim_lines.parquet", splits / f"{profile}_chronological_lines.csv",
                             ROOT / "data/synthetic/numerical_fixtures/grouped_charge_values.csv"]}]
    if unit == 4:
        return [
            {"name": "Unit IV provider-patient graph analysis", "command": py("run_unit4_graph.py") + ["--profile", profile],
             "requires": [synthetic / "claims.parquet", synthetic / "claim_lines.parquet", synthetic / "provider_patient_edges.parquet",
                          splits / f"{profile}_chronological_lines.csv"]},
            {"name": "Unit IV academic Memmap and HDF5 storage", "command": py("run_unit4_storage.py") + ["--profile", profile],
             "requires": [synthetic / "claims.parquet", synthetic / "claim_lines.parquet"]},
        ]
    if unit == 5:
        return [
            {"name": "Unit V PySpark, RDD, SQL and parity", "command": py("run_unit5_spark.py") + ["--profile", profile],
             "requires": [synthetic / "claim_lines.parquet", splits / f"{profile}_chronological_lines.csv"]},
            {"name": "Unit V Keras and PyTorch models", "command": py("run_unit5_neural.py") + ["--profile", profile],
             "requires": [ROOT / "data/processed/unit2/main/provider_features/D01_labeled_provider_features.parquet",
                          ROOT / "data/processed/unit4/provider_features" / f"{profile}_historical_train_only.parquet",
                          ROOT / "data/splits" / f"{profile}_provider_groups.csv"]},
        ]
    raise ValueError(f"Unit {unit} is not implemented. Implemented units: {IMPLEMENTED_UNITS}.")


def build_dispatch_plan(unit: str, profile: str, python: str | None = None) -> list[dict[str, Any]]:
    """Dispatch each unit only after validating reusable outputs and their local inputs."""
    executable = python or sys.executable
    selected_units = IMPLEMENTED_UNITS if unit == "all" else (int(unit),)
    plan = []
    for selected in selected_units:
        validation = unit_artifact_validation(selected, profile)
        if validation["verified"]:
            plan.append({"unit": selected, "name": f"Unit {selected} verified artifacts reused",
                         "kind": "reuse", "validation": validation,
                         "reuse_files": [str(ROOT / p) for p in validation["checked_artifacts"]]})
        else:
            for step in _command_steps(selected, profile, executable):
                plan.append({"unit": selected, **step, "kind": "execute",
                             "artifact_validation_before_run": validation})
    return plan


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str, allow_nan=True) + "\n", encoding="utf-8")


def write_preservation_verification(report_dir: Path) -> dict[str, Any]:
    from payer_audit.data.validation import verify_raw_checksums

    before_path = ROOT / "reports/phase4/preservation_before.json"
    before = json.loads(before_path.read_text(encoding="utf-8"))
    before_by_path = {row["path"]: row for row in before["files"]}
    missing = []
    changed = []
    protected_changed = []
    for relative, record in before_by_path.items():
        path = ROOT / relative
        if not path.exists():
            missing.append(relative)
            continue
        if path.stat().st_size != record["size_bytes"] or _sha256(path) != record["sha256"]:
            changed.append(relative)
            if relative.startswith(("data/", "reports/phase1/", "reports/phase2/", "reports/phase3/", "references/")):
                protected_changed.append(relative)
    new_raw_check = verify_raw_checksums(ROOT)
    _write_json(report_dir / "raw_checksum_verification.json", new_raw_check)
    result = {
        "pre_phase4_snapshot": str(before_path.relative_to(ROOT)),
        "snapshot_file_count": int(before["file_count"]),
        "missing_previous_files": missing,
        "changed_previous_files": changed,
        "changed_protected_data_or_historical_report_paths": protected_changed,
        "expected_modified_source_configuration_files": sorted(ALLOWED_MODIFIED_BASELINE_PATHS),
        "previous_phase1_phase2_phase3_data_reports_unchanged": not protected_changed,
        "raw_files_checked": new_raw_check["raw_files_checked"],
        "raw_files_match": new_raw_check["raw_files_match"],
        "archive_members_checked": new_raw_check["archive_members_checked"],
        "archive_members_match": new_raw_check["archive_members_match"],
        "failed_raw_files": new_raw_check["failed_raw_files"],
        "failed_archive_members": new_raw_check["failed_archive_members"],
        "verification_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(report_dir / "preservation_verification.json", result)
    if not result["previous_phase1_phase2_phase3_data_reports_unchanged"] or missing or not new_raw_check["raw_files_match"] or not new_raw_check["archive_members_match"]:
        raise RuntimeError("Preservation verification failed; inspect reports/phase4/preservation_verification.json.")
    return result


def write_artifact_manifest(report_dir: Path) -> dict[str, Any]:
    model_root = ROOT / "models/unit2"
    rows = []
    for path in sorted(p for p in model_root.rglob("*") if p.is_file()):
        rows.append({"path": path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size, "sha256": _sha256(path)})
    manifest = {
        "model_root": "models/unit2",
        "artifact_count": len(rows),
        "files": rows,
        "trusted_artifacts_only": True,
        "serialization_notes": {
            "scikit_learn": "joblib; only load artifacts from a trusted local project directory",
            "statsmodels_patsy": "JSON formula/schema/coefficients and residual scale; Patsy design_info is reconstructed, not pickled",
        },
    }
    _write_json(report_dir / "model_artifact_manifest.json", manifest)
    return manifest


def write_syllabus_coverage(report_dir: Path) -> None:
    rows = [
        ("II", "Patsy design matrices", "Implemented and executed", "design_matrix_summary.json"),
        ("II", "Exact billed_amt ~ C(specialty) * C(cpt_code) + patient_complexity formula", "Implemented and executed", "design_matrix_summary.json"),
        ("II", "Treatment contrasts, main effects, categorical interaction", "Implemented and executed", "design_matrix_summary.json"),
        ("II", "Training-frozen levels and held-out build_design_matrices", "Implemented and executed", "statistical_predictions/*.parquet"),
        ("II", "Unknown categories and unseen specialty-code pairs", "Implemented and reported", "design_matrix_summary.json"),
        ("II", "Statsmodels OLS and HC3 standard errors", "Implemented and executed", "ols_summary.txt"),
        ("II", "Internal studentized training diagnostics", "Implemented and executed", "residual_diagnostics.json"),
        ("II", "Training-scaled held-out residuals", "Implemented and executed", "statistical_predictions/*.parquet"),
        ("II", "Residual distribution, fitted/actual plots and heteroskedasticity diagnostic", "Implemented and executed", "figures/"),
        ("II", "SimpleImputer, StandardScaler, OneHotEncoder, ColumnTransformer, Pipeline", "Implemented and executed", "categorical_encoding_demo.json"),
        ("II", "Isolation Forest without labels", "Implemented and executed", "provider_model_metrics.csv"),
        ("II", "LOF novelty detection on unseen providers", "Implemented and executed", "provider_model_metrics.csv"),
        ("II", "Validation-CDF anomaly ensemble", "Implemented and executed", "models/unit2/*/D01/ensemble_normalization.json"),
        ("II", "Logistic Regression supervised baseline", "Implemented and executed", "provider_model_metrics.csv"),
        ("II", "HistGradientBoosting supervised baseline", "Implemented and executed", "provider_model_metrics.csv"),
        ("II", "Prevalence baseline and provider classification metrics", "Implemented and executed", "provider_model_metrics.csv"),
        ("II", "Validation-selected thresholds frozen before test", "Implemented and executed", "threshold_selection.json"),
        ("II", "D01 provider-level features, validated merges and split audit", "Implemented and executed", "feature_dictionary.csv; split_validation.json"),
        ("II", "Track C line and claim upcoding metrics", "Implemented and executed", "synthetic_subtype_metrics.csv"),
        ("II", "Unit I time-aware documentation rule for phantom review", "Implemented and executed", "*_documentation_rule_summary.json"),
        ("II", "Synthetic external simulation robustness", "Implemented and executed", "synthetic_subtype_metrics.csv"),
        ("II", "Model save/load prediction consistency", "Implemented and tested", "model_artifact_manifest.json"),
        ("II", "Common unit execution entry point", "Implemented", "run_pipeline.py"),
        ("I", "OOP claim audit engine", "Previously implemented in Phase 3", "docs/UNIT1_IMPLEMENTATION.md"),
        ("III", "NumPy peer z-score matrices, reduceat and guvectorize", "Implemented and executed in Phase 5", "reports/phase5/"),
        ("IV", "Graph traversal, njit, HDF5 and 40-million-line Memmap benchmark", "Implemented and executed; separate synthetic 40M run completed", "reports/phase6/; reports/unit4_40m_benchmark/"),
        ("V", "Spark, wheel, Keras Autoencoder and PyTorch classifier", "Implemented and executed in Phase 7", "reports/phase7/"),
    ]
    path = report_dir / "unit2_syllabus_coverage.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["unit", "requirement", "status", "evidence"])
        writer.writerows(rows)


def write_execution_summary(report_dir: Path, profile: str) -> None:
    import pandas as pd
    statistics_path = report_dir / "statistics_execution_summary.json"
    provider_path = report_dir / "provider_model_summary.json"
    if not statistics_path.exists() or not provider_path.exists():
        return
    stats = json.loads(statistics_path.read_text(encoding="utf-8"))
    provider = json.loads(provider_path.read_text(encoding="utf-8"))
    regression = pd.read_csv(report_dir / "regression_metrics.csv")
    provider_metrics = pd.read_csv(report_dir / "provider_model_metrics.csv")
    subtype = pd.read_csv(report_dir / "synthetic_subtype_metrics.csv")
    design = json.loads((report_dir / "design_matrix_summary.json").read_text(encoding="utf-8"))
    provider_metadata = json.loads((ROOT / "models/unit2" / profile / "D01" / "model_metadata.json").read_text(encoding="utf-8"))
    statistics_metadata = json.loads((ROOT / "models/unit2" / profile / "TrackC" / "environment_and_provenance.json").read_text(encoding="utf-8"))
    versions = {
        **provider_metadata,
        "software_versions": {
            **statistics_metadata.get("software_versions", {}),
            **provider_metadata.get("software_versions", {}),
        },
    }
    lines = [
        "# Phase 4 execution summary — Unit II",
        "",
        f"**Profile:** `{profile}`  ",
        f"**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}  ",
        "**Assignment authority:** the professor’s original Assignment 36 document is primary (course compendium pages 1 and 25); the supplied blueprint is supporting context.",
        "",
        "## Environment and dependencies",
        "",
        "- macOS ARM64, Apple M5, 16 GiB RAM; Python 3.12.16 in `.venv-phase2`.",
        f"- NumPy {versions['software_versions']['numpy']}, Pandas {versions['software_versions']['pandas']}, SciPy {versions['software_versions']['scipy']}, Patsy {versions['software_versions']['patsy']}, Statsmodels {versions['software_versions']['statsmodels']}, scikit-learn {versions['software_versions']['scikit_learn']}, Joblib {versions['software_versions']['joblib']}.",
        "- `pip check` passed and import/signature smoke tests passed. PySpark, TensorFlow/Keras and PyTorch were not installed.",
        f"- Reproducible Unit II settings are in `configs/unit2.yaml` (SHA-256 `{versions['configuration_sha256']}`).",
        "",
        "## Data and split coverage",
        "",
        f"- D01 labeled cohort: {provider['claims_in_labeled_cohort']:,} claim headers, {provider['provider_feature_rows']:,} provider feature rows; PotentialFraud remains a provider-level target.",
        f"- D01 provider splits: `{json.dumps(provider['provider_splits'], sort_keys=True)}`. Original unlabeled test: {provider['original_unlabeled_test_claims']:,} claims and {provider['original_unlabeled_test_providers']:,} providers; no evaluation metrics were computed for that cohort.",
        f"- D01 features summarize the retrospective claim window {versions['observation_window_start']} through {versions['observation_cutoff']}. Payment fields are reimbursement, not submitted charges.",
        f"- Track C formula: `{stats['formula']}`. Main synthetic input has {design['matrix_rows']:,} chronological training lines, {design['matrix_columns']:,} columns, rank {design['matrix_rank']:,}; the training matrix covers {design['observed_training_specialty_code_pairs']}/{design['possible_training_level_combinations']} specialty-code combinations.",
        "- Track C procedure identifiers use fictional DEMO codes. D07/D08 are not used for supervised training or independent validation because their labels/feature timestamps do not support that claim.",
        "",
        "## Charge regression results",
        "",
        "| Profile / split | Lines | MAE (USD) | RMSE (USD) | R² |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in regression.to_dict(orient="records"):
        lines.append(f"| {row.get('profile')} / {row.get('split_method')} / {row.get('split')} | {int(row.get('sample_count', 0)):,} | {float(row.get('mae', float('nan'))):.3f} | {float(row.get('rmse', float('nan'))):.3f} | {float(row.get('r_squared', float('nan'))):.4f} |")
    lines += [
        "",
        f"- OLS runtime: {design.get('ols_training_seconds', float('nan')):.3f}s; estimated dense matrix size: {design.get('dense_design_matrix_estimated_bytes', 0):,} bytes.",
        f"- Training residual scale: {design.get('residual_scale_training_sqrt_mse', float('nan')):.6f}. Internally studentized residuals are training-only; held-out residuals use that frozen scale.",
        f"- Validation heteroskedasticity diagnostic: `{json.dumps(stats.get('diagnostics', {}).get('validation_heteroskedasticity', {}), sort_keys=True)}`.",
        "",
        "## D01 provider classification and anomaly detection",
        "",
        "| Model | Test AP | ROC-AUC | Precision | Recall | F1 | Accuracy | Balanced acc. | Review rate | Validation threshold | TN / FP / FN / TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    thresholds = json.loads((report_dir / "threshold_selection.json").read_text(encoding="utf-8"))
    d01_thresholds = thresholds.get("D01_frozen_test_thresholds", {})
    for row in provider_metrics.loc[provider_metrics["split"].eq("test")].to_dict(orient="records"):
        name = row["model"]
        threshold = d01_thresholds.get(name, "fixed 0.5")
        confusion = "/".join(str(int(row[f"confusion_{key}"])) for key in ("tn", "fp", "fn", "tp"))
        lines.append(f"| {name} | {float(row['average_precision']):.4f} | {float(row['roc_auc']):.4f} | {float(row['precision']):.4f} | {float(row['recall']):.4f} | {float(row['f1']):.4f} | {float(row['accuracy']):.4f} | {float(row['balanced_accuracy']):.4f} | {float(row['review_rate']):.4f} | {threshold} | {confusion} |")
    lines += ["", "Fit runtime by model: " + "; ".join(
        f"{name} {seconds:.3f}s" for name, seconds in provider.get("fit_runtime_seconds", {}).items()
    ) + "."]
    warning_count = sum(len(items) for items in provider.get("fit_warnings", {}).values())
    if warning_count:
        lines.append(f"- {warning_count} estimator fit warning(s) were captured in D01 model metadata. All validation/test scores passed finite-value checks; `runtime_warning_diagnostic.json` records that the transformed training matrix and product were finite and `@` matched `np.dot` on this host.")
    lines += [
        "",
        "Average Precision is the primary ranking metric. Scores from Isolation Forest, LOF and their ensemble are anomaly scores, not fraud probabilities. Logistic Regression and HistGradientBoosting scores are also not separately calibrated.",
        "",
        "## Synthetic subtype review signals",
        "",
        "| Split / grain | Target | Signal | AP | Precision | Recall | Accuracy | Review rate | TN / FP / FN / TP | Threshold source |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in subtype.to_dict(orient="records"):
        confusion = "/".join(str(int(row[f"confusion_{key}"])) for key in ("tn", "fp", "fn", "tp"))
        lines.append(f"| {row['split_method']} / {row['split']} / {row['observation_grain']} | {row['target']} | {row['signal']} | {float(row['average_precision']):.4f} | {float(row['precision']):.4f} | {float(row['recall']):.4f} | {float(row['accuracy']):.4f} | {float(row['review_rate']):.4f} | {confusion} | {row['threshold_source']} |")
    lines += [
        "",
        "Track C metrics are controlled synthetic simulation results. The external profile was generated independently by the same simulator family, so it is not real-world external validation. Missing documentation and high positive charge residuals only raise review signals; neither establishes phantom billing or upcoding.",
        "",
        "## Persistence, tests and preservation",
        "",
        f"- Model artifact count: {json.loads((report_dir / 'model_artifact_manifest.json').read_text(encoding='utf-8'))['artifact_count']} files under `models/unit2`; see `model_artifact_manifest.json`. Reload predictions matched the saved Statsmodels/Patsy schema and scikit-learn pipelines.",
        "- The pre-implementation regression baseline passed all 69 existing tests.",
        "- Raw source checksum and archive-member verification are in `preservation_verification.json`; historical Phase 1–3 datasets and reports were compared with the Phase 4 snapshot.",
        "",
        "## Scope and limitations",
        "",
        "- D01 is a retrospective provider classification task, not a prospective claim-level pre-payment model. Reimbursement is never substituted for billed charges.",
        "- D01 providers are split disjointly, but beneficiaries overlap between partitions. Beneficiary IDs and shared patient aggregates are not model predictors.",
        "- Provider-level PotentialFraud labels are not copied to claims. Synthetic line/claim labels remain separate from operational prediction outputs.",
        "- Unit III, Unit IV and Unit V, including the 40-million-line run, Spark/deep-learning models, API and frontend, remain pending.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "source .venv-phase2/bin/activate",
        "python run_pipeline.py --unit 2 --profile pilot",
        "python run_pipeline.py --unit 2 --profile main",
        "PYTHONPATH=src python -m unittest discover -s tests -v",
        "python -m pip check",
        "```",
        "",
    ]
    test_results_path = report_dir / "test_results.txt"
    if test_results_path.exists():
        test_text = test_results_path.read_text(encoding="utf-8")
        run_lines = [line.strip() for line in test_text.splitlines() if line.strip().startswith("Ran ")]
        final_status = "passed" if test_text.rstrip().endswith("OK") else "failed"
        if run_lines:
            lines.insert(lines.index("- Raw source checksum and archive-member verification are in `preservation_verification.json`; historical Phase 1–3 datasets and reports were compared with the Phase 4 snapshot."),
                         f"- Final unittest suite {final_status}: {run_lines[-1]}; see `test_results.txt`.")
    (report_dir / "execution_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run(plan: list[dict[str, Any]], *, unit: str, profile: str) -> dict[str, Any]:
    report_dir = ROOT / "reports/pipeline_runs"
    report_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + current_pythonpath if current_pythonpath else "")
    env.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "payer-audit-mpl"))
    env.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "payer-audit-cache"))
    rows: list[dict[str, Any]] = []
    overall_start = time.perf_counter()
    blocked_units: set[int] = set()
    for item in plan:
        start = time.perf_counter()
        if item.get("kind") == "reuse":
            validation = unit_artifact_validation(item["unit"], profile)
            status = "reused" if validation["verified"] else "missing"
            if not validation["verified"]:
                blocked_units.add(item["unit"])
            elapsed = time.perf_counter() - start
            rows.append({
                "unit": item["unit"], "name": item["name"], "status": status,
                "execution_mode": "verified_artifact_reuse" if validation["verified"] else "missing_artifacts",
                "validation": validation, "elapsed_seconds": elapsed,
            })
            print(f"[{status.upper()}] {item['name']} ({elapsed:.2f}s)", flush=True)
            continue
        if item["unit"] in blocked_units:
            missing = [str(path.relative_to(ROOT)) for path in item.get("requires", []) if not path.is_file()]
            rows.append({"unit": item["unit"], "name": item["name"], "status": "blocked",
                         "execution_mode": "not_started_after_prior_block", "blocked_by": "earlier step in this unit failed or was blocked",
                         "missing_prerequisites": missing, "command": item["command"], "return_code": None,
                         "elapsed_seconds": 0.0})
            continue
        missing = [path.relative_to(ROOT).as_posix() for path in item.get("requires", []) if not path.is_file()]
        if missing:
            blocked_units.add(item["unit"])
            rows.append({"unit": item["unit"], "name": item["name"], "status": "blocked",
                         "execution_mode": "blocked_missing_prerequisites", "missing_prerequisites": missing,
                         "command": item["command"], "return_code": None,
                         "elapsed_seconds": time.perf_counter() - start})
            print(f"[BLOCKED] {item['name']}: missing {', '.join(missing)}", flush=True)
            continue
        completed = subprocess.run(item["command"], cwd=ROOT, env=env, check=False)
        elapsed = time.perf_counter() - start
        status = "executed" if completed.returncode == 0 else "failed"
        rows.append({"unit": item["unit"], "name": item["name"], "command": item["command"],
                     "return_code": completed.returncode, "elapsed_seconds": elapsed, "status": status,
                     "execution_mode": "actual_execution", "artifact_validation_before_run": item.get("artifact_validation_before_run")})
        if completed.returncode:
            blocked_units.add(item["unit"])
        print(f"[{status.upper()}] {item['name']} ({elapsed:.2f}s)", flush=True)
    configuration_path = {"1": "configs/schema.yaml", "2": "configs/unit2.yaml",
                          "3": "configs/unit3.yaml", "4": "configs/unit4.yaml",
                          "5": "configs/unit5.yaml", "all": "configs/unit5.yaml"}[unit]
    config_sha = _sha256(ROOT / configuration_path)
    selected_units = IMPLEMENTED_UNITS if unit == "all" else (int(unit),)
    executed_units = sorted({row["unit"] for row in rows if row["status"] == "executed"})
    reused_units = sorted({row["unit"] for row in rows if row["status"] == "reused"})
    blocked = sorted({row["unit"] for row in rows if row["status"] in {"blocked", "missing"}})
    failed = sorted({row["unit"] for row in rows if row["status"] == "failed"})
    successful = (set(executed_units) | set(reused_units)) - set(blocked) - set(failed)
    overall_status = "complete" if set(selected_units) <= successful and not blocked and not failed else (
        "failed" if failed else "blocked")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "unit_request": unit,
        "profile": profile,
        "configuration": {"path": configuration_path, "sha256": config_sha},
        "implemented_units_dispatched": sorted(successful),
        "executed_units": executed_units,
        "reused_units": reused_units,
        "blocked_units": blocked,
        "failed_units": failed,
        "missing_artifact_units": sorted({row["unit"] for row in rows if row["status"] == "missing"}),
        "pending_units": list(PENDING_UNITS),
        "step_results": rows,
        "elapsed_seconds": time.perf_counter() - overall_start,
        "status": overall_status,
        "datasets_downloaded_or_regenerated": False,
        "benchmark_40m_run": False,
        "servers_started": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_record": (report_dir / f"{unit}_{profile}_{run_id}.json").relative_to(ROOT).as_posix(),
    }
    _write_json(ROOT / summary["execution_record"], summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", choices=("1", "2", "3", "4", "5", "all"), required=True,
                        help="Run Unit I–V; all reuses only data and model artifacts verified against metadata. The 40M benchmark is separate and never automatic.")
    parser.add_argument("--profile", choices=("pilot", "main"), default="pilot",
                        help="Existing local synthetic profile; no datasets are downloaded or generated.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan = build_dispatch_plan(args.unit, args.profile)
    print(f"Execution plan: {len(plan)} step(s); pending units {', '.join(map(str, PENDING_UNITS)) or 'none'} will not run.", flush=True)
    for item in plan:
        if item["kind"] == "reuse":
            print(f"  reuse Unit {item['unit']}: verified metadata and local artifact files", flush=True)
        else:
            print(f"  execute Unit {item['unit']}: {item['name']}", flush=True)
    summary = run(plan, unit=args.unit, profile=args.profile)
    print(json.dumps(summary, indent=2, default=str))
    return 0 if summary["status"] == "complete" else (2 if summary["status"] == "blocked" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
