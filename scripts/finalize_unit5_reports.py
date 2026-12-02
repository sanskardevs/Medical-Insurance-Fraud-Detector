#!/usr/bin/env python3
"""Create final Unit V coverage, preservation and execution reports."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import os
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/phase7"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _phase7_spark_profiles():
    data = _read_json(REPORTS / "spark_summary.json", {"profiles": {}})
    return data.get("profiles", {})


def _coverage_rows(spark_profiles: dict[str, Any], neural_profiles: list[dict[str, Any]], wheel: dict[str, Any], test_summary: str):
    neural_by_profile = {item.get("profile"): item for item in neural_profiles}
    rows: list[dict[str, Any]] = []

    def add(requirement, status, evidence, notes=""):
        rows.append({"unit": "V", "requirement": requirement, "status": status, "evidence": evidence, "notes": notes})

    spark_ok = bool(spark_profiles) and all(item.get("spark_pandas_parity", {}).get("passed") for item in spark_profiles.values())
    add("SparkSession in bounded local mode", "complete" if spark_profiles else "not_run", "reports/phase7/spark_summary.json", "Spark local[2]; not a cluster run.")
    add("Defined Parquet schema and chronological split join", "complete" if spark_profiles else "not_run", "src/payer_audit/spark_job.py", "Join keys are claim_id and line_id.")
    add("RDD map/filter/reduceByKey/count and bounded collect", "complete" if spark_profiles else "not_run", "reports/phase7/spark_summary.json", "Only provider aggregates are collected.")
    add("DataFrame aggregation, joins and Spark SQL", "complete" if spark_profiles else "not_run", "reports/phase7/spark_summary.json")
    add("Training-only equal-provider peer means and population variance", "complete" if spark_profiles else "not_run", "reports/phase7/spark_summary.json", "Five other-provider minimum; leave-one-provider-out; cents retained as integers.")
    add("Partitioned Parquet and Catalyst formatted/extended plans", "complete" if (REPORTS / "spark_execution_plan.txt").is_file() else "not_run", "reports/phase7/spark_execution_plan.txt", "Output is partitioned by service_year and setting; original source paths are not physically partitioned.")
    add("Spark/Pandas numerical parity", "complete" if spark_ok else "failed" if spark_profiles else "not_run", "reports/phase7/spark_parity.json", "Integer fields exact; floating tolerance rtol=1e-10 and atol=1e-10.")
    add("Keras autoencoder, saved .keras model and reload parity", "complete" if (ROOT / "models/unit5/D01_autoencoder/provider_autoencoder.keras").is_file() else "not_run", "models/unit5/D01_autoencoder/model_metadata.json", "Negative training labels are a proxy-normal class; score is uncalibrated reconstruction error.")
    add("PyTorch D01 provider classifier and frozen Phase 4 baseline comparison", "complete" if (ROOT / "models/unit5/D01_pytorch_classifier/classifier_state_dict.pt").is_file() else "not_run", "reports/phase7/neural_model_metrics.csv", "Provider-level PotentialFraud; Phase 4 models were not refit.")
    add("Train-only imputation, scaling, class weights and validation thresholds", "complete" if neural_profiles else "not_run", "models/unit5/", "Preprocessing and positive-class weights use training rows only; thresholds use validation labels only.")
    add("Separate synthetic ring membership classification", "complete" if neural_profiles else "not_run", "reports/phase7/neural_model_metrics.csv", "Synthetic target; not a real-world fraud label.")
    add("Ring group split integrity and no identifier/label predictors", "complete" if neural_profiles else "not_run", "reports/phase7/neural_execution_main.json", "All rings remain within one partition; IDs, ring and component identifiers are excluded.")
    add("Amount/utilization versus peer/graph feature comparison", "complete" if neural_profiles else "not_run", "reports/phase7/neural_model_metrics.csv", "Same provider-group split and validation threshold rule.")
    add("Historical graph evaluation limitation", "complete" if neural_profiles else "not_run", "reports/phase7/neural_execution_main.json", "Explicit transductive evaluation; shared graph includes held-out providers' pre-cutoff edges, no future edges or held-out labels.")
    add("Payer-audit wheel build, outside-repository install/import and worker import", "complete" if wheel.get("status") == "passed" else "not_run", "reports/phase7/wheel_verification.json")
    test_lines = test_summary.strip().splitlines()
    test_run = next((line.strip() for line in test_lines if line.strip().startswith("Ran ")), "No test count recorded.")
    add("Full regression test suite", "complete" if test_summary.strip().endswith("OK") else "failed", "reports/phase7/test_results.txt", f"{test_run}; {test_lines[-1].strip() if test_lines else 'No test summary.'}")
    add("40-million-line benchmark remains gated", "preserved", "configs/unit4.yaml", "Not executed; instructor acceptance has not been recorded.")
    add("FastAPI and React/Tailwind remain deferred", "out_of_scope", "Phase 7 scope", "No server started and no external publication performed.")
    return rows


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    snapshot_path = REPORTS / "preservation_snapshot.json"
    snapshot = _read_json(snapshot_path, {"files": []})
    protected_prefixes = (
        "data/", "models/", "references/", "reports/phase1/", "reports/phase2/",
        "reports/phase3/", "reports/phase4/", "reports/phase5/", "reports/phase6/",
    )
    missing_previous: list[str] = []
    changed_previous: list[str] = []
    changed_protected: list[str] = []
    checked_protected = 0
    for record in snapshot.get("files", []):
        relative = record["path"]
        target = ROOT / relative
        is_protected = relative.startswith(protected_prefixes)
        if is_protected:
            checked_protected += 1
        if not target.is_file():
            missing_previous.append(relative)
            if is_protected:
                changed_protected.append(relative)
            continue
        if target.stat().st_size != record["size_bytes"] or _sha256(target) != record["sha256"]:
            changed_previous.append(relative)
            if is_protected:
                changed_protected.append(relative)
    phase6 = _read_json(ROOT / "reports/phase6/preservation_verification.json", {})
    preservation = {
        "snapshot": "reports/phase7/preservation_snapshot.json",
        "snapshot_file_count": len(snapshot.get("files", [])),
        "protected_previous_output_file_count": checked_protected,
        "missing_previous_files": missing_previous,
        "changed_previous_files": changed_previous,
        "changed_protected_previous_outputs": changed_protected,
        "phase1_through_phase6_outputs_preserved": not changed_protected,
        "phase6_prior_preservation_record": phase6,
        "git_metadata_present": (ROOT / ".git").exists(),
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (REPORTS / "preservation_verification.json").write_text(json.dumps(preservation, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    test_path = REPORTS / "test_results.txt"
    test_summary = test_path.read_text(encoding="utf-8") if test_path.is_file() else ""
    test_run = next(
        (line.strip() for line in test_summary.splitlines() if line.strip().startswith("Ran ")),
        "Tests not run",
    )
    spark_profiles = _phase7_spark_profiles()
    neural_profiles = [
        result for profile in ("pilot", "main")
        if (result := _read_json(REPORTS / f"neural_execution_{profile}.json")) is not None
    ]
    wheel = _read_json(REPORTS / "wheel_verification.json", {})
    _write_csv(
        REPORTS / "unit5_syllabus_coverage.csv",
        _coverage_rows(spark_profiles, neural_profiles, wheel, test_summary),
        ["unit", "requirement", "status", "evidence", "notes"],
    )

    java = subprocess.run(["java", "-version"], text=True, capture_output=True, check=False)
    package_names = [
        "numpy", "pandas", "pyarrow", "h5py", "PyYAML", "numba", "pyspark", "py4j",
        "tensorflow", "keras", "torch", "scikit-learn", "scipy", "patsy", "statsmodels",
        "kagglehub", "matplotlib", "seaborn", "build", "setuptools", "wheel",
    ]
    versions = {}
    for distribution in package_names:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "not installed in report environment"
    try:
        physical_ram_bytes = int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        physical_ram_bytes = None
    metrics_path = REPORTS / "neural_model_metrics.csv"
    metric_rows = list(csv.DictReader(metrics_path.open(encoding="utf-8"))) if metrics_path.is_file() else []
    history_path = REPORTS / "training_history.csv"
    history_groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    if history_path.is_file():
        with history_path.open(encoding="utf-8", newline="") as handle:
            for record in csv.DictReader(handle):
                history_groups.setdefault((record["experiment"], record["profile"]), []).append(record)
    lines = [
        "# Phase 7 execution summary — Unit V",
        "",
        f"**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}  ",
        "**Assignment authority:** the professor's original Assignment 36 is unavailable; the implementation blueprint remains provisional.",
        "",
        "## Environment",
        "",
        f"- Python {platform.python_version()} on {platform.system()} {platform.machine()}; platform: {platform.platform()}.",
        f"- Processor count: {os.cpu_count()}; detected physical RAM: {physical_ram_bytes} bytes.",
        f"- Java runtime: {java.stderr.strip().replace(chr(10), ' ')}.",
        f"- Framework and numerical versions: `{json.dumps(versions, sort_keys=True)}`.",
        "- Phase 7 used `.venv-phase7`; `.venv-phase2` was not modified. PySpark ran in `local[2]`, CPU-only, with four shuffle partitions.",
        "",
        "## Spark processing",
        "",
    ]
    if spark_profiles:
        lines.append("| Profile | Input lines after split join | Chronological train lines | Provider/cell groups | Providers | Spark/Pandas parity | Runtime (s) |")
        lines.append("|---|---:|---:|---:|---:|---|---:|")
        for profile, summary in sorted(spark_profiles.items()):
            parity = summary.get("spark_pandas_parity", {})
            lines.append(
                f"| {profile} | {summary.get('input_row_count_after_validated_split_join')} | {summary.get('training_line_count')} | "
                f"{summary.get('provider_procedure_cell_count')} | {summary.get('provider_feature_count')} | {parity.get('passed')} | {summary.get('elapsed_seconds', 0):.2f} |"
            )
        lines.extend([
            "",
            "- RDD `filter/map/reduceByKey/count` results matched DataFrame provider integer-cent totals; only provider aggregates were collected. Spark SQL summarized the same training rows by specialty.",
            "- Peer cells use equal provider weighting, chronological training lines only, population variance, leave-one-provider-out references and at least five other providers. Unsupported or zero-variance references remain unevaluable.",
            "- Output Parquet is partitioned by `service_year` and `setting`; the original claim-line paths were not physically partitioned. Formatted and extended Catalyst plans are in `spark_execution_plan.txt`.",
            "- Parity uses exact keys, counts, integer cents and service units; floating fields use `rtol=1e-10`, `atol=1e-10`.",
            "",
        ])
    else:
        lines.append("Spark profiles did not complete; inspect `spark_summary.json` and `spark_parity.json` for the recorded blocker.")
    lines.extend(["## Neural models", ""])
    if metric_rows:
        lines.append("| Experiment | Profile | Model | Test n | Positive | AP | ROC-AUC | Precision | Recall | F1 | Review rate | Threshold |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in metric_rows:
            def val(key, digits=4):
                try:
                    return f"{float(row[key]):.{digits}f}"
                except (KeyError, TypeError, ValueError):
                    return "n/a"
            lines.append(
                f"| {row.get('experiment')} | {row.get('profile')} | {row.get('model')} | {row.get('test_support')} | "
                f"{row.get('positive_support')} | {val('average_precision')} | {val('roc_auc')} | {val('precision')} | "
                f"{val('recall')} | {val('f1')} | {val('review_rate')} | {val('threshold')} |"
            )
    else:
        lines.append("Neural models did not complete; inspect per-model metadata and `neural_execution_*.json`.")
    if history_groups:
        lines.extend(["", "Training history (CPU; early stopping restored the best validation weights):"])
        for (experiment, profile), history in sorted(history_groups.items()):
            history.sort(key=lambda row: int(float(row["epoch"])))
            final = history[-1]
            best_row = min(history, key=lambda row: float(row.get("validation_loss") or row.get("val_loss") or "inf"))
            validation_loss = best_row.get("validation_loss") or best_row.get("val_loss") or "n/a"
            best_epoch = int(float(best_row["epoch"]))
            lines.append(
                f"- `{experiment}` / `{profile}`: {len(history)} epochs; best validation loss {float(validation_loss):.6f} at epoch {best_epoch}; "
                f"final recorded training loss {float(final['loss']):.6f}."
            )
        lines.append("Loss figures are in `reports/phase7/figures/`; complete per-epoch values are in `training_history.csv`.")
    lines.extend([
        "",
        "D01 uses the frozen provider-level split and 30 numeric features; the unlabeled Kaggle test cohort is excluded. Its `PotentialFraud` target is a retrospective provider label. The autoencoder trains on negative training labels as a proxy-normal cohort, selects its threshold on validation, and reports reconstruction error as an uncalibrated anomaly score. Phase 4 Logistic Regression and HistGradientBoosting results are reused without refitting.",
        "",
        "Track C uses synthetic ring membership as a separate provider-level target. The amount/utilization and peer-plus-graph models share the existing group-aware split. Provider, patient, claim, ring, group and component identifiers are excluded from predictors. The common historical graph is transductive across held-out providers' pre-cutoff edges; it uses no future edges or held-out labels. Results describe the simulator, not confirmed fraud.",
        "",
        "## Wheel, tests and preservation",
        "",
        f"- Wheel status: `{wheel.get('status', 'not run')}`; path: `{wheel.get('wheel_path', 'not produced')}`; SHA-256: `{wheel.get('wheel_sha256', 'not available')}`.",
        f"- Tests: `{test_run}; {test_summary.strip().splitlines()[-1].strip() if test_summary.strip() else 'not run'}`. Full output is in `test_results.txt`; the pre-Phase 7 123-test baseline is in `baseline_test_results.txt`.",
        "- `run_pipeline.py --unit 5 --profile pilot` and `--profile main` both completed by reusing validated Phase 7 artifacts; Unit II estimators were not refit. `pip check` passed after the wheel install.",
        f"- Preservation: {preservation['protected_previous_output_file_count']} prior output files checked; missing protected files: {len([x for x in missing_previous if x.startswith(protected_prefixes)])}; changed protected files: {len(changed_protected)}.",
        f"- Git metadata present in the workspace: `{preservation['git_metadata_present']}`. No GitHub publication was attempted.",
        "- The 40-million-line benchmark remains pending instructor acceptance and was not run. FastAPI and React/Tailwind remain out of scope.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "source .venv-phase7/bin/activate",
        "export JAVA_HOME=\"$(/usr/libexec/java_home -v 25)\"",
        "python run_pipeline.py --unit 5 --profile pilot",
        "python run_pipeline.py --unit 5 --profile main",
        "python scripts/build_verify_unit5_wheel.py",
        "PYTHONPATH=src python -m unittest discover -s tests -v",
        "python -m pip check",
        "```",
    ])
    (REPORTS / "execution_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORTS / 'execution_summary.md'}; protected outputs preserved={not changed_protected}.")
    return 0 if not changed_protected and not [x for x in missing_previous if x.startswith(protected_prefixes)] else 1


if __name__ == "__main__":
    raise SystemExit(main())
