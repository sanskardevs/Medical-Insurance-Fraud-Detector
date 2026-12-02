#!/usr/bin/env python3
"""Run Phase 2 source, synthetic, split, storage and manifest validation."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from payer_audit.data.validation import validate_normalized_sources, validate_synthetic_profile, verify_raw_checksums


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _source_distribution_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    d01 = pd.read_parquet(ROOT / "data" / "labels" / "D01" / "provider_labels_train.parquet")
    for label, count in d01["potential_fraud"].value_counts().sort_index().items():
        rows.append({"source": "D01", "label_granularity": "provider", "category": "PotentialFraud_Yes" if int(label) else "PotentialFraud_No",
                     "count": int(count), "denominator": len(d01), "share_of_denominator": count / len(d01),
                     "interpretation": "Provider-level label; not a claim label."})
    for source, label_path, col, positive in [
        ("D07", ROOT / "data" / "labels" / "D07" / "claim_labels.parquet", "fraud_scheme", True),
        ("D08", ROOT / "data" / "labels" / "D08" / "claim_labels.parquet", "fraud_pattern_type", True),
    ]:
        labels = pd.read_parquet(label_path)
        negatives = int((labels["is_fraud"] == 0).sum())
        rows.append({"source": source, "label_granularity": "claim/line", "category": "labeled_nonfraud_sample",
                     "count": negatives, "denominator": len(labels), "share_of_denominator": negatives / len(labels),
                     "interpretation": "Source's explicit synthetic negative class; not an unknown-label default."})
        target = labels[labels["is_fraud"] == 1]
        counts = target[col].fillna("unspecified").value_counts().to_dict()
        for category, count in sorted(counts.items()):
            rows.append({"source": source, "label_granularity": "claim/line", "category": category,
                         "count": int(count), "denominator": len(labels), "share_of_denominator": count / len(labels),
                         "interpretation": "Synthetic source labels; not independently adjudicated."})
        if source == "D07":
            rows.append({"source": source, "label_granularity": "claim/line", "category": "phantom_billing",
                         "count": 0, "denominator": len(labels), "share_of_denominator": 0.0,
                         "interpretation": "No phantom billing positives in acquired file."})
    for name in ("pilot", "main", "external_validation"):
        profile = ROOT / "data" / "synthetic" / name
        labels = pd.read_parquet(ROOT / "data" / "labels" / f"SYNTH_{name.upper()}" / "claim_labels.parquet")
        counts = labels.loc[labels["is_fraud"] == 1, "primary_scenario"].value_counts().to_dict()
        for category, count in sorted(counts.items()):
            rows.append({"source": f"SYNTH_{name.upper()}", "label_granularity": "claim", "category": category,
                         "count": int(count), "denominator": len(labels), "share_of_denominator": count / len(labels),
                         "interpretation": "Configurable synthetic scenario; distribution is not industry prevalence."})
    return rows


def _coverage_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    coverage = [
        ("Unit I", "Provider/ClaimHeader/ProcedureLine data and source-local joins", "Ready for source-scoped data modeling", "D01 headers/slot records, D07/D08 lines, Track C canonical lines; raw source grains preserved."),
        ("Unit I", "Pandas joins and NCCIProcedureEditError", "Partially ready", "Source joins validated; fictional DEMO procedure-pair fixtures only. Official NCCI remains blocked by AMA CPT terms; instructor approval or license is unresolved."),
        ("Unit I", "Specialty, CPT/HCPCS and ICD mappings", "Partially ready", "D08 source specialty/procedure fields retained; Track C DEMO catalog; D05 FY2023 ICD-10-CM/PCS preserved. D01 has no specialty/CPT and ICD-9 versioned references are absent."),
        ("Unit II", "Exact Patsy formula billed_amt ~ C(specialty) * C(cpt_code) + patient_complexity", "Ready on synthetic Track C", "Main/pilot line table has submitted line charge, 10 specialties, 60 fictional codes, monthly pre-service complexity and timestamp. D08 is retrospective only; D01 has reimbursement, not billed charge."),
        ("Unit II", "Standardized residual and anomaly-ensemble data readiness", "Data ready; algorithms deferred", "Synthetic feature table includes charge, code, specialty, setting, peer references and complexity; no model fitted. CMS D02 peer reference unavailable."),
        ("Unit III", "Provider-by-procedure matrices, peer groups and segmented input", "Ready on synthetic Track C", "Sparse provider/code matrix, full specialty/code/setting groups, monthly histories and known-answer numerical fixtures prepared."),
        ("Unit III", "NumPy broadcasting/reduceat and Numba guvectorize", "Inputs ready; kernels deferred", "Sorted group identifiers, C/F-order arrays, empty/zero-variance/small-peer cases, missing-code and legitimate high-value fixtures included."),
        ("Unit IV", "Claim lines, provider-patient graph and 40M benchmark", "Partially ready", "Main generated 100K claims and actual line count recorded; graph edges/fixtures and 40-byte dtype prepared. 40M lines are configuration-only and not generated."),
        ("Unit IV", "Memmap, HDF5, graph traversal, Matplotlib and Seaborn", "Storage and EDA fixtures ready; algorithms deferred", "Round-trip smoke files and graph fixtures created; no graph traversal or final Unit IV implementation."),
        ("Unit V", "Spark-compatible tabular data and peer benchmarking", "Data ready; Spark deferred", "Partition-friendly Parquet tables and peer fields prepared; PySpark is not installed and no Spark job was run."),
        ("Unit V", "Keras Autoencoder and PyTorch provider classifier", "Data foundations partial; training deferred", "D01 provider labels retained at provider grain; synthetic claim and ring targets separate. TensorFlow/Keras/PyTorch not installed or trained."),
        ("Unit V", "Independently labelled billing-ring scenarios", "Synthetic target ready", "10 synthetic time-bounded provider rings and graph edges generated; real-world/independent ring ground truth unavailable."),
    ]
    coverage_rows = [dict(unit=unit, requirement=requirement, readiness=status, evidence=evidence) for unit, requirement, status, evidence in coverage]
    gaps = [
        ("Unit I", "Official NCCI PTP edit files", "D04 license-gated; not downloaded", "Fictional DEMO pairs are unofficial; obtain appropriate CPT/NCCI license or instructor-approved alternative before using official rules."),
        ("Unit I", "Versioned ICD-9-CM reference for D01 historical values", "Not acquired", "Acquire a version-correct reference if D01 codes will be mapped; do not reinterpret as FY2023 ICD-10."),
        ("Unit I/III", "CMS provider-service charge benchmark (D02)", "HTTP 403; no local data/dictionary", "Use retained manual import instructions; submitted-charge benchmarking remains incomplete."),
        ("Unit II/IV", "CMS synthetic claim-line records (D03)", "HTTP 403; no local archive", "Use retained manual import instructions; CMS-backed line fields remain unverified."),
        ("Unit II", "Observed claim-line submitted charges, provider specialty, code and pre-service patient complexity in one independent table", "No acquired observed source provides all fields", "Track C supplies controlled synthetic fields; D08 stays retrospective due absent as-of dates."),
        ("Unit II", "Independently adjudicated upcoding evidence", "No acquired source", "Track C creates hidden performed-versus-billed truth for simulation; real claims still need independently verified coding evidence."),
        ("Unit IV/V", "Independently observed service occurrence and provider-ring ground truth", "No acquired source", "Track C creates independent latent service truth and explicit simulated ring labels; all are synthetic audit targets."),
        ("Unit IV", "40 million claim-line workload", "Not generated in Phase 2", "Full-scale profile is configuration-only; execute only for Unit IV after explicit benchmark approval."),
        ("Unit V", "Approved deep-learning/runtime installation", "Deferred", "TensorFlow/PyTorch/PySpark are intentionally not installed or run during Phase 2."),
        ("Project", "Original professor Assignment 36 file", "Unavailable", "Blueprint is provisional. Supply/consult the original assignment before final implementation if requirements differ."),
    ]
    return coverage_rows, [dict(unit=u, requirement=r, status=s, next_step=n) for u, r, s, n in gaps]


def _file_manifest() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    targets = ["data/interim", "data/synthetic", "data/labels", "data/processed", "data/splits", "data/storage"]
    for folder in targets:
        for path in sorted((ROOT / folder).rglob("*")):
            if not path.is_file():
                continue
            record: dict[str, Any] = {"path": path.relative_to(ROOT).as_posix(), "file_size_bytes": path.stat().st_size}
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            record["sha256"] = digest.hexdigest()
            if path.suffix == ".parquet":
                record["format"] = "parquet"
                record["row_count"] = pq.ParquetFile(path).metadata.num_rows
                record["column_count"] = len(pq.ParquetFile(path).schema_arrow.names)
            else:
                record["format"] = path.suffix.lstrip(".") or "text"
            records.append(record)
    return records


def _namespace_checks() -> dict[str, bool]:
    profiles = ("pilot", "main", "external_validation")
    scoped: dict[str, dict[str, set[str]]] = {}
    for name in profiles:
        profile = ROOT / "data" / "synthetic" / name
        scoped[name] = {
            "claims": set(pd.read_parquet(profile / "claims.parquet", columns=["claim_id"])["claim_id"].astype(str)),
            "providers": set(pd.read_parquet(profile / "providers.parquet", columns=["provider_id"])["provider_id"].astype(str)),
            "patients": set(pd.read_parquet(profile / "beneficiaries.parquet", columns=["patient_id"])["patient_id"].astype(str)),
        }
    result: dict[str, bool] = {}
    for kind in ("claims", "providers", "patients"):
        result[f"{kind}_disjoint_across_profiles"] = all(
            scoped[left][kind].isdisjoint(scoped[right][kind])
            for index, left in enumerate(profiles) for right in profiles[index + 1:]
        )
    return result


def main() -> int:
    report_root = ROOT / "reports" / "phase2"
    report_root.mkdir(parents=True, exist_ok=True)
    raw = verify_raw_checksums(ROOT)
    normalized = validate_normalized_sources(ROOT)
    profile_results: dict[str, Any] = {}
    split_rows: list[dict[str, Any]] = []
    for name in ("pilot", "main", "external_validation"):
        result = validate_synthetic_profile(ROOT / "data" / "synthetic" / name,
                                            ROOT / "data" / "labels" / f"SYNTH_{name.upper()}",
                                            ROOT / "data" / "splits")
        profile_results[name] = result
        split_path = ROOT / "data" / "splits" / f"{name}_split_summary.csv"
        split_rows.extend(pd.read_csv(split_path).to_dict(orient="records"))
    storage = json.loads((ROOT / "data" / "storage" / "smoke" / "storage_smoke_summary.json").read_text(encoding="utf-8"))
    fixtures = {
        "memmap_dtype_40_bytes": storage["dtype_itemsize_bytes"] == 40,
        "memmap_round_trip": storage["memmap_roundtrip_equal"],
        "hdf5_round_trip": storage["hdf5_roundtrip_equal"],
        "parquet_round_trip": storage["parquet_roundtrip_schema_and_count_equal"],
        "d01_labeled_provider_splits_exist": (ROOT / "data" / "splits" / "D01_labeled_provider_splits.csv").exists(),
        "d01_unlabeled_test_preserved": (ROOT / "data" / "splits" / "D01_unlabeled_test_claims.csv").exists(),
        "graph_fixture_exists": (ROOT / "data" / "processed" / "graph_track" / "fixtures" / "provider_patient_edges.csv").exists(),
    }
    partitioned_path = ROOT / "data" / "processed" / "claim_track" / "SYNTH" / "main_partitioned"
    partitioned_count = len(pd.read_parquet(partitioned_path)) if partitioned_path.exists() else 0
    main_line_count = len(pd.read_parquet(ROOT / "data" / "synthetic" / "main" / "claim_lines.parquet", columns=["claim_id"]))
    fixtures["partitioned_parquet_row_count_matches"] = partitioned_path.exists() and partitioned_count == main_line_count
    if fixtures["d01_labeled_provider_splits_exist"]:
        d01_provider_splits = pd.read_csv(ROOT / "data" / "splits" / "D01_labeled_provider_splits.csv")
        split_rows.extend({"dataset": "D01", "split_method": "stratified_provider", "partition": str(partition),
                           "claims": int((pd.read_csv(ROOT / "data" / "splits" / "D01_labeled_claim_splits.csv")["partition"] == partition).sum()),
                           "claim_lines": None, "providers": int(count),
                           "boundary": "Labeled provider-level train/test split; original unlabeled Kaggle test is separate."}
                          for partition, count in d01_provider_splits["partition"].value_counts().items())
        split_rows.append({"dataset": "D01", "split_method": "original_unlabeled_test", "partition": "unlabeled_test",
                           "claims": len(pd.read_csv(ROOT / "data" / "splits" / "D01_unlabeled_test_claims.csv")),
                           "claim_lines": None, "providers": None,
                           "boundary": "Original unlabeled Kaggle test cohort; unknown label, not a negative class."})
    quality = {
        "raw_checksum_verification": {k: raw[k] for k in ("raw_files_checked", "archive_members_checked", "raw_files_match", "archive_members_match", "failed_raw_files", "failed_archive_members")},
        "normalized_sources": normalized, "synthetic_profiles": profile_results,
        "storage_and_fixture_checks": fixtures,
        "profile_namespace_checks": _namespace_checks(),
        "environment": {"python": sys.version.split()[0]},
    }
    (report_root / "data_quality_report.json").write_text(json.dumps(quality, indent=2, default=str) + "\n", encoding="utf-8")
    _write_csv(report_root / "fraud_distribution.csv", _source_distribution_rows())
    coverage, gaps = _coverage_rows()
    _write_csv(report_root / "syllabus_coverage.csv", coverage)
    _write_csv(report_root / "remaining_gaps.csv", gaps)
    _write_csv(report_root / "split_summary.csv", split_rows)
    manifest_records = _file_manifest()
    (ROOT / "data" / "metadata" / "phase2_file_manifest.json").write_text(json.dumps({"file_count": len(manifest_records), "files": manifest_records}, indent=2) + "\n", encoding="utf-8")

    failed: list[str] = []
    if not raw["raw_files_match"] or not raw["archive_members_match"]:
        failed.append("raw checksum verification")
    if not all(all(value for value in result["checks"].values()) for result in profile_results.values()):
        failed.extend(f"{name} synthetic integrity" for name, result in profile_results.items() if not all(result["checks"].values()))
    if not all(fixtures.values()):
        failed.append("storage/fixture checks")
    if not all(quality["profile_namespace_checks"].values()):
        failed.append("synthetic profile namespaces")
    normalized_checks = [
        normalized["D01"]["claim_ids_unique_across_cohorts"], normalized["D01"]["claim_providers_have_source_rows"],
        normalized["D01"]["claim_ids_unique_within_cohorts"], normalized["D01"]["provider_primary_keys_unique"],
        normalized["D01"]["beneficiary_primary_keys_unique"], normalized["D01"]["claim_billed_amt_is_null"],
        normalized["D01"]["claim_beneficiaries_have_cohort_rows"], normalized["D01"]["source_local_many_to_one_joins_keep_row_counts"],
        normalized["D01"]["claim_dates_parse_and_are_chronological"], normalized["D01"]["d01_has_no_claim_label_table"],
        normalized["D07"]["claim_id_unique"], normalized["D07"]["provider_fk_valid"], normalized["D07"]["validated_provider_join_keeps_rows"],
        normalized["D08"]["member_fk_valid"], normalized["D08"]["billing_provider_fk_valid"],
        normalized["D08"]["rendering_provider_fk_valid"], normalized["D08"]["validated_member_and_provider_joins_keep_rows"],
        normalized["D08"]["diagnosis_codes_are_strings"], normalized["D08"]["billed_allowed_paid_amounts_usd"],
        normalized["D05"]["code_columns_preserved_as_strings"],
    ]
    if not all(normalized_checks):
        failed.append("normalized source integrity")
    quality["overall_validation_passed"] = not failed
    quality["failed_checks"] = failed
    (report_root / "data_quality_report.json").write_text(json.dumps(quality, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"overall_validation_passed": not failed, "failed_checks": failed,
                      "raw_files_checked": raw["raw_files_checked"], "archive_members_checked": raw["archive_members_checked"],
                      "normalized": normalized, "profiles": {name: {"counts": result["counts"], "failed_checks": result["failed_checks"]}
                                                                  for name, result in profile_results.items()},
                      "storage": fixtures}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
