"""Integrity checks for raw manifests, normalized sources and synthetic profiles."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .contracts import assert_no_truth_leakage
from .generator import SCENARIOS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_raw_checksums(root: Path) -> dict[str, Any]:
    manifest_path = root / "data" / "metadata" / "file_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    file_checks: list[dict[str, Any]] = []
    member_checks: list[dict[str, Any]] = []
    for dataset in manifest["datasets"].values():
        for record in dataset.get("file_records", []):
            relative = record.get("relative_path")
            if not relative:
                continue
            path = root / relative
            actual = _sha256(path) if path.exists() else None
            file_checks.append({
                "path": relative, "exists": path.exists(), "expected_sha256": record.get("sha256"),
                "actual_sha256": actual, "matches": bool(path.exists() and actual == record.get("sha256")),
            })
            for member in record.get("archive_members", []):
                member_name = member.get("archive_member") or member.get("file_name")
                if not member_name or not path.exists():
                    continue
                with zipfile.ZipFile(path) as archive, archive.open(member_name) as source:
                    digest = hashlib.sha256()
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                actual_member = digest.hexdigest()
                member_checks.append({
                    "archive": relative, "member": member_name,
                    "expected_sha256": member.get("sha256"), "actual_sha256": actual_member,
                    "matches": actual_member == member.get("sha256"),
                })
    failed_files = [record for record in file_checks if not record["matches"]]
    failed_members = [record for record in member_checks if not record["matches"]]
    result = {
        "manifest": "data/metadata/file_manifest.json",
        "raw_files_checked": len(file_checks), "archive_members_checked": len(member_checks),
        "raw_files_match": len(failed_files) == 0, "archive_members_match": len(failed_members) == 0,
        "failed_raw_files": failed_files, "failed_archive_members": failed_members,
        "checks": file_checks, "archive_member_checks": member_checks,
    }
    return result


def _missing_profile(frame: pd.DataFrame) -> dict[str, int]:
    return {str(column): int(count) for column, count in frame.isna().sum().items() if count}


def validate_synthetic_profile(profile_path: Path, label_path: Path, split_root: Path) -> dict[str, Any]:
    claims = pd.read_parquet(profile_path / "claims.parquet")
    lines = pd.read_parquet(profile_path / "claim_lines.parquet")
    features = pd.read_parquet(profile_path / "model_features.parquet")
    providers = pd.read_parquet(profile_path / "providers.parquet")
    beneficiaries = pd.read_parquet(profile_path / "beneficiaries.parquet")
    catalog = pd.read_parquet(profile_path / "procedure_catalog.parquet")
    labels = pd.read_parquet(label_path / "claim_labels.parquet")
    line_labels = pd.read_parquet(label_path / "line_labels.parquet")
    service_truth = pd.read_parquet(label_path / "service_occurrence_truth.parquet")
    ring_labels = pd.read_parquet(label_path / "billing_ring_labels.parquet")
    duplicate_truth = pd.read_parquet(label_path / "duplicate_truth.parquet")
    report: dict[str, Any] = {
        "dataset": profile_path.name, "counts": {
            "claims": int(len(claims)), "claim_lines": int(len(lines)), "providers": int(len(providers)),
            "patients": int(len(beneficiaries)), "procedure_codes": int(len(catalog)),
            "service_observations": int(len(pd.read_parquet(profile_path / "service_events_demo.parquet"))),
            "service_truth_rows": int(len(service_truth)), "ring_members": int(len(ring_labels)),
        },
        "missing_values": {
            "claims": _missing_profile(claims), "claim_lines": _missing_profile(lines),
            "model_features": _missing_profile(features), "claim_labels": _missing_profile(labels),
        },
        "checks": {}, "intentional_anomalies": [],
    }
    checks = report["checks"]
    checks["claim_primary_key_unique"] = bool(claims["claim_id"].is_unique)
    checks["line_primary_key_unique"] = bool(~lines.duplicated(["claim_id", "line_id"]).any())
    checks["provider_foreign_keys_valid"] = bool(lines["provider_id"].isin(providers["provider_id"]).all())
    checks["patient_foreign_keys_valid"] = bool(lines["patient_id"].isin(beneficiaries["patient_id"]).all())
    checks["claim_provider_and_patient_valid"] = bool(
        claims["provider_id"].isin(providers["provider_id"]).all() and claims["patient_id"].isin(beneficiaries["patient_id"]).all()
    )
    checks["feature_contract_has_no_truth"] = True
    try:
        assert_no_truth_leakage(features.columns.tolist())
    except ValueError:
        checks["feature_contract_has_no_truth"] = False
    checks["claim_currency_all_usd"] = bool(claims["currency"].eq("USD").all())
    checks["line_currency_all_usd"] = bool(lines["currency"].eq("USD").all())
    checks["all_codes_are_in_catalog"] = bool(lines["cpt_code"].isin(catalog["procedure_code"]).all())
    checks["all_codes_marked_fictional"] = bool(lines["code_system"].eq("DEMO").all() and lines["cpt_code"].astype(str).str.startswith("DEMO-").all())
    checks["claim_dates_chronological"] = bool((pd.to_datetime(claims["claim_start_date"]) <= pd.to_datetime(claims["claim_end_date"])).all())
    checks["submission_not_before_service"] = bool((pd.to_datetime(claims["submission_date"]) >= pd.to_datetime(claims["claim_end_date"])).all())
    checks["line_complexity_asof_before_service"] = bool((pd.to_datetime(lines["complexity_feature_asof"]) < pd.to_datetime(lines["service_date"])).all())
    joined = lines.merge(beneficiaries[["patient_id", "enrollment_start", "enrollment_end"]], on="patient_id", how="left", validate="many_to_one")
    checks["patient_enrollment_valid"] = bool(
        (pd.to_datetime(joined["service_date"]) >= pd.to_datetime(joined["enrollment_start"])).all()
        and (pd.to_datetime(joined["service_date"]) <= pd.to_datetime(joined["enrollment_end"])).all()
    )
    recomputed_cents = lines.groupby("claim_id")["billed_cents"].sum().reindex(claims["claim_id"]).to_numpy(dtype=np.int64)
    checks["claim_line_cents_reconcile"] = bool(np.array_equal(recomputed_cents, claims["billed_cents"].to_numpy(dtype=np.int64)))
    checks["amounts_use_integer_cents"] = bool(np.issubdtype(lines["billed_cents"].dtype, np.integer) and np.allclose(lines["billed_amt"] * 100, lines["billed_cents"]))
    scenario_counts = labels["primary_scenario"].value_counts().to_dict()
    fraud_labels = labels.loc[labels["is_fraud"] == 1]
    fraud_scenario_counts = fraud_labels["primary_scenario"].value_counts().to_dict()
    checks["claim_label_primary_key_unique"] = bool(labels["claim_id"].is_unique)
    checks["line_label_primary_key_unique"] = bool(~line_labels.duplicated(["claim_id", "line_id"]).any())
    checks["fraud_flags_match_primary_types"] = bool(
        int(labels["is_fraud"].sum()) == len(fraud_labels)
        and int(labels["is_upcoding"].sum()) == int((labels["primary_scenario"] == "upcoding").sum())
        and int(labels["is_phantom_billing"].sum()) == int((labels["primary_scenario"] == "phantom_billing").sum())
        and int(labels["is_duplicate_billing"].sum()) == int((labels["primary_scenario"] == "duplicate_billing").sum())
    )
    checks["scenario_counts_match_recorded_distribution"] = all(
        scenario in fraud_scenario_counts for scenario in SCENARIOS
    ) and int(fraud_labels.shape[0]) == sum(int(fraud_scenario_counts.get(scenario, 0)) for scenario in SCENARIOS)
    checks["no_potentialfraud_provider_label_created"] = "potential_fraud" not in providers.columns
    truth_join = line_labels.merge(service_truth, on=["source", "claim_id", "line_id"], how="left", validate="one_to_one")
    checks["phantom_truth_matches_nonoccurrence"] = bool(
        ((truth_join["is_phantom_billing"] == 1) == (truth_join["service_occurred"] == 0)).all()
    )
    catalog_levels = catalog.set_index("procedure_code")["complexity_level"].to_dict()
    upcoded = truth_join[truth_join["is_upcoding"] == 1]
    checks["upcoding_is_performed_vs_billed_code_mismatch"] = bool(
        len(upcoded) > 0
        and (upcoded["performed_code"] != lines.set_index(["claim_id", "line_id"]).loc[
            pd.MultiIndex.from_frame(upcoded[["claim_id", "line_id"]]), "cpt_code"
        ].to_numpy()).all()
        and all(catalog_levels.get(str(row.cpt_code), 0) > catalog_levels.get(str(row.performed_code), 0)
                for row in upcoded.merge(lines[["claim_id", "line_id", "cpt_code"]], on=["claim_id", "line_id"], validate="one_to_one").itertuples(index=False))
    )
    checks["ring_provider_foreign_keys_valid"] = bool(ring_labels["provider_id"].isin(providers["provider_id"]).all())
    checks["ring_time_windows_valid"] = bool((pd.to_datetime(ring_labels["active_from"]) <= pd.to_datetime(ring_labels["active_to"])).all())
    duplicate_cross_check = True
    for row in duplicate_truth.itertuples(index=False):
        pair = lines.set_index(["claim_id", "line_id"])
        try:
            left = pair.loc[(row.source_claim_id, str(row.source_line_id))]
            right = pair.loc[(row.duplicate_claim_id, str(row.duplicate_line_id))]
        except KeyError:
            duplicate_cross_check = False
            break
        for column in ("provider_id", "patient_id", "service_date", "cpt_code", "units", "billed_cents"):
            if str(left[column]) != str(right[column]):
                duplicate_cross_check = False
                break
    checks["duplicate_truth_matches_observable_fingerprint"] = duplicate_cross_check
    checks["duplicate_group_manifest_has_no_cross_split"] = True
    duplicate_split_path = split_root / f"{profile_path.name}_chronological_claims.csv"
    provider_holdout_path = split_root / f"{profile_path.name}_provider_holdout_claims.csv"
    if duplicate_split_path.exists() and provider_holdout_path.exists():
        chron_map = pd.read_csv(duplicate_split_path).set_index("claim_id")["partition"].to_dict()
        hold_map = pd.read_csv(provider_holdout_path).set_index("claim_id")["provider_group_partition"].to_dict()
        checks["duplicate_group_manifest_has_no_cross_split"] = all(
            chron_map[row.duplicate_claim_id] == chron_map[row.source_claim_id]
            and hold_map[row.duplicate_claim_id] == hold_map[row.source_claim_id]
            for row in duplicate_truth.itertuples(index=False)
        )
    provider_group_path = split_root / f"{profile_path.name}_provider_groups.csv"
    checks["providers_are_exclusive_in_provider_holdout"] = True
    checks["ring_groups_are_exclusive_in_provider_holdout"] = True
    checks["active_ring_groups_are_exclusive_in_chronological_split"] = True
    if provider_group_path.exists():
        provider_groups = pd.read_csv(provider_group_path)
        checks["providers_are_exclusive_in_provider_holdout"] = bool(provider_groups["provider_id"].is_unique)
        joined_ring_groups = ring_labels.merge(provider_groups, on="provider_id", how="left", validate="one_to_one")
        checks["ring_groups_are_exclusive_in_provider_holdout"] = bool(
            (joined_ring_groups.groupby("ring_id")["partition"].nunique() <= 1).all()
        )
        ring_claims = claims[["claim_id", "provider_id", "claim_start_date"]].merge(
            ring_labels[["provider_id", "ring_id", "active_from", "active_to"]],
            on="provider_id", how="inner", validate="many_to_one",
        )
        ring_dates = pd.to_datetime(ring_claims["claim_start_date"])
        active = ring_claims[
            (ring_dates >= pd.to_datetime(ring_claims["active_from"]))
            & (ring_dates <= pd.to_datetime(ring_claims["active_to"]))
        ].copy()
        active_dates = pd.to_datetime(active["claim_start_date"])
        active["partition"] = np.where(active_dates <= pd.Timestamp("2025-05-31"), "train",
                                        np.where(active_dates <= pd.Timestamp("2025-09-30"), "validation", "test"))
        checks["active_ring_groups_are_exclusive_in_chronological_split"] = bool(
            (active.groupby("ring_id")["partition"].nunique() <= 1).all()
        )
    docs = pd.read_parquet(profile_path / "service_documentation_demo.parquet")
    phantom_claim_ids = set(labels.loc[labels["is_phantom_billing"] == 1, "claim_id"])
    phantom_docs = docs[docs["claim_id"].isin(phantom_claim_ids)]
    legitimate_claim_ids = set(labels.loc[labels["is_fraud"] == 0, "claim_id"])
    legitimate_docs = docs[docs["claim_id"].isin(legitimate_claim_ids)]
    observable_overlap = {
        "legitimate_missing_docs": int((legitimate_docs["documentation_status"] == "missing").sum()),
        "phantom_missing_docs": int((phantom_docs["documentation_status"] == "missing").sum()),
        "phantom_documented_rows": int((phantom_docs["documentation_status"] != "missing").sum()),
        "legitimate_documented_rows": int((legitimate_docs["documentation_status"] != "missing").sum()),
        "legitimate_high_charges": int(((labels.set_index("claim_id").loc[lines["claim_id"], "is_fraud"].to_numpy() == 0) & (lines["billed_amt"].to_numpy() >= lines["billed_amt"].quantile(0.99))).sum()),
    }
    checks["legitimate_and_fraud_observable_signals_overlap"] = bool(
        observable_overlap["legitimate_missing_docs"] > 0 and observable_overlap["phantom_missing_docs"] > 0
        and observable_overlap["phantom_documented_rows"] > 0 and observable_overlap["legitimate_documented_rows"] > 0
        and observable_overlap["legitimate_high_charges"] > 0
    )
    feature_labels = features.merge(labels[["claim_id", "is_fraud"]], on="claim_id", how="left", validate="many_to_one")
    deterministic = []
    for column in ("specialty", "cpt_code", "procedure_category", "units", "setting", "modifier", "place_of_service", "patient_complexity"):
        grouped = feature_labels.groupby(column, dropna=False)["is_fraud"].agg(["size", "sum"])
        checked = grouped[grouped["size"] >= max(20, int(len(feature_labels) * 0.001))]
        if len(checked) and ((checked["sum"] == 0) | (checked["sum"] == checked["size"])).any():
            deterministic.append(column)
    checks["no_single_feature_deterministically_encodes_fraud"] = not deterministic
    checks["provider_patient_ids_excluded_from_formula_features"] = not {"provider_id", "patient_id"}.intersection(features.columns)
    report["deterministic_proxy_fields"] = deterministic
    report["scenario_counts"] = {"all_claims": scenario_counts, "fraudulent_primary_scenarios": fraud_scenario_counts,
                                 "overlapping_is_ring_related_flags": int(labels["is_ring_related"].sum())}
    report["observable_overlap_fixtures"] = observable_overlap
    report["intentional_anomalies"] = [
        "Upcoding performed-code mismatch is ground truth in a separate label table.",
        "Phantom billed lines have no latent occurrence; some get false-positive documents.",
        "Legitimate services can have missing or delayed documentation.",
        "Duplicate claims clone observable service fingerprints and share a latent event.",
        "Legitimate high charges overlap the upper charge tail.",
        "Ring membership and claim flags are separate truth tables; ring relationships overlap some primary scenarios.",
    ]
    failed = [key for key, value in checks.items() if value is False]
    report["failed_checks"] = failed
    report["validation_passed"] = not failed
    return report


def validate_normalized_sources(root: Path) -> dict[str, Any]:
    base = root / "data" / "interim"
    d01: dict[str, Any] = {}
    train_dir, test_dir = base / "D01" / "train", base / "D01" / "test"
    label_root = root / "data" / "labels"
    train_labels = pd.read_parquet(label_root / "D01" / "provider_labels_train.parquet")
    train_beneficiaries = pd.read_parquet(train_dir / "beneficiaries.parquet")
    test_beneficiaries = pd.read_parquet(test_dir / "beneficiaries.parquet")
    train_provider = pd.read_parquet(train_dir / "providers.parquet")
    test_provider = pd.read_parquet(test_dir / "providers.parquet")
    train_claim_parts = sorted((train_dir / "claims").glob("*.parquet"))
    test_claim_parts = sorted((test_dir / "claims").glob("*.parquet"))
    train_claims = pd.concat([pd.read_parquet(p) for p in train_claim_parts], ignore_index=True)
    test_claims = pd.concat([pd.read_parquet(p) for p in test_claim_parts], ignore_index=True)
    d01 = {
        "train_claims": len(train_claims), "test_claims": len(test_claims),
        "train_providers": len(train_provider), "test_providers": len(test_provider),
        "labeled_providers": len(train_labels), "positive_provider_labels": int(train_labels["potential_fraud"].sum()),
        "negative_provider_labels": int((train_labels["potential_fraud"] == 0).sum()),
        "train_beneficiaries": len(train_beneficiaries), "test_beneficiaries": len(test_beneficiaries),
        "provider_overlap": len(set(train_provider["provider_id"]) & set(test_provider["provider_id"])),
        "beneficiary_overlap": len(set(train_beneficiaries["patient_id"]) & set(test_beneficiaries["patient_id"])),
        "claim_ids_unique_across_cohorts": bool(set(train_claims["claim_id"]).isdisjoint(set(test_claims["claim_id"]))),
        "claim_ids_unique_within_cohorts": bool(train_claims["claim_id"].is_unique and test_claims["claim_id"].is_unique),
        "provider_primary_keys_unique": bool(train_provider["provider_id"].is_unique and test_provider["provider_id"].is_unique),
        "beneficiary_primary_keys_unique": bool(train_beneficiaries["patient_id"].is_unique and test_beneficiaries["patient_id"].is_unique),
        "claim_providers_have_source_rows": bool(train_claims["provider_id"].isin(train_provider["provider_id"]).all() and test_claims["provider_id"].isin(test_provider["provider_id"]).all()),
        "claim_beneficiaries_have_cohort_rows": bool(train_claims["patient_id"].isin(train_beneficiaries["patient_id"]).all() and test_claims["patient_id"].isin(test_beneficiaries["patient_id"]).all()),
        "source_local_many_to_one_joins_keep_row_counts": True,
        "claim_dates_parse_and_are_chronological": bool(
            train_claims[["claim_start_date", "claim_end_date"]].notna().all().all()
            and test_claims[["claim_start_date", "claim_end_date"]].notna().all().all()
            and (train_claims["claim_start_date"] <= train_claims["claim_end_date"]).all()
            and (test_claims["claim_start_date"] <= test_claims["claim_end_date"]).all()
        ),
        "d01_has_no_claim_label_table": not (train_dir / "claim_labels.parquet").exists(),
        "claim_billed_amt_is_null": bool(train_claims["billed_amt"].isna().all() and test_claims["billed_amt"].isna().all()),
    }
    for claims_frame, provider_frame, beneficiary_frame in ((train_claims, train_provider, train_beneficiaries),
                                                            (test_claims, test_provider, test_beneficiaries)):
        joined = claims_frame.merge(provider_frame[["provider_id"]], on="provider_id", how="left", validate="many_to_one")
        joined = joined.merge(beneficiary_frame[["patient_id"]], on="patient_id", how="left", validate="many_to_one")
        if len(joined) != len(claims_frame):
            d01["source_local_many_to_one_joins_keep_row_counts"] = False
    d07_labels = pd.read_parquet(label_root / "D07" / "claim_labels.parquet")
    d08_labels = pd.read_parquet(label_root / "D08" / "claim_labels.parquet")
    d07_lines = pd.read_parquet(base / "D07" / "claim_lines.parquet")
    d08_lines = pd.read_parquet(base / "D08" / "claim_lines.parquet")
    d07_providers = pd.read_parquet(base / "D07" / "providers.parquet")
    d08_members = pd.read_parquet(base / "D08" / "beneficiaries.parquet")
    d08_providers = pd.read_parquet(base / "D08" / "providers.parquet")
    d08_diagnoses = pd.read_parquet(base / "D08" / "diagnoses.parquet")
    d05_files = sorted((base / "D05").rglob("*.parquet"))
    d05_tables: dict[str, int] = {}
    d05_code_strings: list[bool] = []
    d05_versions: set[str] = set()
    for path in d05_files:
        frame = pd.read_parquet(path)
        d05_tables[path.parent.parent.name + "/" + path.parent.name] = len(frame)
        if "code" in frame:
            d05_code_strings.append(bool(frame["code"].dtype.name in {"string", "object"}))
        if "code_version" in frame:
            d05_versions.update(str(value) for value in frame["code_version"].dropna().unique())
    d07 = {"claims": len(d07_labels), "positive_labels": int(d07_labels["is_fraud"].sum()),
           "claim_id_unique": bool(d07_lines["claim_id"].is_unique and d07_labels["claim_id"].is_unique),
           "provider_primary_key_unique": bool(d07_providers["provider_id"].is_unique),
           "provider_fk_valid": bool(d07_lines["provider_id"].isin(d07_providers["provider_id"]).all()),
           "validated_provider_join_keeps_rows": len(d07_lines.merge(d07_providers[["provider_id"]], on="provider_id", how="left", validate="many_to_one")) == len(d07_lines),
           "label_granularity": "claim"}
    d08_member_join = d08_lines.merge(d08_members[["patient_id"]], on="patient_id", how="left", validate="many_to_one")
    d08_billing_join = d08_member_join.merge(d08_providers[["provider_id"]], on="provider_id", how="left", validate="many_to_one")
    d08_rendering_join = d08_billing_join.merge(
        d08_providers[["provider_id"]].rename(columns={"provider_id": "rendering_provider_id"}),
        on="rendering_provider_id", how="left", validate="many_to_one",
    )
    d08 = {"medical_lines": len(d08_lines), "positive_statistical_labels": int(d08_labels["is_fraud"].sum()),
           "claim_id_unique": bool(d08_lines["claim_id"].is_unique and d08_labels["claim_id"].is_unique),
           "member_primary_key_unique": bool(d08_members["patient_id"].is_unique),
           "provider_primary_key_unique": bool(d08_providers["provider_id"].is_unique),
           "member_fk_valid": bool(d08_lines["patient_id"].isin(d08_members["patient_id"]).all()),
           "billing_provider_fk_valid": bool(d08_lines["provider_id"].isin(d08_providers["provider_id"]).all()),
           "rendering_provider_fk_valid": bool(d08_lines["rendering_provider_id"].isin(d08_providers["provider_id"]).all()),
           "validated_member_and_provider_joins_keep_rows": len(d08_rendering_join) == len(d08_lines),
           "service_dates_chronological": bool((d08_lines["service_date"] <= d08_lines["service_date_to"]).all()),
           "billed_allowed_paid_amounts_usd": bool(d08_lines["billed_amt"].notna().all() and d08_lines["currency"].eq("USD").all()),
           "diagnosis_codes_are_strings": bool(d08_diagnoses["diagnosis_code"].dtype.name in {"string", "object"}),
           "complexity_asof_is_unknown": bool(d08_lines["complexity_feature_asof"].isna().all()),
           "label_granularity": "synthetic claim/line; statistical, not adjudicated"}
    d05 = {"normalized_files": len(d05_files), "rows_by_table": d05_tables,
           "code_columns_preserved_as_strings": bool(d05_code_strings and all(d05_code_strings)),
           "versions": sorted(d05_versions)}
    return {"D01": d01, "D05": d05, "D07": d07, "D08": d08}
