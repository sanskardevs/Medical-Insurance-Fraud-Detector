"""Source-specific provider features for the retrospective D01 experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from payer_audit.claims_processing import validated_left_join
from payer_audit.data.contracts import FORBIDDEN_FEATURE_COLUMNS
from payer_audit.exceptions import SchemaValidationError


D01_FEATURE_COLUMNS = [
    "claim_count",
    "unique_beneficiary_count",
    "total_reimbursement_usd",
    "mean_reimbursement_usd",
    "median_reimbursement_usd",
    "std_reimbursement_usd",
    "max_reimbursement_usd",
    "reimbursement_per_beneficiary_usd",
    "claims_per_beneficiary",
    "inpatient_claim_count",
    "outpatient_claim_count",
    "inpatient_claim_ratio",
    "outpatient_claim_ratio",
    "mean_claim_duration_days",
    "diagnosis_slot_count",
    "distinct_diagnosis_code_count",
    "diagnosis_slots_per_claim",
    "procedure_slot_count",
    "distinct_icd9_procedure_code_count",
    "procedure_slots_per_claim",
    "deductible_total_usd",
    "deductible_mean_usd",
    "deductible_median_usd",
    "deductible_max_usd",
    "monthly_claim_volume_cv",
    "reimbursement_missing_fraction",
    "has_missing_reimbursement",
    "deductible_missing_fraction",
    "has_missing_deductible",
    "service_start_missing_fraction",
]


FEATURE_DEFINITIONS: dict[str, tuple[str, str, str]] = {
    "claim_count": ("Number of D01 claim headers for the provider.", "claim_id", "retrospective"),
    "unique_beneficiary_count": ("Distinct source-local beneficiaries billed by the provider.", "patient_id", "retrospective"),
    "total_reimbursement_usd": ("Sum of observed paid reimbursement; not submitted charges.", "reimbursed_amt", "post-adjudication retrospective"),
    "mean_reimbursement_usd": ("Mean observed paid reimbursement per claim.", "reimbursed_amt", "post-adjudication retrospective"),
    "median_reimbursement_usd": ("Median observed paid reimbursement per claim.", "reimbursed_amt", "post-adjudication retrospective"),
    "std_reimbursement_usd": ("Sample standard deviation of paid reimbursement.", "reimbursed_amt", "post-adjudication retrospective"),
    "max_reimbursement_usd": ("Maximum observed paid reimbursement.", "reimbursed_amt", "post-adjudication retrospective"),
    "reimbursement_per_beneficiary_usd": ("Total reimbursement divided by distinct beneficiaries.", "reimbursed_amt, patient_id", "post-adjudication retrospective"),
    "claims_per_beneficiary": ("Claim count divided by distinct beneficiaries.", "claim_id, patient_id", "retrospective"),
    "inpatient_claim_count": ("D01 claim headers classified as inpatient.", "setting", "retrospective"),
    "outpatient_claim_count": ("D01 claim headers classified as outpatient.", "setting", "retrospective"),
    "inpatient_claim_ratio": ("Inpatient claims divided by provider claim count.", "setting", "retrospective"),
    "outpatient_claim_ratio": ("Outpatient claims divided by provider claim count.", "setting", "retrospective"),
    "mean_claim_duration_days": ("Mean claim end minus claim start in days.", "claim_start_date, claim_end_date", "retrospective"),
    "diagnosis_slot_count": ("Count of source-reported diagnosis records, joined many-to-one to claim headers.", "diagnosis_code", "retrospective"),
    "distinct_diagnosis_code_count": ("Distinct diagnosis codes reported for the provider; original code system/release is retained as a limitation.", "diagnosis_code", "retrospective"),
    "diagnosis_slots_per_claim": ("Diagnosis records divided by provider claim count.", "diagnosis_code, claim_id", "retrospective"),
    "procedure_slot_count": ("Count of source-reported ICD-9-CM procedure slots; these are not billed CPT/HCPCS lines.", "procedure_code", "retrospective"),
    "distinct_icd9_procedure_code_count": ("Distinct source-reported ICD-9-CM procedure-slot codes.", "procedure_code", "retrospective"),
    "procedure_slots_per_claim": ("ICD-9-CM procedure slots divided by provider claim count.", "procedure_code, claim_id", "retrospective"),
    "deductible_total_usd": ("Sum of observed claim deductible amounts.", "deductible_amt_paid", "post-adjudication retrospective"),
    "deductible_mean_usd": ("Mean observed claim deductible amount.", "deductible_amt_paid", "post-adjudication retrospective"),
    "deductible_median_usd": ("Median observed claim deductible amount.", "deductible_amt_paid", "post-adjudication retrospective"),
    "deductible_max_usd": ("Maximum observed claim deductible amount.", "deductible_amt_paid", "post-adjudication retrospective"),
    "monthly_claim_volume_cv": ("Population coefficient of variation of monthly claim counts over the fixed cohort observation window; zero-claim months are included.", "claim_start_date, claim_id", "retrospective"),
    "reimbursement_missing_fraction": ("Fraction of provider claim rows without an observed reimbursement.", "reimbursed_amt", "missingness indicator"),
    "has_missing_reimbursement": ("Whether any provider claim row lacks reimbursement.", "reimbursed_amt", "missingness indicator"),
    "deductible_missing_fraction": ("Fraction of provider claim rows without an observed deductible.", "deductible_amt_paid", "missingness indicator"),
    "has_missing_deductible": ("Whether any provider claim row lacks a deductible.", "deductible_amt_paid", "missingness indicator"),
    "service_start_missing_fraction": ("Fraction of provider claim rows without a parseable service start date.", "claim_start_date", "missingness indicator"),
}


@dataclass(frozen=True)
class FeatureBuildResult:
    features: pd.DataFrame
    metadata: dict[str, Any]


def _assert_source_local(frame: pd.DataFrame, name: str) -> None:
    if "source" in frame and frame["source"].dropna().astype(str).nunique() > 1:
        raise SchemaValidationError(
            f"{name} crosses source namespaces.",
            reason_code="CROSS_SOURCE_FEATURES_BLOCKED",
            context={"sources": sorted(frame["source"].dropna().astype(str).unique().tolist())},
        )


def build_d01_provider_features(
    claims: pd.DataFrame,
    diagnoses: pd.DataFrame | None = None,
    procedure_slots: pd.DataFrame | None = None,
) -> FeatureBuildResult:
    """Aggregate D01 claim-header and source code-slot history to one provider row.

    The result is deliberately retrospective: claim reimbursements are paid amounts,
    provider labels have no known forward prediction timestamp, and the whole D01
    cohort observation window is summarized. No beneficiary annual totals, labels,
    IDs, provider specialty, or fabricated billed procedure lines are used.
    """
    required = {
        "claim_id", "provider_id", "patient_id", "claim_start_date", "claim_end_date",
        "setting", "reimbursed_amt", "deductible_amt_paid",
    }
    missing = sorted(required - set(claims.columns))
    if missing:
        raise SchemaValidationError(
            "D01 claim headers are missing required provider-feature fields.",
            reason_code="D01_FEATURE_COLUMNS_MISSING",
            context={"columns": missing},
        )
    claims = claims.copy()
    diagnoses = diagnoses.copy() if diagnoses is not None else pd.DataFrame()
    procedure_slots = procedure_slots.copy() if procedure_slots is not None else pd.DataFrame()
    for frame, name in ((claims, "claims"), (diagnoses, "diagnoses"), (procedure_slots, "procedure slots")):
        _assert_source_local(frame, name)
    claim_keys = [c for c in ("source", "cohort", "claim_id") if c in claims]
    if claims.duplicated(claim_keys).any():
        raise SchemaValidationError("D01 claim identifiers are not unique.", reason_code="D01_FEATURE_CLAIM_KEY_DUPLICATE")
    if claims["provider_id"].isna().any():
        raise SchemaValidationError("D01 provider identifier is missing on a claim.", reason_code="D01_FEATURE_PROVIDER_MISSING")

    start = pd.to_datetime(claims["claim_start_date"], errors="coerce")
    end = pd.to_datetime(claims["claim_end_date"], errors="coerce")
    observation_start = start.min()
    observation_end = end.max()
    if pd.isna(observation_start) or pd.isna(observation_end):
        raise SchemaValidationError("D01 observation window could not be established.", reason_code="D01_FEATURE_WINDOW_INVALID")
    month_axis = pd.period_range(observation_start.to_period("M"), observation_end.to_period("M"), freq="M")

    claims["_reimbursement"] = pd.to_numeric(claims["reimbursed_amt"], errors="coerce")
    claims["_deductible"] = pd.to_numeric(claims["deductible_amt_paid"], errors="coerce")
    claims["_duration_days"] = (end - start).dt.total_seconds() / 86400.0
    claims["_setting"] = claims["setting"].astype("string").str.casefold()
    claims["_month"] = start.dt.to_period("M")
    keys = [c for c in ("source", "provider_id") if c in claims]
    summary = (
        claims.groupby(keys, dropna=False)
        .agg(
            claim_count=("claim_id", "size"),
            unique_beneficiary_count=("patient_id", "nunique"),
            total_reimbursement_usd=("_reimbursement", lambda s: s.sum(min_count=1)),
            mean_reimbursement_usd=("_reimbursement", "mean"),
            median_reimbursement_usd=("_reimbursement", "median"),
            std_reimbursement_usd=("_reimbursement", "std"),
            max_reimbursement_usd=("_reimbursement", "max"),
            inpatient_claim_count=("_setting", lambda s: int(s.eq("inpatient").sum())),
            outpatient_claim_count=("_setting", lambda s: int(s.eq("outpatient").sum())),
            mean_claim_duration_days=("_duration_days", "mean"),
            deductible_total_usd=("_deductible", lambda s: s.sum(min_count=1)),
            deductible_mean_usd=("_deductible", "mean"),
            deductible_median_usd=("_deductible", "median"),
            deductible_max_usd=("_deductible", "max"),
            reimbursement_missing_fraction=("_reimbursement", lambda s: float(s.isna().mean())),
            deductible_missing_fraction=("_deductible", lambda s: float(s.isna().mean())),
            service_start_missing_fraction=("_month", lambda s: float(s.isna().mean())),
        )
        .reset_index()
    )
    summary["reimbursement_per_beneficiary_usd"] = summary["total_reimbursement_usd"] / summary["unique_beneficiary_count"].replace(0, np.nan)
    summary["claims_per_beneficiary"] = summary["claim_count"] / summary["unique_beneficiary_count"].replace(0, np.nan)
    summary["inpatient_claim_ratio"] = summary["inpatient_claim_count"] / summary["claim_count"]
    summary["outpatient_claim_ratio"] = summary["outpatient_claim_count"] / summary["claim_count"]
    summary["has_missing_reimbursement"] = (summary["reimbursement_missing_fraction"] > 0).astype("int8")
    summary["has_missing_deductible"] = (summary["deductible_missing_fraction"] > 0).astype("int8")

    monthly = (
        claims.dropna(subset=["_month"])
        .groupby(keys + ["_month"], dropna=False)["claim_id"]
        .size()
        .unstack("_month", fill_value=0)
        .reindex(columns=month_axis, fill_value=0)
    )
    monthly_mean = monthly.mean(axis=1)
    monthly_cv = monthly.std(axis=1, ddof=0).div(monthly_mean.replace(0, np.nan))
    monthly_frame = monthly_cv.rename("monthly_claim_volume_cv").reset_index()
    summary = summary.merge(monthly_frame, on=keys, how="left", validate="one_to_one")

    claim_provider = claims[[*claim_keys, "provider_id"]].drop_duplicates(claim_keys)
    join_reports: dict[str, Any] = {}
    for table, code_column, slot_name, distinct_name, count_name in (
        (diagnoses, "diagnosis_code", "diagnosis_slot_count", "distinct_diagnosis_code_count", "diagnosis_slot_count"),
        (procedure_slots, "procedure_code", "procedure_slot_count", "distinct_icd9_procedure_code_count", "procedure_slot_count"),
    ):
        if table.empty:
            if count_name not in summary:
                summary[slot_name] = 0
            summary[distinct_name] = 0
            join_reports[slot_name] = {"status": "NOT_EVALUABLE", "reason": "Source table unavailable"}
            continue
        if code_column not in table or "claim_id" not in table:
            raise SchemaValidationError(
                f"D01 {slot_name} is missing a source code or claim key.",
                reason_code="D01_FEATURE_SLOT_COLUMNS_MISSING",
                context={"table": slot_name, "expected": ["claim_id", code_column]},
            )
        joined, join_report = validated_left_join(table, claim_provider, keys=["claim_id"], validate="many_to_one")
        join_reports[slot_name] = join_report
        slot_summary = (
            joined.dropna(subset=["provider_id"])
            .groupby(keys, dropna=False)
            .agg(
                **{
                    slot_name: (code_column, "size"),
                    distinct_name: (code_column, "nunique"),
                }
            )
            .reset_index()
        )
        summary = summary.merge(slot_summary, on=keys, how="left", validate="one_to_one")

    for name in ("diagnosis_slot_count", "distinct_diagnosis_code_count", "procedure_slot_count", "distinct_icd9_procedure_code_count"):
        if name not in summary:
            summary[name] = 0
        summary[name] = summary[name].fillna(0).astype("int64")
    summary["diagnosis_slots_per_claim"] = summary["diagnosis_slot_count"] / summary["claim_count"]
    summary["procedure_slots_per_claim"] = summary["procedure_slot_count"] / summary["claim_count"]
    if "source" not in summary:
        summary.insert(0, "source", "D01")
    summary = summary[["source", "provider_id", *D01_FEATURE_COLUMNS]].sort_values("provider_id").reset_index(drop=True)
    if not summary["provider_id"].is_unique:
        raise SchemaValidationError("D01 feature output has more than one row per provider.", reason_code="D01_FEATURE_GRAIN_INVALID")
    forbidden = {str(c).casefold() for c in summary.columns} & FORBIDDEN_FEATURE_COLUMNS
    if forbidden:
        raise SchemaValidationError("D01 feature table contains target or latent-truth fields.", reason_code="D01_FEATURE_LEAKAGE", context={"columns": sorted(forbidden)})
    metadata = {
        "source": "D01",
        "observation_grain": "provider",
        "claim_rows": int(len(claims)),
        "provider_rows": int(len(summary)),
        "observation_window_start": observation_start.date().isoformat(),
        "observation_cutoff": observation_end.date().isoformat(),
        "observation_months": [str(month) for month in month_axis],
        "prediction_type": "retrospective provider classification; target timestamp is unavailable",
        "payment_limitation": "reimbursed_amt is retrospective paid reimbursement; billed_amt remains unused because submitted-charge ground truth is unavailable",
        "provider_specialty_used": False,
        "genuine_claim_lines_used": False,
        "beneficiary_annual_totals_used": False,
        "labels_loaded": False,
        "join_reports": join_reports,
        "feature_columns": D01_FEATURE_COLUMNS,
        "source_procedure_slot_interpretation": "source-reported ICD-9-CM procedure slots; not CPT/HCPCS claim lines",
    }
    return FeatureBuildResult(summary, metadata)


def feature_dictionary() -> pd.DataFrame:
    """Return the human-readable source and availability definition per feature."""
    rows = []
    for feature in D01_FEATURE_COLUMNS:
        meaning, fields, availability = FEATURE_DEFINITIONS[feature]
        rows.append({
            "source": "D01",
            "feature": feature,
            "observation_grain": "provider",
            "definition": meaning,
            "source_fields": fields,
            "currency": "USD for observed payment/deductible fields; counts/ratios otherwise",
            "availability": availability,
            "eligible_for_retrospective_provider_classification": True,
            "eligible_for_prospective_pre_payment_prediction": False,
        })
    return pd.DataFrame(rows)
