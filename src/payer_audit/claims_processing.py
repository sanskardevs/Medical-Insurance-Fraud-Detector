"""Validated, source-local Pandas joins and descriptive claim summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from payer_audit.exceptions import SchemaValidationError
from payer_audit.ingest import NormalizedBatch


IDENTIFIER_COLUMNS = {
    "source", "claim_id", "line_id", "provider_id", "patient_id", "beneficiary_id",
    "provider_npi", "rendering_provider_id", "code", "code1", "code2", "cpt_code",
    "procedure_code", "diagnosis_code", "modifier", "modifier2", "code_version",
}


def read_csv_typed(path: Path | str, *, dtype_overrides: dict[str, str] | None = None, **kwargs: Any) -> pd.DataFrame:
    """Read CSV with identifiers/code strings kept intact (including leading zeros)."""
    options = {"dtype": "string", "low_memory": False}
    options.update(kwargs)
    if dtype_overrides:
        dtype = options.get("dtype")
        dtype_map = dict(dtype) if isinstance(dtype, dict) else {}
        dtype_map.update(dtype_overrides)
        options["dtype"] = dtype_map
    return pd.read_csv(path, **options)


def read_parquet(path: Path | str, *, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet table while retaining the stored Arrow/Pandas field types."""
    return pd.read_parquet(path, columns=columns)


def _scoped_keys(left: pd.DataFrame, right: pd.DataFrame, keys: Iterable[str]) -> list[str]:
    left_sources = set(left["source"].dropna().astype(str)) if "source" in left else set()
    right_sources = set(right["source"].dropna().astype(str)) if "source" in right else set()
    if left_sources and right_sources and left_sources != right_sources:
        raise SchemaValidationError(
            "A Pandas join attempted to cross source namespaces.",
            reason_code="CROSS_SOURCE_JOIN_BLOCKED",
            context={"left_sources": sorted(left_sources), "right_sources": sorted(right_sources)},
        )
    result = list(keys)
    for scope_key in ("source", "cohort"):
        if scope_key in left.columns and scope_key in right.columns and scope_key not in result:
            result.insert(0, scope_key)
    missing = [key for key in result if key not in left.columns or key not in right.columns]
    if missing:
        raise SchemaValidationError(
            "Join keys are missing from a source table.",
            reason_code="JOIN_KEY_MISSING",
            context={"keys": missing},
        )
    return result


def validated_left_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    keys: Iterable[str],
    validate: str = "many_to_one",
    suffixes: tuple[str, str] = ("", "_reference"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Left join without silent key multiplication; return explicit coverage counts."""
    if left.empty:
        return left.copy(), {"rows_before": 0, "rows_after": 0, "matched_rows": 0, "unmatched_rows": 0}
    scoped = _scoped_keys(left, right, keys)
    marker = "__payer_audit_match"
    right_data = right.copy()
    if right_data.duplicated(scoped).any() and validate in {"many_to_one", "one_to_one"}:
        duplicates = int(right_data.duplicated(scoped, keep=False).sum())
        raise SchemaValidationError(
            "The right-side join keys are not unique for the requested cardinality.",
            reason_code="JOIN_REFERENCE_KEY_DUPLICATE",
            context={"keys": scoped, "duplicate_rows": duplicates},
        )
    right_data[marker] = True
    result = left.merge(
        right_data,
        how="left",
        on=scoped,
        validate=validate,
        suffixes=suffixes,
        sort=False,
    )
    matched = int(result[marker].fillna(False).sum())
    report = {
        "keys": scoped,
        "cardinality": validate,
        "rows_before": int(len(left)),
        "rows_after": int(len(result)),
        "matched_rows": matched,
        "unmatched_rows": int(len(result) - matched),
        "row_count_preserved": len(result) == len(left),
    }
    return result.drop(columns=[marker]), report


def melt_code_slots(
    frame: pd.DataFrame,
    *,
    id_vars: list[str],
    code_columns: list[str],
    code_system: str,
    value_name: str = "code",
) -> pd.DataFrame:
    """Convert wide code slots to long records without converting code strings."""
    missing = [column for column in [*id_vars, *code_columns] if column not in frame]
    if missing:
        raise SchemaValidationError(
            "Cannot reshape code slots because expected columns are missing.",
            reason_code="CODE_SLOT_COLUMNS_MISSING",
            context={"columns": missing},
        )
    result = frame.melt(id_vars=id_vars, value_vars=code_columns, var_name="slot", value_name=value_name)
    result = result.loc[result[value_name].notna() & result[value_name].astype("string").str.strip().ne("")].copy()
    result[value_name] = result[value_name].astype("string")
    result["code_system"] = code_system
    return result.reset_index(drop=True)


def _claim_scope_keys(claims: pd.DataFrame) -> list[str]:
    return [column for column in ("source", "cohort", "claim_id") if column in claims]


def validate_batch_joins(batch: NormalizedBatch) -> dict[str, Any]:
    """Exercise validated joins and return row counts plus unmatched-key counts."""
    claims = batch.claims
    providers = batch.providers
    beneficiaries = batch.beneficiaries
    lines = batch.lines
    report: dict[str, Any] = {"source": batch.source, "cohort": batch.cohort, "joins": {}}

    if not claims.empty and not providers.empty and "provider_id" in providers:
        _, result = validated_left_join(claims, providers, keys=["provider_id"])
        report["joins"]["claims_to_providers"] = result
    else:
        report["joins"]["claims_to_providers"] = {"status": "NOT_EVALUABLE", "reason": "provider table unavailable"}

    if not claims.empty and not beneficiaries.empty and "patient_id" in beneficiaries:
        _, result = validated_left_join(claims, beneficiaries, keys=["patient_id"])
        report["joins"]["claims_to_beneficiaries"] = result
    else:
        report["joins"]["claims_to_beneficiaries"] = {
            "status": "NOT_EVALUABLE",
            "reason": "No separate beneficiary table is available for this source/cohort.",
            "rows_before": int(len(claims)),
        }

    if not lines.empty and not claims.empty:
        claim_keys = _claim_scope_keys(claims)
        join_keys = [key for key in claim_keys if key in lines.columns]
        joined, result = validated_left_join(lines, claims, keys=[key for key in join_keys if key != "claim_id"] + ["claim_id"])
        report["joins"]["claim_lines_to_claims"] = result
        # Check provider and patient associations after the validated parent join.
        for field in ("provider_id", "patient_id"):
            parent_field = f"{field}_reference"
            if parent_field in joined and field in joined:
                result[f"{field}_association_mismatches"] = int(
                    (joined[field].notna() & joined[parent_field].notna() & joined[field].ne(joined[parent_field])).sum()
                )
    else:
        report["joins"]["claim_lines_to_claims"] = {
            "status": "NOT_EVALUABLE" if lines.empty else "NOT_EVALUABLE",
            "reason": "Source does not provide genuine independently billed claim lines.",
            "rows_before": int(len(lines)),
        }

    if not lines.empty and not batch.procedure_catalog.empty and "DEMO" in set(lines.get("code_system", pd.Series(dtype="object")).dropna().astype(str)):
        demo_lines = lines.loc[lines["code_system"].astype("string").eq("DEMO")].copy()
        catalog = batch.procedure_catalog.rename(columns={"procedure_code": "cpt_code"})
        _, result = validated_left_join(
            demo_lines,
            catalog,
            keys=["code_system", "cpt_code"],
        )
        report["joins"]["procedure_lines_to_compatible_catalog"] = result
        report["joins"]["procedure_lines_to_compatible_catalog"]["reference_origin"] = (
            "Fictional Track C DEMO catalog; not a CPT/HCPCS code list."
        )
    else:
        report["joins"]["procedure_lines_to_compatible_catalog"] = {
            "status": "NOT_EVALUABLE",
            "reason": "No authorized compatible procedure catalog is available for this source code system.",
            "rows_before": int(len(lines)),
        }

    report["joins"]["diagnoses_to_compatible_versioned_icd"] = diagnosis_reference_compatibility(batch)
    report["joins"]["eligible_lines_to_peer_reference"] = peer_reference_lookup(batch)[1]
    report["source_local"] = True
    report["d01_provider_id_joined_to_cms_npi"] = False
    report["d01_procedure_slots_promoted_to_lines"] = False
    return report


def diagnosis_reference_compatibility(batch: NormalizedBatch, d05_root: Path | str | None = None) -> dict[str, Any]:
    """Avoid an ICD match unless source system and exact version are compatible."""
    diagnoses = batch.diagnoses
    if diagnoses.empty:
        return {"status": "NOT_EVALUABLE", "reason": "No diagnosis rows are available."}
    systems = set(diagnoses.get("code_system", pd.Series(dtype="object")).dropna().astype(str))
    versions = set(diagnoses.get("code_version", pd.Series(dtype="object")).dropna().astype(str))
    if batch.source == "D01" and any("ICD-9-CM" in system for system in systems):
        return {
            "status": "NOT_EVALUABLE",
            "reason": "D01 is source-reported ICD-9-CM with unspecified release; D05 FY2023 ICD-10 is not compatible.",
            "rows_before": int(len(diagnoses)),
            "reference_origin": "D05 FY2023 ICD-10-CM/PCS; intentionally not joined",
        }
    if batch.source == "D08" and any("ICD-10-CM" in system for system in systems) and not versions:
        return {
            "status": "NOT_EVALUABLE",
            "reason": "D08 diagnosis rows identify ICD-10-CM but do not provide a verified code release.",
            "rows_before": int(len(diagnoses)),
        }
    if not versions:
        return {
            "status": "NOT_EVALUABLE",
            "reason": "Diagnosis reference version is missing or does not match an available reference.",
            "rows_before": int(len(diagnoses)),
        }
    root = Path(d05_root) if d05_root is not None else Path(__file__).resolve().parents[2] / "data/interim/D05"
    # Only the FY2023 CM code table is eligible, and only if the input explicitly says FY2023 ICD-10-CM.
    refs = sorted(root.glob("FY2023_ICD10_CM.icd10cm_codes_2023/*.parquet"))
    if versions == {"FY2023"} and any("ICD-10-CM" in system for system in systems) and refs:
        reference = pd.read_parquet(refs[0])
        if "code" not in reference:
            return {"status": "NOT_EVALUABLE", "reason": "D05 reference table lacks a code field."}
        matched = diagnoses["diagnosis_code"].astype("string").isin(reference["code"].astype("string"))
        return {
            "status": "SUPPORTED_VERSIONED_REFERENCE",
            "rows_before": int(len(diagnoses)),
            "matched_rows": int(matched.sum()),
            "unmatched_rows": int((~matched).sum()),
            "reference_origin": "CMS D05 ICD-10-CM FY2023",
        }
    return {"status": "NOT_EVALUABLE", "reason": "No exact system and release match is available.", "rows_before": int(len(diagnoses))}


def peer_reference_lookup(batch: NormalizedBatch) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach the latest non-future same-source synthetic peer reference, without scoring."""
    lines = batch.lines
    peers = batch.peer_reference
    if lines.empty or peers.empty:
        return lines.copy(), {
            "status": "NOT_EVALUABLE",
            "reason": "A genuine line table or source-specific peer reference is unavailable.",
            "rows_before": int(len(lines)),
        }
    if "source" in peers and set(peers["source"].dropna().astype(str)) != {batch.source}:
        raise SchemaValidationError(
            "Peer-reference join would cross source namespaces.",
            reason_code="CROSS_SOURCE_PEER_JOIN_BLOCKED",
            context={"source": batch.source},
        )
    required = {"specialty", "cpt_code", "setting", "reference_year", "service_count", "reference_charge"}
    # The line table needs service_date; reference_year belongs to the peer table.
    needed_lines = {"specialty", "cpt_code", "setting", "service_date"}
    if not needed_lines.issubset(lines.columns) or not required.issubset(peers.columns):
        return lines.copy(), {
            "status": "NOT_EVALUABLE",
            "reason": "Required specialty/code/setting/date or peer support fields are unavailable.",
            "rows_before": int(len(lines)),
        }
    frame = lines.copy()
    frame["_service_year"] = pd.to_datetime(frame["service_date"], errors="coerce").dt.year
    peer = peers.copy().rename(columns={"reference_year": "peer_reference_year"})
    line_keys = [column for column in ("source", "claim_id", "line_id") if column in frame]
    candidates = frame.merge(
        peer[["source", "specialty", "cpt_code", "setting", "peer_reference_year", "service_count", "reference_charge", "reference_origin"]],
        how="left",
        on=["source", "specialty", "cpt_code", "setting"],
        validate="many_to_many",
        sort=False,
    )
    is_future = candidates["peer_reference_year"].notna() & candidates["_service_year"].notna() & (candidates["peer_reference_year"] > candidates["_service_year"])
    future_count = int(is_future.sum())
    candidates = candidates.loc[~is_future].sort_values("peer_reference_year", na_position="first")
    merged = candidates.drop_duplicates(line_keys, keep="last")
    matched_count = int(merged["peer_reference_year"].notna().sum())
    merged["peer_reference_timing"] = "retrospective; no point-in-time benchmark guarantee"
    report = {
        "status": "SUPPORTED_RETROSPECTIVE_LOOKUP",
        "rows_before": int(len(lines)),
        "rows_after": int(len(merged)),
        "matched_rows": matched_count,
        "unmatched_rows": int(len(merged) - matched_count),
        "future_reference_rows_excluded": future_count,
        "row_count_preserved": len(merged) == len(lines),
        "reference_origin": "Track C fictional peer_reference; not CMS or market data",
        "scoring_implemented": False,
    }
    return merged.drop(columns=["_service_year"]), report


def provider_procedure_pivot(lines: pd.DataFrame, *, value: str = "units") -> pd.DataFrame:
    """Pivot service volume to a provider-by-procedure descriptive matrix."""
    if lines.empty:
        return pd.DataFrame()
    if value not in lines:
        raise SchemaValidationError("Requested pivot value is unavailable.", reason_code="PIVOT_VALUE_MISSING", context={"field": value})
    return lines.pivot_table(
        index=["source", "provider_id"],
        columns="cpt_code",
        values=value,
        aggfunc="sum",
        fill_value=0,
        observed=True,
    )


def procedure_frequency(lines: pd.DataFrame) -> pd.DataFrame:
    """Return source-local provider/procedure counts with missing codes kept separate."""
    if lines.empty:
        return pd.DataFrame(columns=["source", "provider_id", "cpt_code", "line_count", "patient_count"])
    return (
        lines.groupby(["source", "provider_id", "cpt_code"], dropna=False, as_index=False)
        .agg(line_count=("line_id", "size"), patient_count=("patient_id", "nunique"))
        .sort_values(["source", "provider_id", "line_count"], ascending=[True, True, False])
        .reset_index(drop=True)
    )


def provider_summary(batch: NormalizedBatch) -> pd.DataFrame:
    """All-period descriptive summaries, explicitly separate from future features."""
    claims = batch.claims
    if claims.empty:
        return pd.DataFrame()
    frame = claims.copy().pipe(
        lambda data: data.assign(
            _setting=data.get("setting", pd.Series(pd.NA, index=data.index)).astype("string").str.casefold(),
            _patient_present=data.get("patient_id", pd.Series(pd.NA, index=data.index)).notna(),
            _reimbursement=pd.to_numeric(data.get("reimbursed_amt", pd.Series(pd.NA, index=data.index)), errors="coerce"),
            _submitted_charge=pd.to_numeric(data.get("billed_amt", pd.Series(pd.NA, index=data.index)), errors="coerce"),
        )
    )
    summary = (
        frame.groupby(["source", "provider_id"], dropna=False)
        .agg(
            claim_count=("claim_id", "size"),
            unique_patient_count=("patient_id", "nunique"),
            mean_reimbursed_amt=("_reimbursement", "mean"),
            total_reimbursed_amt=("_reimbursement", lambda s: s.sum(min_count=1)),
            mean_claim_submitted_charge=("_submitted_charge", "mean"),
            total_claim_submitted_charge=("_submitted_charge", lambda s: s.sum(min_count=1)),
            reimbursement_observed_rows=("_reimbursement", "count"),
            submitted_charge_observed_rows=("_submitted_charge", "count"),
            inpatient_claim_count=("_setting", lambda s: int(s.eq("inpatient").sum())),
            outpatient_claim_count=("_setting", lambda s: int(s.eq("outpatient").sum())),
        )
        .reset_index()
        .assign(
            reimbursement_coverage=lambda data: data["reimbursement_observed_rows"] / data["claim_count"],
            submitted_charge_coverage=lambda data: data["submitted_charge_observed_rows"] / data["claim_count"],
            summary_scope="all-period descriptive; not a point-in-time model feature",
        )
        .pipe(lambda data: data.sort_values(["claim_count", "provider_id"], ascending=[False, True]).reset_index(drop=True))
    )
    lines = batch.lines
    if not lines.empty:
        line_work = lines.assign(
            _line_billed=pd.to_numeric(lines.get("billed_amt", pd.Series(pd.NA, index=lines.index)), errors="coerce"),
        )
        line_summary = (
            line_work.groupby(["source", "provider_id"], dropna=False)
            .agg(
                procedure_line_count=("line_id", "size"),
                line_patient_count=("patient_id", "nunique"),
                mean_line_submitted_charge=("_line_billed", "mean"),
                total_line_submitted_charge=("_line_billed", lambda s: s.sum(min_count=1)),
                line_submitted_charge_observed_rows=("_line_billed", "count"),
            )
            .reset_index()
            .assign(line_charge_coverage=lambda data: data["line_submitted_charge_observed_rows"] / data["procedure_line_count"])
        )
        summary = (
            summary.set_index(["source", "provider_id"])
            .join(line_summary.set_index(["source", "provider_id"]), how="left", validate="one_to_one")
            .reset_index()
        )
        summary["submitted_charge_grain"] = "claim header and source-provided line amounts reported separately"
    else:
        summary["procedure_line_count"] = 0
        summary["line_patient_count"] = 0
        summary["mean_line_submitted_charge"] = pd.NA
        summary["total_line_submitted_charge"] = pd.NA
        summary["line_submitted_charge_observed_rows"] = 0
        summary["line_charge_coverage"] = pd.NA
        summary["submitted_charge_grain"] = "claim header only; no genuine procedure lines provided"
    return summary

