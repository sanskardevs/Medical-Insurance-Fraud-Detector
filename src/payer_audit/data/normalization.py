"""Read-only source normalization into separate Parquet datasets."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[3]
CHUNK_SIZE = 50_000


def _write_frame(frame: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")
    return len(frame)


def _write_chunk(frame: pd.DataFrame, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / name, index=False, compression="zstd")


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, dtype="string", low_memory=False, **kwargs)


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _d01_file(cohort: str, table: str, raw: Path) -> Path:
    prefixes = {
        ("train", "providers"): "Train-",
        ("test", "providers"): "Test-",
        ("train", "beneficiaries"): "Train_Beneficiarydata-",
        ("test", "beneficiaries"): "Test_Beneficiarydata-",
        ("train", "inpatient"): "Train_Inpatientdata-",
        ("test", "inpatient"): "Test_Inpatientdata-",
        ("train", "outpatient"): "Train_Outpatientdata-",
        ("test", "outpatient"): "Test_Outpatientdata-",
    }
    prefix = prefixes[(cohort, table)]
    matches = sorted(raw.glob(f"{prefix}*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one D01 {cohort}/{table} file, found {len(matches)}")
    return matches[0]


def _normalize_d01_header(chunk: pd.DataFrame, cohort: str, setting: str) -> pd.DataFrame:
    return pd.DataFrame({
        "source": "D01", "cohort": cohort,
        "claim_id": chunk["ClaimID"].astype("string"),
        "provider_id": chunk["Provider"].astype("string"),
        "patient_id": chunk["BeneID"].astype("string"),
        "claim_start_date": pd.to_datetime(chunk["ClaimStartDt"], errors="coerce"),
        "claim_end_date": pd.to_datetime(chunk["ClaimEndDt"], errors="coerce"),
        "submission_date": pd.NaT,
        "setting": setting,
        "currency": "USD",
        "reimbursed_amt": _safe_numeric(chunk["InscClaimAmtReimbursed"]),
        "billed_amt": pd.Series(pd.NA, index=chunk.index, dtype="Float64"),
        "deductible_amt_paid": _safe_numeric(chunk.get("DeductibleAmtPaid", pd.Series(index=chunk.index, dtype="string"))),
        "admission_date": pd.to_datetime(chunk.get("AdmissionDt", pd.Series(index=chunk.index, dtype="string")), errors="coerce"),
        "discharge_date": pd.to_datetime(chunk.get("DischargeDt", pd.Series(index=chunk.index, dtype="string")), errors="coerce"),
    })


def normalize_d01(raw: Path, output: Path) -> dict[str, Any]:
    """Normalize Kaggle files per cohort, retaining the distinction between claims and code slots."""
    summary: dict[str, Any] = {"source": "D01", "tables": {}}
    for cohort in ("train", "test"):
        cohort_root = output / "D01" / cohort
        provider_ids: set[str] = set()
        beneficiary_path = _d01_file(cohort, "beneficiaries", raw)
        beneficiary = _read_csv(beneficiary_path)
        bene = pd.DataFrame({
            "source": "D01", "cohort": cohort, "patient_id": beneficiary["BeneID"].astype("string"),
            "birth_year": pd.to_datetime(beneficiary["DOB"], errors="coerce").dt.year.astype("Int64"),
            "enrollment_start": pd.NaT, "enrollment_end": pd.NaT,
            "dob_source_date": pd.to_datetime(beneficiary["DOB"], errors="coerce"),
            "dod_source_date": pd.to_datetime(beneficiary["DOD"], errors="coerce"),
            "coverage_months_part_a": _safe_numeric(beneficiary["NoOfMonths_PartACov"]),
            "coverage_months_part_b": _safe_numeric(beneficiary["NoOfMonths_PartBCov"]),
            "ip_annual_reimbursement_amt": _safe_numeric(beneficiary["IPAnnualReimbursementAmt"]),
            "op_annual_reimbursement_amt": _safe_numeric(beneficiary["OPAnnualReimbursementAmt"]),
            "feature_time_scope": "Annual reimbursement/coverage fields are not point-in-time verified; exclude from predictive features.",
        })
        _write_frame(bene, cohort_root / "beneficiaries.parquet")
        summary["tables"][f"{cohort}.beneficiaries"] = {"rows": len(bene), "columns": len(bene.columns)}

        provider_file = _d01_file(cohort, "providers", raw)
        provider_input = _read_csv(provider_file)
        provider_ids.update(provider_input["Provider"].dropna().astype(str))

        claims_total = diagnosis_total = procedure_total = 0
        for setting in ("inpatient", "outpatient"):
            source_path = _d01_file(cohort, setting, raw)
            claims_folder = cohort_root / "claims"
            diagnoses_folder = cohort_root / "diagnoses"
            procedures_folder = cohort_root / "procedure_slots"
            for part, chunk in enumerate(pd.read_csv(source_path, dtype="string", chunksize=CHUNK_SIZE, low_memory=False)):
                claims = _normalize_d01_header(chunk, cohort, setting)
                provider_ids.update(claims["provider_id"].dropna().astype(str))
                _write_chunk(claims, claims_folder, f"{setting}-{part:04d}.parquet")
                claims_total += len(claims)

                dx_cols = [c for c in chunk.columns if re.fullmatch(r"ClmDiagnosisCode_\d+", c)]
                dx_records: list[pd.DataFrame] = []
                admit = chunk.get("ClmAdmitDiagnosisCode")
                if admit is not None:
                    x = pd.DataFrame({"claim_id": chunk["ClaimID"], "diagnosis_seq": 0, "diagnosis_code": admit})
                    dx_records.append(x)
                if dx_cols:
                    melted = chunk[["ClaimID", *dx_cols]].melt("ClaimID", var_name="slot", value_name="diagnosis_code")
                    melted["diagnosis_seq"] = melted["slot"].str.extract(r"(\d+)$").astype("Int64")
                    dx_records.append(melted[["ClaimID", "diagnosis_seq", "diagnosis_code"]].rename(columns={"ClaimID": "claim_id"}))
                if dx_records:
                    dx = pd.concat(dx_records, ignore_index=True)
                    dx = dx.loc[dx["diagnosis_code"].notna() & dx["diagnosis_code"].ne("")].copy()
                    dx.insert(0, "source", "D01")
                    dx["cohort"] = cohort
                    dx["code_system"] = "ICD-9-CM diagnosis (source-reported; exact release unspecified)"
                    dx["code_version"] = pd.NA
                    dx["diagnosis_code"] = dx["diagnosis_code"].astype("string")
                    _write_chunk(dx, diagnoses_folder, f"{setting}-{part:04d}.parquet")
                    diagnosis_total += len(dx)

                proc_cols = [c for c in chunk.columns if re.fullmatch(r"ClmProcedureCode_\d+", c)]
                if proc_cols:
                    proc = chunk[["ClaimID", *proc_cols]].melt("ClaimID", var_name="slot", value_name="procedure_code")
                    proc = proc.loc[proc["procedure_code"].notna() & proc["procedure_code"].ne("")].copy()
                    proc.insert(0, "source", "D01")
                    proc["cohort"] = cohort
                    proc["claim_id"] = proc["ClaimID"].astype("string")
                    proc["procedure_seq"] = proc["slot"].str.extract(r"(\d+)$").astype("Int64")
                    proc["code_system"] = "ICD-9-CM procedure (source-reported; not CPT/HCPCS)"
                    proc = proc[["source", "cohort", "claim_id", "procedure_seq", "code_system", "procedure_code"]]
                    proc["procedure_code"] = proc["procedure_code"].astype("string")
                    _write_chunk(proc, procedures_folder, f"{setting}-{part:04d}.parquet")
                    procedure_total += len(proc)

        providers = pd.DataFrame({
            "source": "D01", "cohort": cohort, "provider_id": sorted(provider_ids),
            "specialty": pd.Series([pd.NA] * len(provider_ids), dtype="string"),
            "facility_type": pd.NA, "region": pd.NA, "network_status": pd.NA,
            "effective_from": pd.NaT, "effective_to": pd.NaT,
        })
        _write_frame(providers, cohort_root / "providers.parquet")
        summary["tables"][f"{cohort}.providers"] = {"rows": len(providers), "columns": len(providers.columns)}
        summary["tables"][f"{cohort}.claims"] = {"rows": claims_total, "grain": "one claim header per source record; no billed charge supplied"}
        summary["tables"][f"{cohort}.diagnoses"] = {"rows": diagnosis_total}
        summary["tables"][f"{cohort}.procedure_slots"] = {
            "rows": procedure_total,
            "grain": "melted source procedure-code slots, not independently billed claim lines",
        }

        if cohort == "train":
            labels = _read_csv(provider_file)
            labels["potential_fraud"] = labels["PotentialFraud"].map({"Yes": 1, "No": 0}).astype("Int8")
            labels = labels.rename(columns={"Provider": "provider_id"})
            labels.insert(0, "source", "D01")
            labels["label_scope"] = "provider"
            labels["label_provenance"] = "Kaggle PotentialFraud; provider-level only"
            labels = labels[["source", "provider_id", "potential_fraud", "label_scope", "label_provenance"]]
            _write_frame(labels, output.parent / "labels" / "D01" / "provider_labels_train.parquet")
            summary["tables"]["train.provider_labels"] = {"rows": len(labels), "columns": len(labels.columns)}
        else:
            summary["tables"]["test.provider_labels"] = {"rows": 0, "note": "unlabeled provider set retained separately"}
    return summary


def normalize_d07(raw: Path, output: Path) -> dict[str, Any]:
    source = _read_csv(raw / "claims_sample.csv")
    line = pd.DataFrame({
        "source": "D07", "claim_id": source["claim_id"].astype("string"), "line_id": "1",
        "provider_id": source["provider_id"].astype("string"), "patient_id": source["patient_id"].astype("string"),
        "service_date": pd.to_datetime(source["service_date"], errors="coerce"), "submission_date": pd.NaT,
        "specialty": pd.NA, "code_system": "D07 synthetic procedure category", "cpt_code": pd.NA,
        "source_procedure_code": pd.NA, "procedure_category": source["procedure_category"].astype("string"),
        "units": pd.NA, "billed_amt": _safe_numeric(source["billed_amount"]), "currency": "USD",
        "modifier": pd.NA, "place_of_service": pd.NA, "patient_complexity": pd.NA,
        "complexity_feature_asof": pd.NaT, "severity_source": source["severity"].astype("string"),
        "diagnosis_group_source": source["diagnosis_group"].astype("string"),
    })
    claims = pd.DataFrame({
        "source": "D07", "claim_id": source["claim_id"].astype("string"),
        "provider_id": source["provider_id"].astype("string"), "patient_id": source["patient_id"].astype("string"),
        "claim_start_date": line["service_date"], "claim_end_date": line["service_date"],
        "submission_date": pd.NaT, "setting": pd.NA, "currency": "USD", "reimbursed_amt": pd.NA,
        "billed_amt": line["billed_amt"],
    })
    labels = pd.DataFrame({
        "source": "D07", "claim_id": source["claim_id"].astype("string"),
        "is_fraud": _safe_numeric(source["is_fraud"]).astype("Int8"),
        "fraud_scheme": source["fraud_scheme"].astype("string"),
        "label_provenance": "D07 synthetic sample label; CC BY-NC-SA 4.0; not independent adjudication",
    })
    providers = pd.DataFrame({"source": "D07", "provider_id": sorted(source["provider_id"].dropna().unique())})
    providers["specialty"] = pd.NA
    providers["facility_type"] = pd.NA
    providers["region"] = pd.NA
    providers["network_status"] = pd.NA
    providers["effective_from"] = pd.NaT
    providers["effective_to"] = pd.NaT
    base = output / "D07"
    _write_frame(line, base / "claim_lines.parquet")
    _write_frame(claims, base / "claims.parquet")
    _write_frame(labels, output.parent / "labels" / "D07" / "claim_labels.parquet")
    _write_frame(providers, base / "providers.parquet")
    return {"source": "D07", "tables": {"claim_lines": len(line), "claims": len(claims), "claim_labels": len(labels), "providers": len(providers)}}


def normalize_d08(raw: Path, output: Path) -> dict[str, Any]:
    medical = _read_csv(raw / "medical_claims.csv")
    members_raw = _read_csv(raw / "members.csv")
    providers_raw = _read_csv(raw / "providers.csv")
    claims = pd.DataFrame({
        "source": "D08", "claim_id": medical["claim_id"].astype("string"),
        "provider_id": medical["billing_npi"].astype("string"), "rendering_provider_id": medical["rendering_npi"].astype("string"),
        "patient_id": medical["member_id"].astype("string"),
        "claim_start_date": pd.to_datetime(medical["service_date_from"], errors="coerce"),
        "claim_end_date": pd.to_datetime(medical["service_date_to"], errors="coerce"),
        "submission_date": pd.NaT, "adjudication_date": pd.to_datetime(medical["adjudication_date"], errors="coerce"),
        "setting": medical["claim_type"].astype("string"), "currency": "USD",
        "reimbursed_amt": pd.Series(pd.NA, index=medical.index, dtype="Float64"),
        "paid_amt": _safe_numeric(medical["paid_amount"]), "billed_amt": _safe_numeric(medical["billed_amount"]),
        "allowed_amt": _safe_numeric(medical["allowed_amount"]), "claim_status": medical["claim_status"].astype("string"),
    })
    lines = pd.DataFrame({
        "source": "D08", "claim_id": medical["claim_id"].astype("string"), "line_id": "1",
        "provider_id": medical["billing_npi"].astype("string"), "rendering_provider_id": medical["rendering_npi"].astype("string"),
        "patient_id": medical["member_id"].astype("string"),
        "service_date": pd.to_datetime(medical["service_date_from"], errors="coerce"),
        "service_date_to": pd.to_datetime(medical["service_date_to"], errors="coerce"),
        "submission_date": pd.NaT, "adjudication_date": pd.to_datetime(medical["adjudication_date"], errors="coerce"),
        "specialty": medical["provider_specialty"].astype("string"),
        "code_system": "D08 source-reported CPT field; synthetic sample provenance; code-list rights not independently verified",
        "cpt_code": medical["cpt_code"].astype("string"), "source_procedure_code": medical["cpt_code"].astype("string"),
        "procedure_category": medical["cpt_category"].astype("string"), "units": _safe_numeric(medical["service_units"]),
        "billed_amt": _safe_numeric(medical["billed_amount"]), "currency": "USD",
        "modifier": medical["modifier1"].astype("string"), "modifier2": medical["modifier2"].astype("string"),
        "place_of_service": medical["place_of_service"].astype("string"), "patient_complexity": pd.NA,
        "complexity_feature_asof": pd.NaT,
        "complexity_availability": "No source as-of timestamp; excluded from leakage-safe modeling.",
    })
    labels = pd.DataFrame({
        "source": "D08", "claim_id": medical["claim_id"].astype("string"),
        "is_fraud": _safe_numeric(medical["fraud_label"]).astype("Int8"),
        "fraud_pattern_type": medical["fraud_pattern_type"].astype("string"),
        "label_provenance": "D08 statistical synthetic labels; not independently adjudicated; CC BY-NC 4.0",
    })
    members = members_raw.rename(columns={"member_id": "patient_id"}).copy()
    beneficiaries = pd.DataFrame({
        "source": "D08", "patient_id": members["patient_id"].astype("string"),
        "birth_year": pd.Series(pd.NA, index=members.index, dtype="Int64"),
        "enrollment_start": pd.to_datetime(members["enrollment_start"], errors="coerce"),
        "enrollment_end": pd.to_datetime(members["enrollment_end"], errors="coerce"),
        "age_source_year_unknown": _safe_numeric(members["age"]),
        "hcc_risk_score": _safe_numeric(members["hcc_risk_score"]),
        "n_chronic_conditions": _safe_numeric(members["n_chronic_conditions"]),
        "complexity_asof": pd.NaT,
        "feature_provenance": "Current sample member profile; no verified feature-as-of timestamp; retrospective use only.",
    })
    provider_id = providers_raw["provider_npi"].astype("string")
    providers = pd.DataFrame({
        "source": "D08", "provider_id": provider_id,
        "specialty": providers_raw["specialty"].astype("string"),
        "facility_type": providers_raw["provider_type"].astype("string"),
        "region": providers_raw["state"].astype("string"),
        "network_status": providers_raw["network_status"].astype("string"),
        "effective_from": pd.NaT, "effective_to": pd.NaT,
        "nucc_taxonomy_source": providers_raw["nucc_taxonomy"].astype("string"),
        "group_id_source": providers_raw["group_id"].astype("string"),
    })
    diagnosis_columns = [column for column in ("primary_icd10_cm", "dx2", "dx3", "dx4", "dx5") if column in medical]
    diagnoses = medical[["claim_id", *diagnosis_columns]].melt("claim_id", var_name="slot", value_name="diagnosis_code")
    diagnoses = diagnoses.loc[diagnoses["diagnosis_code"].notna() & diagnoses["diagnosis_code"].ne("")].copy()
    diagnoses.insert(0, "source", "D08")
    diagnoses["diagnosis_seq"] = diagnoses["slot"].map({"primary_icd10_cm": 1, "dx2": 2, "dx3": 3, "dx4": 4, "dx5": 5}).astype("Int8")
    diagnoses["code_system"] = "D08 source-reported ICD-10-CM field; synthetic sample provenance"
    diagnoses["code_version"] = pd.NA
    diagnoses["diagnosis_code"] = diagnoses["diagnosis_code"].astype("string")
    diagnoses = diagnoses[["source", "claim_id", "diagnosis_seq", "code_system", "diagnosis_code", "code_version"]]
    # Explicit retrospective-only formula table. It never enters Track C or the leakage-safe split.
    joined = lines[["source", "claim_id", "line_id", "provider_id", "patient_id", "service_date", "specialty", "cpt_code", "procedure_category", "units", "billed_amt", "currency"]].merge(
        beneficiaries[["patient_id", "hcc_risk_score", "n_chronic_conditions"]], on="patient_id", how="left", validate="many_to_one"
    )
    joined["patient_complexity"] = joined["n_chronic_conditions"].astype("Float64")
    joined["feature_asof"] = pd.NaT
    joined["demonstration_scope"] = "retrospective D08 descriptive formula field mapping only; not point-in-time safe"
    base = output / "D08"
    for name, frame in (("claims", claims), ("claim_lines", lines), ("diagnoses", diagnoses),
                        ("beneficiaries", beneficiaries), ("providers", providers),
                        ("retrospective_formula_demo", joined)):
        _write_frame(frame, base / f"{name}.parquet")
    _write_frame(labels, output.parent / "labels" / "D08" / "claim_labels.parquet")
    return {"source": "D08", "tables": {"claims": len(claims), "claim_lines": len(lines), "claim_labels": len(labels),
                                           "beneficiaries": len(beneficiaries), "providers": len(providers),
                                           "retrospective_formula_demo": len(joined)}}


def _icd_record(name: str, line: str) -> tuple[list[str], list[str]] | None:
    text = line.rstrip("\r\n")
    if not text:
        return None
    if name == "icd10cm_codes_2023.txt":
        match = re.match(r"^([A-Z0-9]{3,7})\s+(.+?)\s*$", text)
        return (["code", "description"], list(match.groups())) if match else None
    if name == "icd10pcs_codes_2023.txt":
        match = re.match(r"^([A-Z0-9]{7})\s+(.+?)\s*$", text)
        return (["code", "description"], list(match.groups())) if match else None
    if name == "icd10cm_order_2023.txt":
        return (["sequence", "code", "billable_indicator", "short_description", "long_description"],
                [text[0:5].strip(), text[6:13].strip(), text[14:15].strip(), text[16:76].strip(), text[77:].strip()])
    if name == "icd10cm_order_addenda_2023.txt":
        if not text.startswith(("Add:", "Delete:", "Revise from:", "Revise to:")):
            return None
        return (["action", "billable_indicator", "code", "short_description", "long_description"],
                [text[0:13].strip(), text[13:14].strip(), text[15:22].strip(), text[23:83].strip(), text[84:].strip()])
    if name in {"icd10cm_codes_addenda_2023.txt", "codes_addenda_2023.txt"}:
        if not text.startswith(("Add:", "Delete:", "Revise from:", "Revise to:")):
            return None
        return (["action", "code", "description"], [text[0:13].strip(), text[13:20].strip(), text[21:].strip()])
    return None


def normalize_d05(raw: Path, output: Path) -> dict[str, Any]:
    base = output / "D05"
    summary: dict[str, Any] = {"source": "D05", "tables": {}}
    for archive_path in sorted(raw.glob("FY2023_ICD10_*/2023.zip")):
        archive_label = archive_path.parent.name
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.namelist():
                if not member.endswith(".txt"):
                    continue
                name = Path(member).name
                rows: list[list[str]] = []
                columns: list[str] | None = None
                with archive.open(member) as source:
                    for raw_line in source:
                        parsed = _icd_record(name, raw_line.decode("utf-8-sig", errors="replace"))
                        if parsed is None:
                            continue
                        cols, values = parsed
                        if columns is None:
                            columns = cols
                        if cols != columns:
                            raise ValueError(f"ICD schema changed in {archive_label}/{member}")
                        rows.append(values)
                frame = pd.DataFrame(rows, columns=columns or [])
                frame.insert(0, "source", "D05")
                frame.insert(1, "code_system", "ICD-10-CM" if "_CM" in archive_label else "ICD-10-PCS")
                frame.insert(2, "code_version", "FY2023")
                frame.insert(3, "reference_file", name)
                key = f"{archive_label}.{Path(name).stem}"
                _write_frame(frame, base / key / "part-00000.parquet")
                summary["tables"][key] = {"rows": len(frame), "columns": len(frame.columns), "original_archive_member": member}
    return summary


def normalize_sources(root: Path = ROOT) -> dict[str, Any]:
    """Normalize locally acquired, permitted sources without changing raw files."""
    raw = root / "data" / "raw"
    out = root / "data" / "interim"
    summaries = [
        normalize_d01(raw / "D01_kaggle", out),
        normalize_d07(raw / "D07_health_claims", out),
        normalize_d08(raw / "D08_hlt008", out),
        normalize_d05(raw / "D05_icd", out),
    ]
    result = {"sources": summaries}
    (root / "data" / "metadata").mkdir(parents=True, exist_ok=True)
    (root / "data" / "metadata" / "phase2_normalization_summary.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    return result
