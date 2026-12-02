#!/usr/bin/env python3
"""Inspect immutable raw files and regenerate Phase 1 registry/report metadata."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "datasets.yaml"
CHUNK_SIZE = 100_000
TABLE_EXTENSIONS = {".csv", ".tsv", ".psv", ".txt", ".dat"}
STRING_TOKENS = (
    "ID", "NPI", "PROVIDER", "PRVDR", "BENE", "PATIENT", "MEMBER", "CLAIM",
    "CLM", "HCPCS", "CPT", "ICD", "DIAG", "PROC", "MODIFIER", "DRG", "NDC", "ZIP",
)


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_stream(open_handle: Callable[[], Any]) -> str:
    digest = hashlib.sha256()
    with open_handle() as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classify_columns(columns: list[str]) -> dict[str, list[str]]:
    upper = {column: column.upper() for column in columns}
    ids = [
        name for name, normalized in upper.items()
        if any(token in normalized for token in ("ID", "NPI", "PROVIDER", "PRVDR", "BENE", "PATIENT", "MEMBER", "CLAIM", "CLM"))
    ]
    monetary = [
        name for name, normalized in upper.items()
        if any(token in normalized for token in ("AMOUNT", "AMT", "CHARGE", "CHRG", "BILLED", "PAID", "PAYMENT", "REIMB", "ALLOWED", "COST"))
    ]
    codes = [
        name for name, normalized in upper.items()
        if any(token in normalized for token in ("HCPCS", "CPT", "ICD", "DIAG", "PROC", "MODIFIER", "DRG", "NDC", "CODE"))
    ]
    fraud = [name for name, normalized in upper.items() if "FRAUD" in normalized]
    return {"potential_key_or_foreign_key_fields": ids, "monetary_fields": monetary,
            "diagnosis_procedure_or_modifier_fields": codes, "fraud_label_fields": fraud}


def infer_separator(path: Path, configured: str | None = None) -> str:
    if configured:
        return configured
    if path.suffix.lower() == ".tsv":
        return "\t"
    if path.suffix.lower() == ".psv":
        return "|"
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        line = handle.readline()
    try:
        return csv.Sniffer().sniff(line, delimiters=",|\t;").delimiter
    except csv.Error:
        return ","


def inspect_delimited(
    open_handle: Callable[[], Any],
    label: str,
    source_id: str,
    dataset: dict[str, Any],
    content_bytes: int | None,
) -> dict[str, Any]:
    configured_separator = dataset.get("separator")
    suffix = Path(label.split("!")[-1]).suffix.lower()
    separator = configured_separator or ("\t" if suffix == ".tsv" else "|" if suffix == ".psv" else None)
    if separator is None:
        with open_handle() as sniff_handle:
            first_line = sniff_handle.readline()
        if isinstance(first_line, bytes):
            first_line = first_line.decode("utf-8-sig", errors="replace")
        try:
            separator = csv.Sniffer().sniff(first_line, delimiters=",|\t;").delimiter
        except csv.Error:
            separator = ","
    with open_handle() as handle:
        sample = pd.read_csv(handle, sep=separator, nrows=5000, low_memory=False, dtype_backend="numpy_nullable")
    columns = list(sample.columns)
    configured_strings = {str(c).casefold() for c in dataset.get("string_columns", [])}
    forced_dtypes = {
        column: "string"
        for column in columns
        if column.casefold() in configured_strings
        or any(token in column.upper() for token in STRING_TOKENS)
    }

    rows = 0
    missing: dict[str, int] = defaultdict(int)
    duplicate_count = 0
    seen_hashes: set[int] = set()
    dtypes: dict[str, str] = {}
    with open_handle() as handle:
        for chunk in pd.read_csv(
            handle, sep=separator, chunksize=CHUNK_SIZE, low_memory=False,
            dtype=forced_dtypes or None, dtype_backend="numpy_nullable",
        ):
            rows += len(chunk)
            if not dtypes:
                dtypes = {str(key): str(value) for key, value in chunk.dtypes.items()}
            for column, count in chunk.isna().sum().items():
                missing[str(column)] += int(count)
            hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype="uint64", copy=False)
            for value in hashes:
                number = int(value)
                if number in seen_hashes:
                    duplicate_count += 1
                else:
                    seen_hashes.add(number)

    fields = classify_columns(columns)
    return {
        "source_id": source_id,
        "file_name": Path(label.split("!")[-1]).name,
        "archive_member": label.split("!", 1)[1] if "!" in label else None,
        "file_format": suffix.lstrip(".") or "delimited_text",
        "file_size_bytes": content_bytes,
        "row_count": rows,
        "column_count": len(columns),
        "column_names": columns,
        "column_dtypes": dtypes,
        "missing_value_counts": dict(missing),
        "duplicate_record_count": duplicate_count,
        "potential_key_fields_unverified": fields["potential_key_or_foreign_key_fields"],
        "monetary_fields": fields["monetary_fields"],
        "currency": dataset.get("currency"),
        "diagnosis_procedure_or_modifier_fields": fields["diagnosis_procedure_or_modifier_fields"],
        "fraud_label_fields": fields["fraud_label_fields"],
        "fraud_label_scope": dataset.get("label_scope"),
        "synthetic_or_observed_origin": dataset.get("origin"),
        "known_limitations": dataset.get("limitations"),
        "inspection_method": f"pandas chunked CSV parse ({CHUNK_SIZE:,} rows per chunk); IDs/code-like columns forced to string",
        "inspection_status": "ok",
    }


def fixed_width_fields(member_name: str, line: str) -> tuple[list[str], list[str]] | None:
    """Return a source-defined ICD FY2023 record schema and values."""
    name = Path(member_name).name
    text = line.rstrip("\r\n")
    if not text:
        return None
    if name == "icd10cm_codes_2023.txt":
        match = re.match(r"^([A-Z0-9]{3,7})\s+(.+?)\s*$", text)
        columns = ["code", "description"]
        values = list(match.groups()) if match else None
    elif name == "icd10pcs_codes_2023.txt":
        match = re.match(r"^([A-Z0-9]{7})\s+(.+?)\s*$", text)
        columns = ["code", "description"]
        values = list(match.groups()) if match else None
    elif name == "icd10cm_order_2023.txt":
        columns = ["sequence", "code", "billable_indicator", "short_description", "long_description"]
        values = [text[0:5].strip(), text[6:13].strip(), text[14:15].strip(), text[16:76].strip(), text[77:].strip()]
    elif name == "icd10cm_order_addenda_2023.txt":
        if not text.startswith(("Add:", "Delete:", "Revise from:", "Revise to:")):
            return None
        columns = ["action", "billable_indicator", "code", "short_description", "long_description"]
        values = [text[0:13].strip(), text[13:14].strip(), text[15:22].strip(), text[23:83].strip(), text[84:].strip()]
    elif name in {"icd10cm_codes_addenda_2023.txt", "codes_addenda_2023.txt"}:
        if not text.startswith(("Add:", "Delete:", "Revise from:", "Revise to:")):
            return None
        columns = ["action", "code", "description"]
        values = [text[0:13].strip(), text[13:20].strip(), text[21:].strip()]
    else:
        return None
    if values is None:
        raise ValueError(f"Unrecognized fixed-width ICD record in {member_name}: {text[:100]!r}")
    return columns, values


def inspect_fixed_width_reference(
    open_handle: Callable[[], Any],
    label: str,
    source_id: str,
    dataset: dict[str, Any],
    content_bytes: int,
) -> dict[str, Any]:
    """Inspect the published CMS FY2023 ICD fixed-width text without extraction."""
    columns: list[str] | None = None
    rows = 0
    missing: dict[str, int] = defaultdict(int)
    duplicate_count = 0
    seen: set[tuple[str, ...]] = set()
    with open_handle() as handle:
        for raw in handle:
            line = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
            parsed = fixed_width_fields(label.split("!")[-1], line)
            if parsed is None:
                continue
            names, values = parsed
            if columns is None:
                columns = names
            elif columns != names:
                raise ValueError(f"Inconsistent fixed-width schema in {label}")
            rows += 1
            record = tuple(values)
            duplicate_count += record in seen
            seen.add(record)
            for name, value in zip(names, values):
                missing[name] += not bool(value)
    columns = columns or []
    return {
        "source_id": source_id,
        "file_name": Path(label.split("!")[-1]).name,
        "archive_member": label.split("!", 1)[1] if "!" in label else None,
        "file_format": "fixed_width_text",
        "file_size_bytes": content_bytes,
        "row_count": rows,
        "column_count": len(columns),
        "column_names": columns,
        "column_dtypes": {column: "string" for column in columns},
        "missing_value_counts": dict(missing),
        "duplicate_record_count": duplicate_count,
        "potential_key_fields_unverified": [column for column in columns if column in {"code", "sequence"}],
        "monetary_fields": [],
        "currency": dataset.get("currency"),
        "diagnosis_procedure_or_modifier_fields": [column for column in columns if column == "code"],
        "fraud_label_fields": [],
        "fraud_label_scope": dataset.get("label_scope"),
        "synthetic_or_observed_origin": dataset.get("origin"),
        "known_limitations": dataset.get("limitations"),
        "inspection_method": "Source-defined fixed-width CMS ICD FY2023 text schema; read-only line scan",
        "inspection_status": "ok_fixed_width",
    }

def inspect_regular_file(path: Path, source_id: str, dataset: dict[str, Any]) -> dict[str, Any]:
    relative = path.relative_to(ROOT).as_posix()
    record: dict[str, Any] = {
        "source_id": source_id,
        "dataset_name": dataset["name"],
        "original_source_url": dataset["source_url"],
        "license": dataset.get("license"),
        "dataset_version": dataset.get("version"),
        "file_name": path.name,
        "relative_path": relative,
        "file_format": path.suffix.lower().lstrip(".") or "unknown",
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    suffix = path.suffix.lower()
    if suffix in TABLE_EXTENSIONS and source_id != "D06":
        try:
            record.update(inspect_delimited(lambda: path.open("rb"), relative, source_id, dataset, path.stat().st_size))
        except Exception as exc:
            record.update({"row_count": None, "column_count": None, "inspection_status": "parse_error", "inspection_error": str(exc)})
    elif suffix == ".zip":
        try:
            with zipfile.ZipFile(path) as archive:
                members = [member for member in archive.infolist() if not member.is_dir()]
                record["archive_members"] = []
                for member in members:
                    digest = sha256_stream(lambda name=member.filename: archive.open(name))
                    record["archive_members"].append({
                        "file_name": member.filename,
                        "file_size_bytes": member.file_size,
                        "sha256": digest,
                    })
                record["row_count"] = None
                record["column_count"] = None
                record["inspection_status"] = "archive_listed"
        except Exception as exc:
            record.update({"inspection_status": "archive_error", "inspection_error": str(exc)})
    elif suffix == ".json":
        try:
            with path.open(encoding="utf-8") as handle:
                content = json.load(handle)
            record.update({
                "row_count": None,
                "column_count": len(content) if isinstance(content, (dict, list)) else None,
                "top_level_keys": list(content)[:100] if isinstance(content, dict) else None,
                "inspection_status": "json_parsed",
            })
        except Exception as exc:
            record.update({"inspection_status": "parse_error", "inspection_error": str(exc)})
    else:
        record.update({"row_count": None, "column_count": None, "inspection_status": "file_inventory_only"})
    record.setdefault("fraud_label_scope", dataset.get("label_scope"))
    record.setdefault("synthetic_or_observed_origin", dataset.get("origin"))
    record.setdefault("known_limitations", dataset.get("limitations"))
    return record


def inspect_archive_members(path: Path, source_id: str, dataset: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if path.suffix.lower() != ".zip" or source_id == "D06":
        return records
    try:
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if member.is_dir() or Path(member.filename).suffix.lower() not in TABLE_EXTENSIONS:
                    continue
                try:
                    def opener(name: str = member.filename):
                        return archive.open(name)
                    label = f"{path.name}!{member.filename}"
                    if source_id == "D05":
                        record = inspect_fixed_width_reference(
                            opener, label, source_id, dataset, member.file_size
                        )
                    else:
                        record = inspect_delimited(opener, label, source_id, dataset, member.file_size)
                    record["archive_path"] = path.relative_to(ROOT).as_posix()
                    record["sha256"] = sha256_stream(opener)
                    record["inspection_note"] = "Member read from original ZIP; archive was not extracted or changed."
                    records.append(record)
                except Exception as exc:
                    records.append({
                        "source_id": source_id,
                        "file_name": f"{path.name}!{member.filename}",
                        "file_size_bytes": member.file_size,
                        "row_count": None,
                        "column_count": None,
                        "inspection_status": "member_parse_error",
                        "inspection_error": str(exc),
                        "archive_path": path.relative_to(ROOT).as_posix(),
                    })
    except zipfile.BadZipFile:
        return records
    return records


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value for key, value in row.items()})


def main() -> int:
    config = load_config()
    generated = datetime.now(timezone.utc).isoformat()
    manifest_datasets: dict[str, Any] = {}
    registry_rows: list[dict[str, Any]] = []
    quality: dict[str, Any] = {"generated_at_utc": generated, "chunk_size": CHUNK_SIZE, "datasets": {}}

    for source_id, dataset in config["datasets"].items():
        source_dir = ROOT / dataset["destination"]
        files = sorted(path for path in source_dir.rglob("*") if path.is_file() and ".git" not in path.parts and path.name != ".DS_Store") if source_dir.exists() else []
        file_records: list[dict[str, Any]] = []
        for path in files:
            file_records.append(inspect_regular_file(path, source_id, dataset))
            file_records.extend(inspect_archive_members(path, source_id, dataset))

        actual_files = [str(path.relative_to(ROOT)) for path in files]
        tabular = [record for record in file_records if record.get("row_count") is not None]
        supported_statuses = {"ok", "ok_fixed_width", "archive_listed", "json_parsed", "file_inventory_only"}
        status = "source_repository_acquired_no_generated_dataset" if source_id == "D06" and files else "inspected" if files and all(r.get("inspection_status") in supported_statuses for r in file_records) else "no_local_files" if not files else "inspection_warning"
        manifest_datasets[source_id] = {
            "name": dataset["name"],
            "source_url": dataset["source_url"],
            "license": dataset.get("license"),
            "version": dataset.get("version"),
            "local_status": status,
            "acquisition_status": dataset.get("access_status", "acquired" if files else "not_acquired"),
            "acquisition_note": dataset.get("access_note"),
            "actual_local_file_count": len(files),
            "actual_local_files": actual_files,
            "file_records": file_records,
        }
        quality["datasets"][source_id] = {
            "name": dataset["name"],
            "local_status": status,
            "acquisition_status": dataset.get("access_status", "acquired" if files else "not_acquired"),
            "acquisition_note": dataset.get("access_note"),
            "file_count": len(files),
            "tabular_file_dimensions": {
                record["file_name"]: {"rows": record.get("row_count"), "columns": record.get("column_count")}
                for record in tabular
            },
            "files_with_missing_values": {
                record["file_name"]: record["missing_value_counts"]
                for record in tabular if any(record.get("missing_value_counts", {}).values())
            },
            "files_with_duplicate_records": {
                record["file_name"]: record["duplicate_record_count"]
                for record in tabular if record.get("duplicate_record_count", 0) > 0
            },
            "inspection_errors": [
                {"file_name": record.get("file_name"), "error": record.get("inspection_error")}
                for record in file_records if record.get("inspection_error")
            ],
        }
        registry_rows.append({
            "source_id": source_id,
            "dataset_name": dataset["name"],
            "source_url": dataset["source_url"],
            "license": dataset.get("license"),
            "dataset_version": dataset.get("version"),
            "origin": dataset.get("origin"),
            "local_status": status,
            "acquisition_status": dataset.get("access_status", "acquired" if files else "not_acquired"),
            "acquisition_note": dataset.get("access_note"),
            "actual_file_count": len(files),
            "actual_files": actual_files,
            "actual_rows_by_file": {
                record["file_name"]: record.get("row_count") for record in tabular
            },
            "label_scope": dataset.get("label_scope"),
            "currency": dataset.get("currency"),
            "limitations": dataset.get("limitations"),
        })

    manifest = {
        "generated_at_utc": generated,
        "inspection_scope": "All local files under configured D01-D08 raw destinations; originals opened read-only.",
        "datasets": manifest_datasets,
    }
    metadata_dir = ROOT / "data" / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "file_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(
        metadata_dir / "dataset_registry.csv",
        registry_rows,
        ["source_id", "dataset_name", "source_url", "license", "dataset_version", "origin", "local_status", "acquisition_status", "acquisition_note", "actual_file_count", "actual_files", "actual_rows_by_file", "label_scope", "currency", "limitations"],
    )
    quality_path = ROOT / "reports" / "phase1" / "data_quality_report.json"
    quality_path.parent.mkdir(parents=True, exist_ok=True)
    quality_path.write_text(json.dumps(quality, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for source_id, entry in manifest_datasets.items():
        print(f"{source_id}: {entry['local_status']} — {entry['actual_local_file_count']} local file(s)")
        for record in entry["file_records"]:
            if record.get("row_count") is not None:
                print(f"  {record['file_name']}: {record['row_count']:,} rows x {record['column_count']} columns; duplicates={record.get('duplicate_record_count', 'n/a')}")
    print(f"Wrote {metadata_dir / 'dataset_registry.csv'}")
    print(f"Wrote {metadata_dir / 'file_manifest.json'}")
    print(f"Wrote {quality_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
