"""Out-of-core structured storage for synthetic medical claim-line workloads."""

from __future__ import annotations

import json
import os
import resource
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


CLAIM_LINE_DTYPE = np.dtype([
    ("claim", "<i8"),
    ("provider", "<i4"),
    ("patient", "<i4"),
    ("code", "<i4"),
    ("day", "<i4"),
    ("billed_cents", "<i8"),
    ("units", "<i4"),
    ("flags", "<u4"),
])

CLAIM_HEADER_DTYPE = np.dtype([
    ("claim", "<i8"),
    ("provider", "<i4"),
    ("patient", "<i4"),
    ("start_day", "<i4"),
    ("end_day", "<i4"),
    ("billed_cents", "<i8"),
    ("setting", "<u2"),
    ("currency", "<u2"),
    ("flags", "<u4"),
])

DATE_ORIGIN = np.datetime64("1970-01-01", "D")
MISSING_DAY = np.iinfo(np.int32).min
FLAG_CLAIM_MISSING = 1 << 0
FLAG_PROVIDER_MISSING = 1 << 1
FLAG_PATIENT_MISSING = 1 << 2
FLAG_CODE_MISSING = 1 << 3
FLAG_DAY_MISSING = 1 << 4
FLAG_AMOUNT_MISSING = 1 << 5
FLAG_UNITS_MISSING = 1 << 6
ALLOWED_BENCHMARK_LINES = (10_000, 1_000_000, 40_000_000)

if CLAIM_LINE_DTYPE.itemsize != 40:
    raise RuntimeError(f"Claim-line storage contract must be 40 bytes, got {CLAIM_LINE_DTYPE.itemsize}")


def peak_rss_bytes() -> int:
    """Return process peak RSS; macOS reports bytes, Linux reports KiB."""
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def available_memory_bytes() -> int | None:
    """Estimate reclaimable RAM on macOS from vm_stat without extra packages."""
    if sys.platform == "darwin":
        try:
            text = subprocess.run(["vm_stat"], check=True, capture_output=True, text=True).stdout
            page_match = re.search(r"page size of (\d+) bytes", text)
            if not page_match:
                return None
            page_size = int(page_match.group(1))
            counts: dict[str, int] = {}
            for line in text.splitlines():
                match = re.match(r"([^:]+):\s*([\d.]+)", line)
                if match:
                    counts[match.group(1).strip()] = int(float(match.group(2).replace(".", "")))
            names = ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
            return sum(counts.get(name, 0) for name in names) * page_size
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page_size
        return max(0, total - peak_rss_bytes())
    except (ValueError, OSError):
        return None


def dtype_metadata(dtype: np.dtype = CLAIM_LINE_DTYPE) -> dict[str, Any]:
    return {
        "descr": [[name, np.dtype(kind).str] for name, kind in dtype.descr],
        "fields": {
            name: {
                "dtype": dtype.fields[name][0].str,
                "offset": int(dtype.fields[name][1]),
                "itemsize": int(dtype.fields[name][0].itemsize),
            }
            for name in dtype.names or ()
        },
        "itemsize": int(dtype.itemsize),
        "byteorder": "little-endian",
        "flags": {
            "claim_missing": FLAG_CLAIM_MISSING,
            "provider_missing": FLAG_PROVIDER_MISSING,
            "patient_missing": FLAG_PATIENT_MISSING,
            "procedure_missing": FLAG_CODE_MISSING,
            "day_missing": FLAG_DAY_MISSING,
            "billed_cents_missing": FLAG_AMOUNT_MISSING,
            "units_missing": FLAG_UNITS_MISSING,
            "hidden_labels_or_simulation_truth_encoded": False,
        },
        "missing_encodings": {
            "integer_identifiers": -1,
            "day": int(MISSING_DAY),
            "money_or_units": "zero value with the corresponding flags bit set",
        },
    }


def identifier_map(values: Any) -> dict[str, int]:
    normalized = sorted({str(value) for value in values if not pd.isna(value)})
    if len(normalized) > np.iinfo(np.int32).max:
        raise OverflowError("Identifier namespace exceeds the int32 structured field capacity")
    return {identifier: index for index, identifier in enumerate(normalized)}


def build_academic_identifier_maps(
    providers: pd.DataFrame,
    beneficiaries: pd.DataFrame,
    claims: pd.DataFrame,
    procedure_codes: Any,
) -> dict[str, dict[str, int]]:
    return {
        "claim": identifier_map(claims["claim_id"]),
        "provider": identifier_map(providers["provider_id"]),
        "patient": identifier_map(beneficiaries["patient_id"]),
        "code": identifier_map(procedure_codes),
    }


def identifier_values(mapping: dict[str, int]) -> list[str]:
    values = [""] * len(mapping)
    for name, index in mapping.items():
        values[index] = name
    if any(value == "" for value in values):
        raise ValueError("Identifier mapping is not a dense reversible index")
    return values


def dictionary_payload(maps: dict[str, dict[str, int]]) -> dict[str, Any]:
    return {
        "encoding": "integer index maps to the identifier at the same array position",
        "namespaces_are_source_and_profile_local": True,
        "maps": {kind: identifier_values(mapping) for kind, mapping in maps.items()},
    }


def _encode_identifiers(series: pd.Series, mapping: dict[str, int], flag: int, flags: np.ndarray, field: str) -> np.ndarray:
    values = series.astype("string")
    missing = values.isna().to_numpy()
    encoded = values.map(mapping)
    unmapped = (~missing) & encoded.isna().to_numpy()
    if unmapped.any():
        examples = values[unmapped].head(3).astype(str).tolist()
        raise ValueError(f"Unmapped {field} identifiers: {examples}")
    flags[missing] |= np.uint32(flag)
    return encoded.fillna(-1).to_numpy(dtype=np.int32)


def records_from_frame(
    frame: pd.DataFrame,
    maps: dict[str, dict[str, int]],
    date_origin: np.datetime64 = DATE_ORIGIN,
) -> np.ndarray:
    """Encode one bounded claim-line chunk into the exact 40-byte contract."""
    required = {"claim_id", "provider_id", "patient_id", "cpt_code", "service_date", "billed_cents", "units"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Claim-line input is missing columns: {missing_columns}")
    records = np.zeros(len(frame), dtype=CLAIM_LINE_DTYPE)
    flags = records["flags"]
    records["claim"] = _encode_identifiers(frame["claim_id"], maps["claim"], FLAG_CLAIM_MISSING, flags, "claim")
    records["provider"] = _encode_identifiers(frame["provider_id"], maps["provider"], FLAG_PROVIDER_MISSING, flags, "provider")
    records["patient"] = _encode_identifiers(frame["patient_id"], maps["patient"], FLAG_PATIENT_MISSING, flags, "patient")
    records["code"] = _encode_identifiers(frame["cpt_code"], maps["code"], FLAG_CODE_MISSING, flags, "procedure")

    dates = pd.to_datetime(frame["service_date"], errors="coerce")
    day_values = dates.to_numpy(dtype="datetime64[D]")
    day_missing = np.isnat(day_values)
    days = (day_values - date_origin).astype("timedelta64[D]").astype(np.int64)
    days[day_missing] = int(MISSING_DAY)
    valid_days = ~day_missing
    if valid_days.any() and (days[valid_days].min() < np.iinfo(np.int32).min + 1 or days[valid_days].max() > np.iinfo(np.int32).max):
        raise OverflowError("Service date is outside the int32 day-offset range")
    records["day"] = days.astype(np.int32)
    flags[day_missing] |= np.uint32(FLAG_DAY_MISSING)

    amount = pd.to_numeric(frame["billed_cents"], errors="coerce")
    amount_missing = amount.isna().to_numpy()
    amount_float = amount.fillna(0).to_numpy(dtype=np.float64)
    valid_amount = amount_float[~amount_missing]
    if np.any(~np.isfinite(valid_amount)) or np.any(valid_amount < 0) or np.any(valid_amount != np.floor(valid_amount)):
        raise ValueError("Billed amounts must be finite, nonnegative integer cents")
    if valid_amount.size and float(valid_amount.max()) > np.iinfo(np.int64).max:
        raise OverflowError("A billed amount exceeds int64 cents")
    records["billed_cents"] = amount_float.astype(np.int64)
    flags[amount_missing] |= np.uint32(FLAG_AMOUNT_MISSING)

    units = pd.to_numeric(frame["units"], errors="coerce")
    units_missing = units.isna().to_numpy()
    units_float = units.fillna(0).to_numpy(dtype=np.float64)
    valid_units = units_float[~units_missing]
    if np.any(~np.isfinite(valid_units)) or np.any(valid_units <= 0) or np.any(valid_units != np.floor(valid_units)):
        raise ValueError("Present service-unit values must be positive integers")
    if valid_units.size and float(valid_units.max()) > np.iinfo(np.int32).max:
        raise OverflowError("Service units exceed int32 capacity")
    records["units"] = units_float.astype(np.int32)
    flags[units_missing] |= np.uint32(FLAG_UNITS_MISSING)
    return records


def benchmark_namespace(record_count: int) -> dict[str, Any]:
    if record_count == 10_000:
        providers, patients = 500, 1_000
    elif record_count == 1_000_000:
        providers, patients = 5_000, 100_000
    elif record_count == 40_000_000:
        providers, patients = 50_000, 1_000_000
    else:
        raise ValueError(f"Unsupported benchmark line count: {record_count}")
    return {
        "record_count": record_count,
        "provider_count": providers,
        "patient_count": patients,
        "procedure_count": 60,
        "date_origin": "2024-01-01",
        "date_span_days": 1096,
        "seed": {10_000: 31415, 1_000_000: 31415, 40_000_000: 271828}[record_count],
        "identifier_namespaces": {
            "claim": "line_index; decode with BENCH-{record_count}-CLM{index:012d}",
            "provider": "provider_index; decode with BENCH-{record_count}-P{index:08d}",
            "patient": "patient_index; decode with BENCH-{record_count}-B{index:010d}",
            "procedure": "code_index; decode with DEMO-{index:03d}; fictional codes",
            "day": "integer days since 2024-01-01",
        },
    }


def benchmark_records(start: int, stop: int, config: dict[str, Any]) -> np.ndarray:
    if start < 0 or stop < start or stop > int(config["record_count"]):
        raise ValueError("Benchmark chunk bounds are invalid")
    line = np.arange(start, stop, dtype=np.int64)
    seed = int(config["seed"])
    result = np.zeros(len(line), dtype=CLAIM_LINE_DTYPE)
    result["claim"] = line
    result["provider"] = ((line * 48271 + line // 997 * 13 + seed * 13) % int(config["provider_count"])).astype(np.int32)
    result["patient"] = ((line * 69621 + line // 991 * 97 + seed * 97 + 19) % int(config["patient_count"])).astype(np.int32)
    result["code"] = ((line * 7 + line // 60 + seed) % int(config["procedure_count"])).astype(np.int32)
    result["day"] = ((line + seed) % int(config["date_span_days"])).astype(np.int32)
    result["billed_cents"] = (5_000 + (line * 97 + line // 60 * 53 + seed * 31) % 195_000).astype(np.int64)
    result["units"] = (1 + (line + seed) % 8).astype(np.int32)
    result["flags"] = 0
    return result


def iter_chunks(records: np.ndarray, chunk_size: int) -> Iterator[tuple[int, np.ndarray]]:
    for start in range(0, len(records), chunk_size):
        stop = min(start + chunk_size, len(records))
        yield start, records[start:stop]


def chunked_aggregate(records: np.ndarray, chunk_size: int, provider_count: int, procedure_count: int) -> dict[str, Any]:
    if len(records) * int(np.max(records["billed_cents"], initial=0)) > np.iinfo(np.int64).max:
        raise OverflowError("Conservative whole-file billed-cent bound exceeds int64")
    providers = np.zeros(provider_count, dtype=np.int64)
    provider_cents = np.zeros(provider_count, dtype=np.int64)
    procedures = np.zeros(procedure_count, dtype=np.int64)
    procedure_cents = np.zeros(procedure_count, dtype=np.int64)
    total_cents = 0
    total_units = 0
    minimum = None
    maximum = None
    observed = 0
    for _, chunk in iter_chunks(records, chunk_size):
        valid = (chunk["flags"] == 0) & (chunk["units"] > 0) & (chunk["billed_cents"] >= 0)
        if not valid.all():
            raise ValueError("Benchmark aggregation encountered missing or invalid rows")
        ids = chunk["provider"].astype(np.intp, copy=False)
        codes = chunk["code"].astype(np.intp, copy=False)
        np.add.at(providers, ids, 1)
        np.add.at(provider_cents, ids, chunk["billed_cents"])
        np.add.at(procedures, codes, 1)
        np.add.at(procedure_cents, codes, chunk["billed_cents"])
        subtotal = int(np.sum(chunk["billed_cents"], dtype=np.int64))
        total_cents += subtotal
        total_units += int(np.sum(chunk["units"], dtype=np.int64))
        chunk_min = int(np.min(chunk["billed_cents"], initial=np.iinfo(np.int64).max))
        chunk_max = int(np.max(chunk["billed_cents"], initial=0))
        minimum = chunk_min if minimum is None else min(minimum, chunk_min)
        maximum = chunk_max if maximum is None else max(maximum, chunk_max)
        observed += len(chunk)
    return {
        "record_count": observed,
        "total_billed_cents": total_cents,
        "total_service_units": total_units,
        "minimum_billed_cents": minimum,
        "maximum_billed_cents": maximum,
        "provider_claim_line_counts": providers.tolist(),
        "provider_total_billed_cents": provider_cents.tolist(),
        "procedure_claim_line_counts": procedures.tolist(),
        "procedure_total_billed_cents": procedure_cents.tolist(),
        "provider_summary_rows": int(np.count_nonzero(providers)),
        "procedure_summary_rows": int(np.count_nonzero(procedures)),
    }


def expected_benchmark_bytes(record_count: int) -> int:
    return int(record_count) * int(CLAIM_LINE_DTYPE.itemsize)


def validate_benchmark_memmap(path: Path, record_count: int, chunk_size: int) -> dict[str, Any]:
    expected_bytes = expected_benchmark_bytes(record_count)
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise AssertionError(f"Memmap byte length mismatch: expected {expected_bytes}, got {actual_bytes}")
    records = np.memmap(path, dtype=CLAIM_LINE_DTYPE, mode="r", shape=(record_count,))
    config = benchmark_namespace(record_count)
    for start, chunk in iter_chunks(records, chunk_size):
        if not np.array_equal(chunk, benchmark_records(start, start + len(chunk), config)):
            raise AssertionError(f"Benchmark records differ from the deterministic generator at rows {start}:{start + len(chunk)}")
        if (
            np.any(chunk["provider"] < 0) or np.any(chunk["provider"] >= config["provider_count"])
            or np.any(chunk["patient"] < 0) or np.any(chunk["patient"] >= config["patient_count"])
            or np.any(chunk["code"] < 0) or np.any(chunk["code"] >= config["procedure_count"])
            or np.any(chunk["day"] < 0) or np.any(chunk["day"] >= config["date_span_days"])
            or np.any(chunk["units"] <= 0) or np.any(chunk["billed_cents"] < 0)
            or np.any(chunk["flags"] != 0)
        ):
            raise AssertionError(f"Benchmark chunk contains an invalid encoded field at rows {start}:{start + len(chunk)}")
    sample_indices = sorted({0, record_count // 2, record_count - 1})
    sample_ok = True
    for index in sample_indices:
        sample_ok &= bool(np.array_equal(records[index:index + 1], benchmark_records(index, index + 1, config)))
    if not sample_ok:
        raise AssertionError("Deterministic identifier/value sample verification failed")
    aggregate_start = time.perf_counter()
    aggregates = chunked_aggregate(records, chunk_size, config["provider_count"], config["procedure_count"])
    aggregate_seconds = time.perf_counter() - aggregate_start
    if aggregates["record_count"] != record_count:
        raise AssertionError("Chunked record count does not match requested workload")
    records.flush()
    del records
    return {
        "actual_bytes": actual_bytes,
        "expected_bytes": expected_bytes,
        "dtype_matches_contract": True,
        "record_count_matches": True,
        "deterministic_samples_match": bool(sample_ok),
        "sample_indices": sample_indices,
        "aggregation_seconds": aggregate_seconds,
        "aggregates": aggregates,
    }


def write_benchmark_hdf5(
    path: Path,
    records: np.ndarray,
    record_count: int,
    chunk_size: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset_chunk = max(1, min(chunk_size, record_count))
    write_start = time.perf_counter()
    with h5py.File(path, "w") as handle:
        handle.attrs["schema_version"] = "unit4-1.0"
        handle.attrs["benchmark_only"] = True
        handle.attrs["dataset_origin"] = "deterministic synthetic storage benchmark; not claims or labels"
        handle.attrs["record_count"] = record_count
        handle.attrs["dtype_json"] = json.dumps(dtype_metadata(), sort_keys=True)
        handle.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)
        dataset = handle.create_dataset(
            "/lines/records", shape=(record_count,), dtype=CLAIM_LINE_DTYPE,
            chunks=(dataset_chunk,), compression="gzip", compression_opts=4, shuffle=True,
        )
        for start, chunk in iter_chunks(records, chunk_size):
            dataset[start:start + len(chunk)] = chunk
    write_seconds = time.perf_counter() - write_start

    read_start = time.perf_counter()
    record_count_read = 0
    cents = 0
    with h5py.File(path, "r") as handle:
        dataset = handle["/lines/records"]
        if dataset.dtype != CLAIM_LINE_DTYPE or dataset.shape != (record_count,):
            raise AssertionError("HDF5 dataset schema or row count mismatch")
        for start in range(0, record_count, chunk_size):
            stop = min(start + chunk_size, record_count)
            chunk = dataset[start:stop]
            if not np.array_equal(chunk, records[start:stop]):
                raise AssertionError(f"HDF5 round-trip differs at rows {start}:{stop}")
            record_count_read += len(chunk)
            cents += int(np.sum(chunk["billed_cents"], dtype=np.int64))
        if not bool(handle.attrs.get("benchmark_only")):
            raise AssertionError("Benchmark-only HDF5 metadata flag failed round trip")
    read_seconds = time.perf_counter() - read_start
    return {
        "write_seconds": write_seconds,
        "read_seconds": read_seconds,
        "actual_bytes": path.stat().st_size,
        "record_count": record_count_read,
        "roundtrip_equal": record_count_read == record_count,
        "roundtrip_total_billed_cents": cents,
        "compression": "gzip level 4 with shuffle filter",
        "chunk_records": dataset_chunk,
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def stream_parquet_to_memmap(
    parquet_path: Path,
    memmap_path: Path,
    maps: dict[str, dict[str, int]],
    row_count: int,
    chunk_size: int,
) -> dict[str, Any]:
    parquet = pq.ParquetFile(parquet_path)
    if parquet.metadata.num_rows != row_count:
        raise AssertionError("Parquet row count changed between inspection and storage")
    memmap_path.parent.mkdir(parents=True, exist_ok=True)
    write_start = time.perf_counter()
    records = np.memmap(memmap_path, dtype=CLAIM_LINE_DTYPE, mode="w+", shape=(row_count,))
    offset = 0
    samples: dict[int, np.void] = {}
    wanted = {0, row_count // 2, row_count - 1}
    for batch in parquet.iter_batches(batch_size=chunk_size):
        frame = batch.to_pandas()
        chunk = records_from_frame(frame, maps)
        records[offset:offset + len(chunk)] = chunk
        for local_idx in wanted:
            if offset <= local_idx < offset + len(chunk):
                samples[local_idx] = chunk[local_idx - offset].copy()
        offset += len(chunk)
    if offset != row_count:
        raise AssertionError(f"Chunked writer emitted {offset} rows, expected {row_count}")
    records.flush()
    del records
    with memmap_path.open("rb") as handle:
        os.fsync(handle.fileno())
    write_seconds = time.perf_counter() - write_start
    expected_bytes = row_count * CLAIM_LINE_DTYPE.itemsize
    if memmap_path.stat().st_size != expected_bytes:
        raise AssertionError("Academic Memmap byte length does not match dtype × record count")

    reopened = np.memmap(memmap_path, dtype=CLAIM_LINE_DTYPE, mode="r", shape=(row_count,))
    sample_ok = all(np.array_equal(reopened[idx:idx + 1], np.asarray([record], dtype=CLAIM_LINE_DTYPE)) for idx, record in samples.items())
    if not sample_ok or len(samples) != len(wanted):
        raise AssertionError("Academic Memmap deterministic sample round-trip failed")
    read_start = time.perf_counter()
    checksum_cents = 0
    read_rows = 0
    for _, chunk in iter_chunks(reopened, chunk_size):
        checksum_cents += int(np.sum(chunk["billed_cents"], dtype=np.int64))
        read_rows += len(chunk)
    read_seconds = time.perf_counter() - read_start
    aggregate_start = time.perf_counter()
    provider_lines = np.zeros(len(maps["provider"]), dtype=np.int64)
    provider_cents = np.zeros(len(maps["provider"]), dtype=np.int64)
    procedure_lines = np.zeros(len(maps["code"]), dtype=np.int64)
    procedure_cents = np.zeros(len(maps["code"]), dtype=np.int64)
    aggregate_cents = 0
    aggregate_units = 0
    min_cents: int | None = None
    max_cents: int | None = None
    for _, chunk in iter_chunks(reopened, chunk_size):
        if np.any(chunk["flags"] != 0) or np.any(chunk["units"] <= 0):
            raise AssertionError("Academic Track C line contains a missing/invalid value under the encoded contract")
        np.add.at(provider_lines, chunk["provider"], 1)
        np.add.at(provider_cents, chunk["provider"], chunk["billed_cents"])
        np.add.at(procedure_lines, chunk["code"], 1)
        np.add.at(procedure_cents, chunk["code"], chunk["billed_cents"])
        aggregate_cents += int(np.sum(chunk["billed_cents"], dtype=np.int64))
        aggregate_units += int(np.sum(chunk["units"], dtype=np.int64))
        cmin, cmax = int(chunk["billed_cents"].min()), int(chunk["billed_cents"].max())
        min_cents = cmin if min_cents is None else min(min_cents, cmin)
        max_cents = cmax if max_cents is None else max(max_cents, cmax)
    aggregate_seconds = time.perf_counter() - aggregate_start
    del reopened
    if checksum_cents != aggregate_cents or read_rows != row_count:
        raise AssertionError("Chunked read and aggregation totals disagree")
    return {
        "record_count": row_count,
        "dtype_itemsize": CLAIM_LINE_DTYPE.itemsize,
        "expected_bytes": expected_bytes,
        "actual_bytes": memmap_path.stat().st_size,
        "write_seconds": write_seconds,
        "sequential_read_seconds": read_seconds,
        "chunked_aggregation_seconds": aggregate_seconds,
        "chunk_size": chunk_size,
        "first_middle_last_samples_match": bool(sample_ok),
        "sample_indices": sorted(samples),
        "total_billed_cents": aggregate_cents,
        "total_service_units": aggregate_units,
        "minimum_billed_cents": min_cents,
        "maximum_billed_cents": max_cents,
        "provider_claim_line_counts": provider_lines.tolist(),
        "provider_total_billed_cents": provider_cents.tolist(),
        "procedure_claim_line_counts": procedure_lines.tolist(),
        "procedure_total_billed_cents": procedure_cents.tolist(),
        "provider_summary_rows": int(np.count_nonzero(provider_lines)),
        "procedure_summary_rows": int(np.count_nonzero(procedure_lines)),
    }


def encode_claim_headers(
    claims: pd.DataFrame,
    maps: dict[str, dict[str, int]],
    setting_map: dict[str, int],
    currency_map: dict[str, int],
) -> np.ndarray:
    required = {"claim_id", "provider_id", "patient_id", "claim_start_date", "claim_end_date", "billed_cents", "setting", "currency"}
    missing = sorted(required - set(claims.columns))
    if missing:
        raise ValueError(f"Claim header input is missing columns: {missing}")
    output = np.zeros(len(claims), dtype=CLAIM_HEADER_DTYPE)
    output["claim"] = claims["claim_id"].astype("string").map(maps["claim"]).to_numpy(dtype=np.int64)
    output["provider"] = claims["provider_id"].astype("string").map(maps["provider"]).to_numpy(dtype=np.int32)
    output["patient"] = claims["patient_id"].astype("string").map(maps["patient"]).to_numpy(dtype=np.int32)
    start = pd.to_datetime(claims["claim_start_date"], errors="coerce").to_numpy(dtype="datetime64[D]")
    end = pd.to_datetime(claims["claim_end_date"], errors="coerce").to_numpy(dtype="datetime64[D]")
    start_missing, end_missing = np.isnat(start), np.isnat(end)
    start_days = (start - DATE_ORIGIN).astype("timedelta64[D]").astype(np.int64)
    end_days = (end - DATE_ORIGIN).astype("timedelta64[D]").astype(np.int64)
    start_days[start_missing] = int(MISSING_DAY); end_days[end_missing] = int(MISSING_DAY)
    output["start_day"] = start_days.astype(np.int32)
    output["end_day"] = end_days.astype(np.int32)
    billed = pd.to_numeric(claims["billed_cents"], errors="coerce")
    billed_missing = billed.isna().to_numpy()
    output["billed_cents"] = billed.fillna(0).to_numpy(dtype=np.int64)
    setting = claims["setting"].astype("string").map(setting_map)
    currency = claims["currency"].astype("string").map(currency_map)
    if setting.isna().any() or currency.isna().any():
        raise ValueError("Claim header setting/currency namespace is incomplete")
    output["setting"] = setting.to_numpy(dtype=np.uint16)
    output["currency"] = currency.to_numpy(dtype=np.uint16)
    output["flags"][billed_missing] |= np.uint32(FLAG_AMOUNT_MISSING)
    output["flags"][start_missing | end_missing] |= np.uint32(FLAG_DAY_MISSING)
    return output


def write_academic_hdf5(
    path: Path,
    line_memmap_path: Path,
    line_count: int,
    line_summary: dict[str, Any],
    header_records: np.ndarray,
    identifier_maps: dict[str, dict[str, int]],
    setting_map: dict[str, int],
    currency_map: dict[str, int],
    provider_features: pd.DataFrame,
    graph_arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    chunk_size: int,
) -> dict[str, Any]:
    from .graph import provider_feature_records

    path.parent.mkdir(parents=True, exist_ok=True)
    line_memmap = np.memmap(line_memmap_path, dtype=CLAIM_LINE_DTYPE, mode="r", shape=(line_count,))
    h5_chunk = max(1, min(chunk_size, line_count))
    write_start = time.perf_counter()
    with h5py.File(path, "w") as handle:
        handle.attrs["schema_version"] = "unit4-1.0"
        handle.attrs["source"] = "SYNTH"
        handle.attrs["profile"] = metadata["profile"]
        handle.attrs["benchmark_only"] = False
        handle.attrs["currency"] = "USD"
        handle.attrs["date_origin"] = str(DATE_ORIGIN)
        handle.attrs["dtype_metadata_json"] = json.dumps(dtype_metadata(), sort_keys=True)
        handle.attrs["provenance_json"] = json.dumps(metadata, sort_keys=True, default=str)

        claims_group = handle.create_group("claims")
        claims_group.create_dataset("records", data=header_records, chunks=True, compression="gzip", compression_opts=4, shuffle=True)
        claims_group.attrs["record_count"] = len(header_records)

        lines_group = handle.create_group("lines")
        line_dataset = lines_group.create_dataset(
            "records", shape=(line_count,), dtype=CLAIM_LINE_DTYPE,
            chunks=(h5_chunk,), compression="gzip", compression_opts=4, shuffle=True,
        )
        for start, chunk in iter_chunks(line_memmap, chunk_size):
            line_dataset[start:start + len(chunk)] = chunk
        lines_group.attrs["record_count"] = line_count
        lines_group.attrs["dtype_itemsize"] = CLAIM_LINE_DTYPE.itemsize
        lines_group.attrs["chunk_records"] = h5_chunk

        feature_records, feature_provider_map = provider_feature_records(provider_features, identifier_maps["provider"])
        feature_group = handle.create_group("provider_features")
        feature_group.create_dataset("records", data=feature_records, chunks=True, compression="gzip", compression_opts=4, shuffle=True)
        feature_group.attrs["record_count"] = len(feature_records)

        graph_group = handle.create_group("graph")
        for name, values in graph_arrays.items():
            graph_group.create_dataset(name, data=values, chunks=True, compression="gzip", compression_opts=4, shuffle=True)

        metadata_group = handle.create_group("metadata")
        metadata_group.attrs["source"] = "SYNTH"
        metadata_group.attrs["profile"] = metadata["profile"]
        metadata_group.attrs["identifier_encoding"] = "sorted source/profile-local string identifiers mapped to dense reversible indices"
        metadata_group.attrs["simulation_truth_in_features"] = False
        metadata_group.attrs["record_counts_json"] = json.dumps({
            "claims": len(header_records), "lines": line_count, "provider_features": len(feature_records),
            "providers": len(identifier_maps["provider"]), "patients": len(identifier_maps["patient"]),
            "procedures": len(identifier_maps["code"]),
        }, sort_keys=True)
        id_group = metadata_group.create_group("identifier_maps")
        string_dtype = h5py.string_dtype(encoding="utf-8")
        maps_to_store = {**identifier_maps, "setting": setting_map, "currency": currency_map}
        for kind, mapping in maps_to_store.items():
            values = np.asarray(identifier_values(mapping), dtype=object)
            id_group.create_dataset(kind, data=values, dtype=string_dtype, compression="gzip", compression_opts=4)

    write_seconds = time.perf_counter() - write_start

    read_start = time.perf_counter()
    check_rows = 0
    read_cents = 0
    graph_roundtrip = True
    with h5py.File(path, "r") as handle:
        if set(handle.keys()) != {"claims", "lines", "provider_features", "graph", "metadata"}:
            raise AssertionError("HDF5 group hierarchy does not match the Unit IV contract")
        line_dataset = handle["lines/records"]
        if line_dataset.dtype != CLAIM_LINE_DTYPE or line_dataset.shape != (line_count,):
            raise AssertionError("Academic HDF5 line dtype or count mismatch")
        for start in range(0, line_count, chunk_size):
            stop = min(start + chunk_size, line_count)
            chunk = line_dataset[start:stop]
            if not np.array_equal(chunk, line_memmap[start:stop]):
                raise AssertionError(f"Academic HDF5 lines differ at rows {start}:{stop}")
            check_rows += len(chunk)
            read_cents += int(np.sum(chunk["billed_cents"], dtype=np.int64))
        if not np.array_equal(handle["claims/records"][:], header_records):
            raise AssertionError("Claim-header HDF5 round trip failed")
        if not np.array_equal(handle["provider_features/records"][:], feature_records):
            raise AssertionError("Provider-feature HDF5 round trip failed")
        for name, values in graph_arrays.items():
            if not np.array_equal(handle[f"graph/{name}"][:], values):
                graph_roundtrip = False
                raise AssertionError(f"Graph array HDF5 round trip failed for {name}")
        for kind, mapping in maps_to_store.items():
            restored = [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in handle[f"metadata/identifier_maps/{kind}"][:]]
            if restored != identifier_values(mapping):
                raise AssertionError(f"Identifier map round trip failed for {kind}")
        if handle.attrs["schema_version"] != "unit4-1.0" or handle["metadata"].attrs["simulation_truth_in_features"] != False:
            raise AssertionError("HDF5 provenance or truth-exclusion metadata mismatch")
    read_seconds = time.perf_counter() - read_start
    del line_memmap

    return {
        "path": str(path),
        "record_counts": {"claim_headers": len(header_records), "claim_lines": check_rows, "provider_features": len(feature_records)},
        "hdf5_bytes": path.stat().st_size,
        "uncompressed_line_memmap_bytes": int(line_summary["actual_bytes"]),
        "academic_hdf5_includes_claim_headers_provider_features_and_graph": True,
        "compression": "gzip level 4 with shuffle; chunked line, header, feature and graph datasets",
        "line_chunk_records": h5_chunk,
        "write_seconds": write_seconds,
        "read_seconds": read_seconds,
        "line_roundtrip_equal": check_rows == line_count and read_cents == int(line_summary["total_billed_cents"]),
        "header_roundtrip_equal": True,
        "provider_feature_roundtrip_equal": True,
        "graph_roundtrip_equal": graph_roundtrip,
        "identifier_roundtrip_equal": True,
        "metadata_roundtrip_equal": True,
        "provider_feature_identifier_map_count": len(feature_provider_map),
    }


def storage_resource_snapshot(path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    return {
        "disk_total_bytes": usage.total,
        "disk_used_bytes": usage.used,
        "disk_free_bytes": usage.free,
        "available_memory_estimate_bytes": available_memory_bytes(),
        "process_peak_rss_bytes": peak_rss_bytes(),
        "process_peak_rss_semantics": "resource.getrusage(RUSAGE_SELF).ru_maxrss; converted to bytes on macOS",
    }
