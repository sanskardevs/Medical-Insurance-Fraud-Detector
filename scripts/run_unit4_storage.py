"""Run academic Memmap/HDF5 storage and bounded synthetic benchmark profiles."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from payer_audit.graph import provider_feature_records
from payer_audit.storage import (
    ALLOWED_BENCHMARK_LINES,
    CLAIM_HEADER_DTYPE,
    CLAIM_LINE_DTYPE,
    DATE_ORIGIN,
    available_memory_bytes,
    benchmark_namespace,
    benchmark_records,
    build_academic_identifier_maps,
    chunked_aggregate,
    dictionary_payload,
    dtype_metadata,
    encode_claim_headers,
    expected_benchmark_bytes,
    identifier_values,
    iter_chunks,
    peak_rss_bytes,
    records_from_frame,
    storage_resource_snapshot,
    stream_parquet_to_memmap,
    validate_benchmark_memmap,
    write_academic_hdf5,
    write_benchmark_hdf5,
    write_json,
)
from payer_audit.visualization import plot_storage_size_comparison, plot_storage_summary


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/phase6"
PROFILES = ("pilot", "main", "external_validation")


def _academic_record(profile: str, chunk_size: int) -> dict[str, Any]:
    source_root = ROOT / "data/synthetic" / profile
    lines_path = source_root / "claim_lines.parquet"
    claims_path = source_root / "claims.parquet"
    providers = pd.read_parquet(source_root / "providers.parquet")
    beneficiaries = pd.read_parquet(source_root / "beneficiaries.parquet")
    claims = pd.read_parquet(claims_path)
    line_file = pq.ParquetFile(lines_path)
    code_values = pq.read_table(source_root / "procedure_catalog.parquet").to_pandas()
    code_column = "cpt_code" if "cpt_code" in code_values.columns else "procedure_code"
    if code_column not in code_values.columns:
        raise ValueError("Procedure catalog has no reversible code column")
    maps = build_academic_identifier_maps(providers, beneficiaries, claims, code_values[code_column].dropna())
    line_count = int(line_file.metadata.num_rows)
    line_memmap_path = ROOT / "data/storage/unit4/academic" / profile / "claim_lines.memmap"
    profile_root = line_memmap_path.parent
    profile_root.mkdir(parents=True, exist_ok=True)

    source_summary = stream_parquet_to_memmap(lines_path, line_memmap_path, maps, line_count, chunk_size)
    inverse = {kind: identifier_values(mapping) for kind, mapping in maps.items()}
    provider_aggregates = pd.DataFrame({
        "provider_id": inverse["provider"],
        "claim_line_count": source_summary["provider_claim_line_counts"],
        "total_billed_cents": source_summary["provider_total_billed_cents"],
    })
    provider_aggregates.to_csv(profile_root / "provider_aggregates.csv", index=False)
    procedure_aggregates = pd.DataFrame({
        "procedure_code": inverse["code"],
        "claim_line_count": source_summary["procedure_claim_line_counts"],
        "total_billed_cents": source_summary["procedure_total_billed_cents"],
    })
    procedure_aggregates.to_csv(profile_root / "procedure_aggregates.csv", index=False)
    write_json(profile_root / "identifier_dictionaries.json", dictionary_payload(maps))

    settings = sorted(claims["setting"].dropna().astype(str).unique().tolist())
    currencies = sorted(claims["currency"].dropna().astype(str).unique().tolist())
    setting_map = {value: index for index, value in enumerate(settings)}
    currency_map = {value: index for index, value in enumerate(currencies)}
    header_records = encode_claim_headers(claims, maps, setting_map, currency_map)

    graph_root = ROOT / "data/processed/unit4/graph" / profile
    full_graph_path = graph_root / "full_period_csr.npz"
    hist_graph_path = graph_root / "historical_train_only_csr.npz"
    full_features_path = ROOT / "data/processed/unit4/provider_features" / f"{profile}_full_period.parquet"
    if not all(path.is_file() for path in (full_graph_path, hist_graph_path, full_features_path)):
        raise FileNotFoundError("Run scripts/run_unit4_graph.py for this profile before creating its HDF5 archive")
    full_features = pd.read_parquet(full_features_path)
    graph_arrays: dict[str, np.ndarray] = {}
    for label, graph_path in (("full_period", full_graph_path), ("historical_train_only", hist_graph_path)):
        with np.load(graph_path, allow_pickle=False) as archive:
            for name in ("indptr", "indices", "edge_weights", "node_types", "component_labels", "component_sizes"):
                graph_arrays[f"{label}_{name}"] = archive[name]
            graph_arrays[f"{label}_unique_edges"] = np.asarray([len(archive["indices"]) // 2], dtype=np.int64)

    hdf5_path = profile_root / "payer_audit.h5"
    metadata = {
        "profile": profile,
        "source": "SYNTH",
        "dataset_origin": "Existing Track C synthetic profile; fictional DEMO procedure codes; submitted USD line charges.",
        "profile_kind": "academic_data",
        "schema_version": "unit4-1.0",
        "record_count": line_count,
        "claim_header_count": len(claims),
        "data_not_regenerated": True,
        "model_labels_or_hidden_truth_included": False,
    }
    hdf5_summary = write_academic_hdf5(
        hdf5_path,
        line_memmap_path,
        line_count,
        source_summary,
        header_records,
        maps,
        setting_map,
        currency_map,
        full_features,
        graph_arrays,
        metadata,
        chunk_size,
    )
    result = {
        "profile": profile,
        "source": "SYNTH",
        "storage_type": "academic_data",
        "claim_lines": {
            "input_file": str(lines_path.relative_to(ROOT)),
            "record_count": line_count,
            "dtype": dtype_metadata(),
            "memmap": source_summary,
        },
        "claim_headers": {
            "record_count": len(header_records),
        "dtype_descr": CLAIM_HEADER_DTYPE.descr,
            "itemsize": int(header_records.dtype.itemsize),
            "source": str(claims_path.relative_to(ROOT)),
        },
        "identifier_maps": {
            "namespaces": {kind: len(mapping) for kind, mapping in maps.items()},
            "roundtrip_tested": True,
            "encoding": "dense sorted indices with string values stored in JSON and HDF5",
            "date_origin": str(DATE_ORIGIN),
            "setting_values": settings,
            "currency_values": currencies,
        },
        "hdf5": hdf5_summary,
        "peak_process_rss_bytes": peak_rss_bytes(),
        "metadata_written_after_roundtrip_validation": True,
    }
    write_json(profile_root / "storage_summary.json", result)
    _update_reports(academic={profile: result})
    return result


def _benchmark_report_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    count = int(summary["record_count"])
    hdf5 = summary.get("hdf5", {})
    common = {
        "profile": f"benchmark_{count}",
        "workload_type": "benchmark",
        "record_count": count,
        "chunk_size": summary["chunk_size"],
        "raw_file_bytes": summary["memmap"]["actual_bytes"],
        "hdf5_file_bytes": hdf5.get("actual_bytes"),
        "peak_rss_bytes": summary["peak_rss_bytes"],
        "compression_ratio_raw_to_hdf5": summary.get("compression_ratio_raw_to_hdf5"),
    }
    rows = [
        {**common, "storage_format": "memmap", "operation": "memmap_write", "seconds": summary["memmap"]["generation_seconds"], "file_bytes": summary["memmap"]["actual_bytes"]},
        {**common, "storage_format": "memmap", "operation": "memmap_sequential_read", "seconds": summary["memmap"]["sequential_read_seconds"], "file_bytes": summary["memmap"]["actual_bytes"]},
        {**common, "storage_format": "memmap", "operation": "memmap_chunked_aggregation", "seconds": summary["memmap"]["validation"]["aggregation_seconds"], "file_bytes": summary["memmap"]["actual_bytes"]},
    ]
    if hdf5.get("status", "complete") == "complete" and hdf5.get("actual_bytes") is not None:
        rows.extend([
            {**common, "storage_format": "hdf5", "operation": "hdf5_write", "seconds": hdf5["write_seconds"], "file_bytes": hdf5["actual_bytes"]},
            {**common, "storage_format": "hdf5", "operation": "hdf5_sequential_read", "seconds": hdf5["read_seconds"], "file_bytes": hdf5["actual_bytes"]},
        ])
    return rows


def _aggregate_benchmark_files(root: Path, aggregate: dict[str, Any], count: int) -> None:
    values = aggregate["aggregates"]
    config = benchmark_namespace(count)
    providers = pd.DataFrame({
        "provider_id": [f"BENCH-{count}-P{index:08d}" for index in range(config["provider_count"])],
        "claim_line_count": values["provider_claim_line_counts"],
        "total_billed_cents": values["provider_total_billed_cents"],
    })
    procedures = pd.DataFrame({
        "procedure_code": [f"DEMO-{index:03d}" for index in range(config["procedure_count"])],
        "claim_line_count": values["procedure_claim_line_counts"],
        "total_billed_cents": values["procedure_total_billed_cents"],
    })
    providers.to_csv(root / "provider_aggregates.csv", index=False)
    procedures.to_csv(root / "procedure_aggregates.csv", index=False)


def _run_benchmark(record_count: int, chunk_size: int, confirm_large: bool, approval_record: Path | None) -> dict[str, Any]:
    if record_count not in ALLOWED_BENCHMARK_LINES:
        raise ValueError(f"Benchmark count must be one of {ALLOWED_BENCHMARK_LINES}")
    if chunk_size < 1 or chunk_size > 500_000:
        raise ValueError("Chunk size must be between 1 and 500,000 records")
    if record_count == 40_000_000:
        if not confirm_large:
            raise PermissionError("40M local execution requires --confirm-large-workload.")
        if approval_record is None or not approval_record.is_file() or approval_record.stat().st_size == 0:
            raise PermissionError("40M execution also requires a nonempty instructor acceptance record via --approval-record.")
    expected_bytes = expected_benchmark_bytes(record_count)
    minimum_free = expected_bytes + max(512 * 1024 * 1024, expected_bytes // 2)
    free_before = shutil.disk_usage(ROOT).free
    if free_before < minimum_free:
        raise OSError(f"Insufficient free disk: {free_before} bytes available, {minimum_free} required for a safe run")
    available_memory = available_memory_bytes()
    if record_count == 40_000_000 and available_memory is not None and available_memory < 1024 * 1024 * 1024:
        raise OSError(f"Insufficient available RAM estimate for the 40M run: {available_memory} bytes available; 1 GiB is required")
    final_root = ROOT / "data/storage/unit4/benchmarks" / f"lines_{record_count}"
    complete_path = final_root / "benchmark_metadata.json"
    hdf5_required = record_count != 40_000_000
    if complete_path.is_file():
        existing = json.loads(complete_path.read_text(encoding="utf-8"))
        memmap_path = final_root / "claim_lines.memmap"
        hdf5_path = final_root / "claim_lines.h5"
        hdf5_available = hdf5_path.is_file()
        if existing.get("status") == "complete" and existing.get("record_count") == record_count and memmap_path.is_file() and (hdf5_available or not hdf5_required) and memmap_path.stat().st_size == expected_bytes:
            check = validate_benchmark_memmap(memmap_path, record_count, chunk_size)
            records = np.memmap(memmap_path, dtype=CLAIM_LINE_DTYPE, mode="r", shape=(record_count,))
            hdf5_samples_match = not hdf5_required
            if hdf5_available:
                with h5py.File(hdf5_path, "r") as handle:
                    dataset = handle["lines/records"]
                    indices = sorted({0, record_count // 2, record_count - 1})
                    hdf5_samples_match = dataset.shape == (record_count,) and dataset.dtype == CLAIM_LINE_DTYPE and all(
                        np.array_equal(dataset[idx:idx + 1], records[idx:idx + 1]) for idx in indices
                    )
            del records
            if check["record_count_matches"] and check["deterministic_samples_match"] and hdf5_samples_match:
                existing["reused_existing_verified_run"] = True
                return existing
        raise FileExistsError(f"Existing benchmark output is not a complete verified run: {final_root}")
    if final_root.exists():
        raise FileExistsError(f"Benchmark output directory already exists without a valid completion record: {final_root}")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    incomplete_root = ROOT / "data/storage/unit4/benchmarks/incomplete" / f"lines_{record_count}_{run_id}"
    incomplete_root.mkdir(parents=True, exist_ok=False)
    write_json(incomplete_root / "run_status.json", {
        "status": "incomplete_until_every_chunk_and_roundtrip_are_validated",
        "record_count_requested": record_count,
        "expected_raw_memmap_bytes": expected_bytes,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    resource_before = storage_resource_snapshot(ROOT)
    memmap_path = incomplete_root / "claim_lines.memmap"
    memmap_start = time.perf_counter()
    records = np.memmap(memmap_path, dtype=CLAIM_LINE_DTYPE, mode="w+", shape=(record_count,))
    config = benchmark_namespace(record_count)
    for start in range(0, record_count, chunk_size):
        stop = min(start + chunk_size, record_count)
        records[start:stop] = benchmark_records(start, stop, config)
    records.flush()
    del records
    with memmap_path.open("rb") as handle:
        os.fsync(handle.fileno())
    generation_seconds = time.perf_counter() - memmap_start
    if memmap_path.stat().st_size != expected_bytes:
        raise AssertionError("Benchmark Memmap does not have count × dtype.itemsize bytes")

    validation = validate_benchmark_memmap(memmap_path, record_count, chunk_size)
    readonly = np.memmap(memmap_path, dtype=CLAIM_LINE_DTYPE, mode="r", shape=(record_count,))
    read_start = time.perf_counter()
    read_rows = 0
    read_checksum = 0
    for _, chunk in iter_chunks(readonly, chunk_size):
        read_rows += len(chunk)
        read_checksum += int(np.sum(chunk["claim"], dtype=np.int64))
    sequential_read_seconds = time.perf_counter() - read_start
    expected_checksum = record_count * (record_count - 1) // 2
    if read_rows != record_count or read_checksum != expected_checksum:
        raise AssertionError("Sequential Memmap read validation failed")
    if hdf5_required:
        hdf5_summary = write_benchmark_hdf5(
            incomplete_root / "claim_lines.h5", readonly, record_count, chunk_size,
            {**config, "benchmark_only": True, "model_input": False, "fraud_labels": False},
        )
    else:
        hdf5_summary = {
            "status": "skipped_by_design",
            "reason": "The approval-gated 40M profile does not create an additional full-size HDF5 copy; the required full-scale benchmark is the verified Memmap workload.",
        }
    del readonly
    _aggregate_benchmark_files(incomplete_root, validation, record_count)
    if hdf5_required:
        hdf5_summary["roundtrip_total_billed_cents_matches_memmap"] = (
            hdf5_summary["roundtrip_total_billed_cents"] == validation["aggregates"]["total_billed_cents"]
        )
        if not hdf5_summary["roundtrip_equal"] or not hdf5_summary["roundtrip_total_billed_cents_matches_memmap"]:
            raise AssertionError("Benchmark HDF5 round trip failed")
    resource_after = storage_resource_snapshot(ROOT)
    compression_ratio = expected_bytes / hdf5_summary["actual_bytes"] if hdf5_required else None
    if hdf5_required:
        hdf5_summary["compression_ratio_raw_to_hdf5"] = compression_ratio
    run_summary = {
        "status": "complete",
        "workload_type": "deterministic_synthetic_benchmark_only",
        "record_count": record_count,
        "claim_line_dtype": dtype_metadata(),
        "chunk_size": chunk_size,
        "memmap": {
            "path": f"data/storage/unit4/benchmarks/lines_{record_count}/claim_lines.memmap",
            "actual_bytes": memmap_path.stat().st_size,
            "allocated_bytes": int(getattr(memmap_path.stat(), "st_blocks", 0) * 512),
            "expected_bytes": expected_bytes,
            "generation_seconds": generation_seconds,
            "sequential_read_seconds": sequential_read_seconds,
            "sequential_read_verified": True,
            "claim_index_checksum": read_checksum,
            "validation": validation,
        },
        "hdf5": hdf5_summary,
        "compression_ratio_raw_to_hdf5": compression_ratio,
        "aggregate_totals": {
            name: value for name, value in validation["aggregates"].items()
            if not name.endswith("counts") and not name.endswith("billed_cents")
        },
        "peak_rss_bytes": resource_after["process_peak_rss_bytes"],
        "resource_before": resource_before,
        "resource_after": resource_after,
        "approval": {
            "required_for_40m": record_count == 40_000_000,
            "local_confirmation_flag_present": confirm_large if record_count == 40_000_000 else False,
            "instructor_acceptance_record": str(approval_record) if record_count == 40_000_000 and approval_record else None,
            "record_sha256": _sha256(approval_record) if record_count == 40_000_000 and approval_record else None,
            "instructor_approval_independently_verified": False,
        },
        "model_training_input": False,
        "is_real_or_adjudicated_claim_data": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _aggregate_benchmark_files(incomplete_root, validation, record_count)
    write_json(incomplete_root / "benchmark_metadata.json", run_summary)
    final_root.parent.mkdir(parents=True, exist_ok=True)
    (incomplete_root / "run_status.json").unlink(missing_ok=True)
    os.replace(incomplete_root, final_root)
    run_summary["memmap"]["path"] = str((final_root / "claim_lines.memmap").relative_to(ROOT))
    write_json(final_root / "benchmark_metadata.json", run_summary)
    _update_reports(benchmarks={str(record_count): run_summary})
    return run_summary


def _sha256(path: Path | None) -> str | None:
    if path is None:
        return None
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _update_reports(academic: dict[str, Any] | None = None, benchmarks: dict[str, Any] | None = None) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "storage_roundtrip.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
        "academic_profiles": {}, "benchmarks": {},
        "full_scale_status": {
            "status": "PENDING_INSTRUCTOR_ACCEPTANCE",
            "reason": "No instructor acceptance record is present in the project or supplied with this phase request.",
            "explicit_command": "python scripts/run_unit4_storage.py --benchmark-lines 40000000 --confirm-large-workload --approval-record PATH_TO_INSTRUCTOR_ACCEPTANCE",
            "expected_raw_memmap_bytes": expected_benchmark_bytes(40_000_000),
            "executed": False,
        },
    }
    if academic:
        current["academic_profiles"].update(academic)
    if benchmarks:
        current["benchmarks"].update(benchmarks)
    all_rows: list[dict[str, Any]] = []
    for profile, result in current["academic_profiles"].items():
        raw = result["claim_lines"]["memmap"]
        h5 = result["hdf5"]
        common = {
            "profile": profile, "workload_type": "academic_data", "record_count": result["claim_lines"]["record_count"],
            "chunk_size": raw["chunk_size"], "raw_file_bytes": raw["actual_bytes"],
            "hdf5_file_bytes": h5["hdf5_bytes"], "peak_rss_bytes": result["peak_process_rss_bytes"],
            "compression_ratio_raw_to_hdf5": raw["actual_bytes"] / h5["hdf5_bytes"],
        }
        all_rows += [
            {**common, "storage_format": "memmap", "operation": "memmap_write", "seconds": raw["write_seconds"], "file_bytes": raw["actual_bytes"]},
            {**common, "storage_format": "memmap", "operation": "memmap_sequential_read", "seconds": raw["sequential_read_seconds"], "file_bytes": raw["actual_bytes"]},
            {**common, "storage_format": "memmap", "operation": "memmap_chunked_aggregation", "seconds": raw["chunked_aggregation_seconds"], "file_bytes": raw["actual_bytes"]},
            {**common, "storage_format": "hdf5", "operation": "hdf5_write", "seconds": h5["write_seconds"], "file_bytes": h5["hdf5_bytes"]},
            {**common, "storage_format": "hdf5", "operation": "hdf5_sequential_read", "seconds": h5["read_seconds"], "file_bytes": h5["hdf5_bytes"]},
        ]
    for count, result in current["benchmarks"].items():
        all_rows.extend(_benchmark_report_rows(result))
    write_json(path, current)
    columns = ["profile", "workload_type", "record_count", "chunk_size", "storage_format", "operation", "seconds", "file_bytes", "raw_file_bytes", "hdf5_file_bytes", "peak_rss_bytes", "compression_ratio_raw_to_hdf5"]
    pd.DataFrame(all_rows, columns=columns).to_csv(REPORTS / "storage_benchmark.csv", index=False)
    plot_storage_summary(pd.DataFrame(all_rows, columns=columns), REPORTS / "figures/storage_memmap_hdf5_comparison.png")
    plot_storage_size_comparison(pd.DataFrame(all_rows, columns=columns), REPORTS / "figures/storage_memmap_hdf5_sizes.png")
    memory = {
        "measurement": "resource.getrusage(RUSAGE_SELF).ru_maxrss; on macOS ru_maxrss is bytes and records process peak resident set size, not array allocation size",
        "disk_before_and_after_per_benchmark": {count: result.get("resource_before", {}) | {"after": result.get("resource_after", {})} for count, result in current["benchmarks"].items()},
        "academic_profile_peak_rss_bytes": {profile: result["peak_process_rss_bytes"] for profile, result in current["academic_profiles"].items()},
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(REPORTS / "memory_usage.json", memory)


def _parse_approval(path: str | None) -> Path | None:
    if path is None:
        return None
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else ROOT / candidate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, help="Convert one existing academic Track C profile into Memmap and HDF5.")
    parser.add_argument("--benchmark-lines", type=int, choices=ALLOWED_BENCHMARK_LINES, help="Generate a deterministic benchmark-only workload of exactly 10K, 1M or 40M records.")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--confirm-large-workload", action="store_true", help="Local execution confirmation for 40M only; does not establish instructor acceptance.")
    parser.add_argument("--approval-record", help="Path to the instructor's documented acceptance of the 40M synthetic benchmark.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.profile is None and args.benchmark_lines is None:
        raise SystemExit("Provide --profile and/or --benchmark-lines")
    results: dict[str, Any] = {}
    if args.profile:
        results["academic"] = _academic_record(args.profile, args.chunk_size)
    if args.benchmark_lines is not None:
        approval = _parse_approval(args.approval_record)
        results["benchmark"] = _run_benchmark(args.benchmark_lines, args.chunk_size, args.confirm_large_workload, approval)
    print(json.dumps(results, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
