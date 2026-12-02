"""Explicitly authorized isolated runner for the existing Unit IV 40M primitives.

This wrapper intentionally lives with the task report. It does not alter shared
source or configuration files and writes no Phase 6 report outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from payer_audit.storage import (
    CLAIM_LINE_DTYPE,
    available_memory_bytes,
    benchmark_namespace,
    benchmark_records,
    expected_benchmark_bytes,
    iter_chunks,
    peak_rss_bytes,
    storage_resource_snapshot,
    validate_benchmark_memmap,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-large-workload", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    args = parser.parse_args()
    if not args.confirm_large_workload:
        raise SystemExit("BLOCKED: include --confirm-large-workload for local workload authorization")
    if not 1 <= args.chunk_size <= 500_000:
        raise SystemExit("chunk size must be between 1 and 500,000")

    count = 40_000_000
    expected_bytes = expected_benchmark_bytes(count)
    output_root = ROOT / "data/storage/unit4/benchmark_40m_isolated"
    report_root = ROOT / "reports/unit4_40m_benchmark"
    if output_root.exists():
        raise SystemExit(f"Refusing to overwrite existing isolated output: {output_root}")
    free_before = storage_resource_snapshot(ROOT)["disk_free_bytes"]
    minimum_free = expected_bytes + max(512 * 1024 * 1024, expected_bytes // 2)
    if free_before < minimum_free:
        raise SystemExit(f"Insufficient free disk: {free_before} bytes available; {minimum_free} required")
    memory_before = available_memory_bytes()
    if memory_before is not None and memory_before < 1024 * 1024 * 1024:
        raise SystemExit(f"Insufficient available memory estimate: {memory_before} bytes; 1 GiB required")

    output_root.mkdir(parents=True)
    memmap_path = output_root / "claim_lines.memmap"
    config = benchmark_namespace(count)
    start_time = time.perf_counter()
    write_start = time.perf_counter()
    records = np.memmap(memmap_path, dtype=CLAIM_LINE_DTYPE, mode="w+", shape=(count,))
    chunks = 0
    generation_seconds = 0.0
    write_seconds = 0.0
    for start in range(0, count, args.chunk_size):
        stop = min(start + args.chunk_size, count)
        generation_start = time.perf_counter()
        generated = benchmark_records(start, stop, config)
        generation_seconds += time.perf_counter() - generation_start
        write_chunk_start = time.perf_counter()
        records[start:stop] = generated
        write_seconds += time.perf_counter() - write_chunk_start
        del generated
        chunks += 1
    flush_start = time.perf_counter()
    records.flush()
    flush_seconds = time.perf_counter() - flush_start
    del records
    with memmap_path.open("rb") as stream:
        os.fsync(stream.fileno())
    write_total_seconds = time.perf_counter() - write_start
    if memmap_path.stat().st_size != expected_bytes:
        raise AssertionError("Memmap size does not match record count × dtype itemsize")

    readonly = np.memmap(memmap_path, dtype=CLAIM_LINE_DTYPE, mode="r", shape=(count,))
    read_start = time.perf_counter()
    read_rows = 0
    claim_checksum = 0
    for _, chunk in iter_chunks(readonly, args.chunk_size):
        read_rows += len(chunk)
        claim_checksum += int(np.sum(chunk["claim"], dtype=np.int64))
    read_seconds = time.perf_counter() - read_start
    if read_rows != count or claim_checksum != count * (count - 1) // 2:
        raise AssertionError("Read-only sequential scan did not process all deterministic claim indices")
    del readonly

    verification = validate_benchmark_memmap(memmap_path, count, args.chunk_size)
    if verification["aggregates"]["record_count"] != count:
        raise AssertionError("Bounded aggregation record count mismatch")
    stats = memmap_path.stat()
    result = {
        "status": "COMPLETED",
        "authorization": {
            "local_confirmation_flag_present": True,
            "user_local_execution_authorized": True,
            "instructor_acceptance_of_synthetic_evidence": "UNCONFIRMED",
            "instructor_acceptance_required_for_local_execution": False,
        },
        "record_count": count,
        "dtype": {
            "descr": CLAIM_LINE_DTYPE.descr,
            "itemsize": int(CLAIM_LINE_DTYPE.itemsize),
            "field_offsets": {key: int(CLAIM_LINE_DTYPE.fields[key][1]) for key in CLAIM_LINE_DTYPE.names},
        },
        "chunk_size": args.chunk_size,
        "chunk_count": chunks,
        "memmap_path": str(memmap_path),
        "expected_bytes": expected_bytes,
        "actual_logical_bytes": stats.st_size,
        "allocated_bytes": int(getattr(stats, "st_blocks", 0) * 512),
        "record_generation_seconds": generation_seconds,
        "memmap_chunk_assignment_seconds": write_seconds,
        "generation_plus_write_total_seconds": write_total_seconds,
        "flush_seconds": flush_seconds,
        "sequential_read_seconds": read_seconds,
        "aggregation_and_deterministic_verification_seconds": verification["aggregation_seconds"],
        "total_runtime_seconds": time.perf_counter() - start_time,
        "claim_index_checksum": claim_checksum,
        "storage_verification": verification,
        "peak_process_rss_bytes": peak_rss_bytes(),
        "resources_after": storage_resource_snapshot(ROOT),
        "synthetic_benchmark_only": True,
        "model_training_input": False,
        "hdf5_copy_created": False,
    }
    write_json(report_root / "storage_verification.json", result)
    write_json(report_root / "aggregation_results.json", verification["aggregates"])
    write_json(report_root / "memory_usage.json", {
        "peak_process_rss_bytes": peak_rss_bytes(),
        "available_memory_estimate_before_bytes": memory_before,
        "resource_snapshot_after": result["resources_after"],
    })
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
