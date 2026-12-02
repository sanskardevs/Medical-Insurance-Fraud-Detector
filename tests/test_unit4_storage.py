"""Small fixture tests for Unit IV structured storage and bounded I/O."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_unit4_storage import _benchmark_report_rows, _run_benchmark
from payer_audit.storage import (
    CLAIM_HEADER_DTYPE,
    CLAIM_LINE_DTYPE,
    FLAG_AMOUNT_MISSING,
    FLAG_CLAIM_MISSING,
    FLAG_CODE_MISSING,
    FLAG_DAY_MISSING,
    FLAG_UNITS_MISSING,
    benchmark_namespace,
    benchmark_records,
    chunked_aggregate,
    dictionary_payload,
    encode_claim_headers,
    identifier_map,
    identifier_values,
    records_from_frame,
    stream_parquet_to_memmap,
    write_benchmark_hdf5,
)


class StructuredStorageTests(unittest.TestCase):
    def test_exact_little_endian_dtype_contract(self) -> None:
        self.assertEqual(CLAIM_LINE_DTYPE.itemsize, 40)
        self.assertEqual(CLAIM_LINE_DTYPE.names, ("claim", "provider", "patient", "code", "day", "billed_cents", "units", "flags"))
        self.assertEqual(CLAIM_LINE_DTYPE.fields["billed_cents"][0], np.dtype("<i8"))
        self.assertEqual(CLAIM_HEADER_DTYPE.itemsize, 40)

    def test_dense_identifier_mapping_is_reversible(self) -> None:
        mapping = identifier_map(["provider-B", "provider-A", None, "provider-B"])
        self.assertEqual(identifier_values(mapping), ["provider-A", "provider-B"])
        self.assertEqual(dictionary_payload({"provider": mapping})["maps"]["provider"], ["provider-A", "provider-B"])

    def test_integer_cents_and_day_encoding_round_trip(self) -> None:
        frame = pd.DataFrame({
            "claim_id": ["C2", "C1"], "provider_id": ["P1", "P1"], "patient_id": ["B1", "B2"],
            "cpt_code": ["DEMO-002", "DEMO-001"], "service_date": ["2025-01-03", "2024-02-01"],
            "billed_cents": [12345, 9900], "units": [2, 1],
        })
        maps = {name: identifier_map(frame[column]) for name, column in {
            "claim": "claim_id", "provider": "provider_id", "patient": "patient_id", "code": "cpt_code",
        }.items()}
        records = records_from_frame(frame, maps)
        self.assertEqual(int(records[0]["billed_cents"]), 12345)
        self.assertEqual(int(records[0]["units"]), 2)
        self.assertEqual(int(records[0]["flags"]), 0)
        self.assertEqual(int(records[0]["day"]), int((np.datetime64("2025-01-03") - np.datetime64("1970-01-01")).astype("timedelta64[D]").astype(int)))

    def test_nullable_values_use_explicit_flag_bits(self) -> None:
        frame = pd.DataFrame({
            "claim_id": ["C1", None], "provider_id": ["P1", "P1"], "patient_id": ["B1", "B2"],
            "cpt_code": ["DEMO-001", None], "service_date": ["2025-01-01", None],
            "billed_cents": [1200, None], "units": [1, None],
        })
        maps = {name: identifier_map(values) for name, values in {
            "claim": frame["claim_id"], "provider": frame["provider_id"], "patient": frame["patient_id"],
            "code": frame["cpt_code"],
        }.items()}
        records = records_from_frame(frame, maps)
        self.assertEqual(int(records[1]["billed_cents"]), 0)
        self.assertEqual(int(records[1]["units"]), 0)
        flags = int(records[1]["flags"])
        for bit in (FLAG_CLAIM_MISSING, FLAG_CODE_MISSING, FLAG_DAY_MISSING, FLAG_AMOUNT_MISSING, FLAG_UNITS_MISSING):
            self.assertTrue(flags & bit)

    def test_claim_header_encoding_keeps_cents_and_reversible_keys(self) -> None:
        claims = pd.DataFrame({
            "claim_id": ["C1"], "provider_id": ["P1"], "patient_id": ["B1"],
            "claim_start_date": ["2025-01-01"], "claim_end_date": ["2025-01-01"],
            "billed_cents": [12550], "setting": ["office"], "currency": ["USD"],
        })
        maps = {"claim": {"C1": 0}, "provider": {"P1": 0}, "patient": {"B1": 0}}
        record = encode_claim_headers(claims, maps, {"office": 0}, {"USD": 0})[0]
        self.assertEqual(int(record["billed_cents"]), 12550)
        self.assertEqual(int(record["claim"]), 0)
        self.assertEqual(int(record["flags"]), 0)

    def test_benchmark_chunk_generation_is_deterministic_and_in_range(self) -> None:
        config = benchmark_namespace(10_000)
        combined = benchmark_records(0, 32, config)
        chunked = np.concatenate([benchmark_records(0, 7, config), benchmark_records(7, 32, config)])
        self.assertTrue(np.array_equal(combined, chunked))
        self.assertTrue(np.array_equal(combined["claim"], np.arange(32, dtype=np.int64)))
        self.assertTrue(np.all((combined["provider"] >= 0) & (combined["provider"] < config["provider_count"])))
        self.assertTrue(np.all((combined["patient"] >= 0) & (combined["patient"] < config["patient_count"])))
        self.assertTrue(np.all(combined["units"] > 0))
        self.assertTrue(np.all(combined["flags"] == 0))

    def test_chunk_aggregates_equal_direct_integer_totals(self) -> None:
        config = benchmark_namespace(10_000)
        records = benchmark_records(0, 127, config)
        result = chunked_aggregate(records, 19, config["provider_count"], config["procedure_count"])
        self.assertEqual(result["record_count"], len(records))
        self.assertEqual(result["total_billed_cents"], int(np.sum(records["billed_cents"], dtype=np.int64)))
        self.assertEqual(result["total_service_units"], int(np.sum(records["units"], dtype=np.int64)))
        self.assertEqual(sum(result["provider_claim_line_counts"]), len(records))
        self.assertEqual(sum(result["procedure_claim_line_counts"]), len(records))

    def test_hdf5_compressed_chunk_round_trip_matches_source_records(self) -> None:
        config = benchmark_namespace(10_000)
        records = benchmark_records(0, 128, config)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.h5"
            summary = write_benchmark_hdf5(path, records, len(records), 23, {"fixture": True})
            self.assertTrue(summary["roundtrip_equal"])
            self.assertEqual(summary["record_count"], 128)
            self.assertEqual(summary["roundtrip_total_billed_cents"], int(records["billed_cents"].sum()))
            self.assertEqual(summary["compression"], "gzip level 4 with shuffle filter")

    def test_parquet_chunks_write_and_verify_exact_memmap_length(self) -> None:
        frame = pd.DataFrame({
            "claim_id": ["C1", "C2", "C3"], "provider_id": ["P1", "P1", "P2"],
            "patient_id": ["B1", "B2", "B1"], "cpt_code": ["DEMO-001", "DEMO-002", "DEMO-001"],
            "service_date": ["2024-01-01", "2024-02-01", "2024-03-01"],
            "billed_cents": [1000, 2200, 3300], "units": [1, 2, 1],
        })
        maps = {name: identifier_map(frame[column]) for name, column in {
            "claim": "claim_id", "provider": "provider_id", "patient": "patient_id", "code": "cpt_code",
        }.items()}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parquet_path, memmap_path = root / "lines.parquet", root / "lines.memmap"
            frame.to_parquet(parquet_path, index=False)
            summary = stream_parquet_to_memmap(parquet_path, memmap_path, maps, len(frame), 2)
            self.assertEqual(memmap_path.stat().st_size, len(frame) * CLAIM_LINE_DTYPE.itemsize)
            self.assertTrue(summary["first_middle_last_samples_match"])
            self.assertEqual(summary["total_billed_cents"], 6500)
            self.assertEqual(summary["total_service_units"], 4)

    def test_40m_workload_gate_rejects_missing_local_or_instructor_approval(self) -> None:
        with self.assertRaises(PermissionError):
            _run_benchmark(40_000_000, 100_000, False, None)
        with self.assertRaises(PermissionError):
            _run_benchmark(40_000_000, 100_000, True, None)

    def test_40m_benchmark_reporting_does_not_require_an_hdf5_copy(self) -> None:
        summary = {
            "record_count": 40_000_000,
            "chunk_size": 100_000,
            "memmap": {
                "actual_bytes": 1_600_000_000,
                "generation_seconds": 1.0,
                "sequential_read_seconds": 2.0,
                "validation": {"aggregation_seconds": 3.0},
            },
            "hdf5": {"status": "skipped_by_design"},
            "peak_rss_bytes": 100,
            "compression_ratio_raw_to_hdf5": None,
        }
        rows = _benchmark_report_rows(summary)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["storage_format"] == "memmap" for row in rows))
        self.assertTrue(all(row["hdf5_file_bytes"] is None for row in rows))


if __name__ == "__main__":
    unittest.main()
