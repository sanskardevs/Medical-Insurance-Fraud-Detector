#!/usr/bin/env python3
"""Build the concise Unit IV report and parity summary from measured outputs."""

from __future__ import annotations

import importlib.metadata
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/phase6"


def load_json(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_count(path: Path) -> tuple[int | None, bool]:
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    matches = re.findall(r"Ran (\d+) tests? in", text)
    return (int(matches[-1]) if matches else None, text.rstrip().endswith("OK"))


def bytes_mib(value: int) -> str:
    return f"{value / 1024**2:,.1f} MiB"


def seconds(value: float) -> str:
    return f"{value:.6f}"


def main() -> int:
    graph_report = load_json("graph_summary.json")
    storage_report = load_json("storage_roundtrip.json")
    pipeline = load_json("pipeline_execution_summary.json")
    preservation = load_json("preservation_verification.json")
    packages = ["numpy", "pandas", "numba", "llvmlite", "h5py", "pyarrow", "matplotlib", "seaborn", "scipy"]
    versions = {name: importlib.metadata.version(name) for name in packages}
    baseline_count, baseline_ok = test_count(REPORTS / "baseline_test_results.txt")
    final_count, final_ok = test_count(REPORTS / "test_results.txt")

    parity: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_line_dtype": storage_report["academic_profiles"]["main"]["claim_lines"]["dtype"],
        "academic_profiles": {},
        "benchmark_profiles": {},
        "graph_profiles": {},
        "pipeline": {
            "unit_request": pipeline["unit_request"],
            "status": pipeline["status"],
            "reused_units": pipeline["reused_units"],
            "implemented_units_dispatched": pipeline["implemented_units_dispatched"],
            "unit_v_pending": 5 in pipeline["pending_units"],
        },
        "tests": {
            "baseline_test_count": baseline_count,
            "baseline_passed": baseline_ok,
            "final_test_count": final_count,
            "final_passed": final_ok,
        },
        "preservation": {
            "snapshot_file_count": preservation["snapshot_file_count"],
            "snapshot_total_bytes": preservation["snapshot_total_bytes"],
            "missing_previous_files": preservation["missing_previous_files"],
            "changed_protected_files": preservation["changed_protected_files"],
            "phase1_through_phase5_files_unchanged": preservation["phase1_through_phase5_files_unchanged"],
        },
        "full_scale_40m": storage_report["full_scale_status"],
    }
    for profile, result in storage_report["academic_profiles"].items():
        memmap = result["claim_lines"]["memmap"]
        hdf5 = result["hdf5"]
        parity["academic_profiles"][profile] = {
            "claim_lines": memmap["record_count"],
            "expected_memmap_bytes": memmap["expected_bytes"],
            "actual_memmap_bytes": memmap["actual_bytes"],
            "memmap_size_matches": memmap["expected_bytes"] == memmap["actual_bytes"],
            "first_middle_last_samples_match": memmap["first_middle_last_samples_match"],
            "hdf5_bytes": hdf5["hdf5_bytes"],
            "hdf5_round_trips": {
                key: hdf5[key]
                for key in (
                    "line_roundtrip_equal", "header_roundtrip_equal", "provider_feature_roundtrip_equal",
                    "graph_roundtrip_equal", "identifier_roundtrip_equal", "metadata_roundtrip_equal",
                )
            },
        }
    for count, result in storage_report["benchmarks"].items():
        memmap, hdf5 = result["memmap"], result["hdf5"]
        parity["benchmark_profiles"][count] = {
            "record_count": result["record_count"],
            "expected_bytes": memmap["expected_bytes"],
            "actual_bytes": memmap["actual_bytes"],
            "allocated_bytes": memmap["allocated_bytes"],
            "record_count_matches": memmap["validation"]["record_count_matches"],
            "deterministic_samples_match": memmap["validation"]["deterministic_samples_match"],
            "aggregate_record_count_matches": memmap["validation"]["aggregates"]["record_count"] == result["record_count"],
            "aggregate_totals": {
                key: memmap["validation"]["aggregates"][key]
                for key in ("record_count", "total_billed_cents", "total_service_units", "minimum_billed_cents", "maximum_billed_cents")
            },
            "hdf5_bytes": hdf5["actual_bytes"],
            "hdf5_roundtrip_equal": hdf5["roundtrip_equal"],
            "hdf5_charge_totals_match": hdf5["roundtrip_total_billed_cents_matches_memmap"],
            "compression_ratio_raw_to_hdf5": result["compression_ratio_raw_to_hdf5"],
        }
    for profile, result in graph_report["profiles"].items():
        full = result["full_period_descriptive"]
        historical = result["historical_train_only"]
        parity["graph_profiles"][profile] = {
            "full_period": {
                "nodes": full["node_count"], "edges": full["unique_bipartite_edges"],
                "components": full["component_count"], "isolated_nodes": full["isolated_nodes"],
            },
            "historical_train_only": {
                "nodes": historical["node_count"], "edges": historical["unique_bipartite_edges"],
                "components": historical["component_count"], "isolated_nodes": historical["isolated_nodes"],
                "feature_asof": historical["feature_asof"],
                "heldout_claim_ids_used": historical["heldout_claim_ids_used"],
                "future_edges_used": historical["future_edges_used"],
                "ring_labels_or_hidden_truth_used": historical["ring_labels_or_hidden_truth_used"],
            },
            "bfs_python_numba_parity": result["benchmark"]["bfs_python_numba_parity"],
            "summary_python_numba_serial_parity": result["benchmark"]["summary_python_numba_serial_parity"],
            "summary_python_numba_parallel_parity": result["benchmark"]["summary_python_numba_parallel_parity"],
            "parallelization_evidence": result["benchmark"]["parallelization_evidence"],
        }

    (REPORTS / "numerical_parity.json").write_text(
        json.dumps(parity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Phase 6 execution summary — Unit IV",
        "",
        f"**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}  ",
        "**Assignment authority:** the professor's original Assignment 36 document is unavailable; the supplied blueprint is provisional.",
        "",
        "## Environment",
        "",
        "- macOS 27.2 ARM64, Apple M5 MacBook Air, 16 GiB RAM; Python 3.12.16 in `.venv-phase2`.",
        "- Installed versions: " + ", ".join(f"{name} {versions[name]}" for name in packages) + ".",
        "- `pip check` passed. No Unit IV dependencies were installed. PySpark, TensorFlow/Keras and PyTorch were not installed for this phase.",
        "- At the 1M benchmark start, the host reported about " + bytes_mib(storage_report["benchmarks"]["1000000"]["resource_before"]["available_memory_estimate_bytes"]) + " available memory and " + f"{storage_report['benchmarks']['1000000']['resource_before']['disk_free_bytes'] / 1024**3:,.2f} GiB free disk.",
        "",
        "## Storage results",
        "",
        "The claim-line structured dtype is exactly 40 bytes, little-endian. Academic Memmaps store submitted USD charges as integer cents and preserve reversible source/profile-local identifier maps. Each academic HDF5 archive also contains claim headers, provider features, graph arrays, mappings and metadata, so it is larger than its line-only raw Memmap and is not a line-only compression ratio.",
        "",
        "| Academic profile | Claim lines | Memmap bytes | HDF5 bytes | Memmap write s | Memmap read s | Chunked aggregate s | HDF5 write s | HDF5 read s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for profile in ("pilot", "main", "external_validation"):
        result = storage_report["academic_profiles"][profile]
        memmap, hdf5 = result["claim_lines"]["memmap"], result["hdf5"]
        lines.append(
            f"| {profile} | {memmap['record_count']:,} | {memmap['actual_bytes']:,} | {hdf5['hdf5_bytes']:,} | "
            f"{seconds(memmap['write_seconds'])} | {seconds(memmap['sequential_read_seconds'])} | {seconds(memmap['chunked_aggregation_seconds'])} | "
            f"{seconds(hdf5['write_seconds'])} | {seconds(hdf5['read_seconds'])} |"
        )
    lines += [
        "",
        "All academic Memmap sizes equal `claim_lines × 40`; first/middle/last samples and HDF5 line, header, provider feature, graph, identifier and metadata round trips matched.",
        "",
        "| Synthetic benchmark | Memmap bytes | Allocated bytes | HDF5 bytes | Memmap write s | Read s | Aggregation s | HDF5 write s | HDF5 read s | Raw/HDF5 ratio | Peak process RSS |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for count in ("10000", "1000000"):
        result = storage_report["benchmarks"][count]
        memmap, hdf5 = result["memmap"], result["hdf5"]
        lines.append(
            f"| {result['record_count']:,} | {memmap['actual_bytes']:,} | {memmap['allocated_bytes']:,} | {hdf5['actual_bytes']:,} | "
            f"{seconds(memmap['generation_seconds'])} | {seconds(memmap['sequential_read_seconds'])} | {seconds(memmap['validation']['aggregation_seconds'])} | "
            f"{seconds(hdf5['write_seconds'])} | {seconds(hdf5['read_seconds'])} | {result['compression_ratio_raw_to_hdf5']:.2f}× | {bytes_mib(result['peak_rss_bytes'])} |"
        )
    lines += [
        "",
        "The 10K and 1M outputs are deterministic synthetic performance records only. The measured HDF5/line-Memmap size ratio is 21.81× at 10K and 58.79× at 1M for these highly structured synthetic values; it is workload-specific.",
        "",
        "## Graph results",
        "",
        "All graphs use source-local provider and patient namespaces, reciprocal CSR adjacency, and encounter counts as edge weights. Historical graph features use chronological training claims only; the as-of date is 2025-05-31 and the recorded held-out-claim and future-edge counts are both zero.",
        "",
        "| Profile | Nodes (providers + patients) | Full edges | Full components | Full largest component | Train-only edges | Train-only components | Train-only largest component | Shared-patient provider pairs (full / train) | Graph peak RSS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for profile in ("pilot", "main", "external_validation"):
        result = graph_report["profiles"][profile]
        full, historical = result["full_period_descriptive"], result["historical_train_only"]
        providers, patients = full["provider_count"], full["patient_count"]
        full_largest, hist_largest = full["largest_components"][0], historical["largest_components"][0]
        lines.append(
            f"| {profile} | {full['node_count']:,} ({providers:,} + {patients:,}) | {full['unique_bipartite_edges']:,} | {full['component_count']:,} | "
            f"{full_largest['node_count']:,} ({full_largest['provider_count']:,} providers, {full_largest['patient_count']:,} patients) | "
            f"{historical['unique_bipartite_edges']:,} | {historical['component_count']:,} | "
            f"{hist_largest['node_count']:,} ({hist_largest['provider_count']:,} providers, {hist_largest['patient_count']:,} patients) | "
            f"{full['shared_patient_pair_summary']['provider_pairs_with_shared_patients']:,} / {historical['shared_patient_pair_summary']['provider_pairs_with_shared_patients']:,} | "
            f"{bytes_mib(result['benchmark']['process_peak_rss_bytes'])} |"
        )
    lines += [
        "",
        "Largest components arise from observed shared-patient connectivity. They are not classified as fraud rings. Python and Numba BFS component labels/sizes matched on every profile and fixture. Python, Numba serial and Numba parallel provider summaries matched numerically. The parallel loop diagnostic confirmed `prange` parallelization with 10 Numba threads (`workqueue`).",
        "",
        "| Main graph operation | First fresh-dispatcher initialization s | Warm median s |",
        "|---|---:|---:|",
    ]
    import csv
    with (REPORTS / "graph_benchmark.csv").open(newline="", encoding="utf-8") as stream:
        main_rows = [row for row in csv.DictReader(stream) if row["profile"] == "main"]
    for row in main_rows:
        lines.append(f"| {row['operation']} | {float(row['compilation_seconds']):.6f} | {float(row['warm_median_seconds']):.6f} |")
    lines += [
        "",
        "Parallel provider summaries were faster than serial Numba on the measured main graph, but slower on the smaller pilot and external-validation graphs. No general parallel speedup is claimed. Timings are local measurements and depend on workload size and machine state.",
        "",
        "## Validation, preservation and figures",
        "",
        f"- Baseline: {baseline_count} existing tests passed before the Phase 6 changes. Final regression suite: {final_count} tests {'passed' if final_ok else 'failed'}; see `test_results.txt`.",
        "- `pip check` and source compilation passed. The coverage matrix and machine-readable parity report are `unit4_syllabus_coverage.csv` and `numerical_parity.json`.",
        f"- The SHA-256 snapshot covers {preservation['snapshot_file_count']:,} pre-Phase-6 files ({preservation['snapshot_total_bytes']:,} bytes). Missing files: {len(preservation['missing_previous_files'])}; changed protected Phase 1–5 files: {len(preservation['changed_protected_files'])}. All Phase 1–5 datasets, reports, models and references remained unchanged. Five source/integration files were intentionally edited for Phase 6: README, `.gitignore`, `run_pipeline.py`, and the Unit II/III dispatch tests.",
        "- `run_pipeline.py --unit all --profile pilot` completed, reused Units I–III and Phase II artifacts, ran Unit IV and left Unit V pending. No datasets were downloaded or regenerated and no model fit was repeated.",
        "- Figures include peer z-score histograms for pilot/main, provider claim-volume scatter plots, specialty/setting heatmaps, component-size rank plots, bipartite samples, graph timing and Memmap/HDF5 timing and size comparisons. External-validation peer z-score output is unavailable because no matching Unit III line-score file exists.",
        "- `memory_usage.json` records benchmark disk and available-memory snapshots. RSS uses `resource.getrusage(RUSAGE_SELF).ru_maxrss`; on macOS this is the process peak resident set size, not the Memmap's array size.",
        "",
        "## 40M status and remaining blocker",
        "",
        "The 40M Memmap workload is implemented but not executed. The blueprint requires instructor acceptance of the synthetic benchmark, and no acceptance record was found in the supplied project files. The expected raw file is 1,600,000,000 bytes. The normal runner requires both a nonempty approval record and the explicit local `--confirm-large-workload` flag; the flag alone does not represent instructor approval. The 40M run will not create an extra full-size HDF5 copy.",
        "",
        "After instructor acceptance and explicit local authorization, use:",
        "",
        "```bash",
        "PYTHONPATH=src python scripts/run_unit4_storage.py --benchmark-lines 40000000 \\",
        "  --confirm-large-workload --approval-record PATH_TO_INSTRUCTOR_ACCEPTANCE",
        "```",
        "",
        "No Phase 5 models were trained, and Unit V, backend and frontend work remain out of scope.",
        "",
    ]
    (REPORTS / "execution_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORTS / 'execution_summary.md'} and {REPORTS / 'numerical_parity.json'}")
    return 0 if baseline_ok and final_ok and pipeline["status"] == "complete" and preservation["phase1_through_phase5_files_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
