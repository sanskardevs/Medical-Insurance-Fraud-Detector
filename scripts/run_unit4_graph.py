"""Build leakage-aware provider-patient CSR graphs and Unit V-ready features."""

from __future__ import annotations

import argparse
import io
import json
import statistics
import time
from contextlib import redirect_stdout
from datetime import timezone
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pandas as pd

from payer_audit.graph import (
    BipartiteCSR,
    _component_node_counts,
    build_bipartite_csr,
    build_provider_summary_frame,
    connected_components_numba,
    connected_components_python,
    graph_arrays_for_storage,
    provider_summaries_numba_serial,
    provider_summaries_parallel,
    provider_summaries_python,
    shared_patient_pair_counts,
    validate_bipartite_csr,
)
from payer_audit.storage import peak_rss_bytes, write_json
from payer_audit.visualization import (
    plot_bipartite_example,
    plot_component_distribution,
    plot_peer_z_histogram,
    plot_provider_claim_volume,
    plot_specialty_service_heatmap,
    plot_graph_parallel_benchmark,
)


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/phase6"
PROFILES = ("pilot", "main", "external_validation")


def _median_time(function: Any, repetitions: int) -> tuple[float, Any]:
    values: list[float] = []
    result = None
    for _ in range(repetitions):
        start = time.perf_counter()
        result = function()
        values.append(time.perf_counter() - start)
    return statistics.median(values), result


def _summaries_equal(left: tuple[np.ndarray, ...], right: tuple[np.ndarray, ...]) -> bool:
    return len(left) == len(right) and all(np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True) for a, b in zip(left, right, strict=True))


def _component_summary(graph: BipartiteCSR, labels: np.ndarray, sizes: np.ndarray) -> dict[str, Any]:
    unique, counts = np.unique(sizes, return_counts=True)
    order = np.argsort(sizes)[::-1][:20]
    provider_counts, patient_counts = _component_node_counts(labels, graph.node_types, len(sizes))
    return {
        "provider_count": graph.provider_count,
        "patient_count": graph.patient_count,
        "node_count": graph.node_count,
        "unique_bipartite_edges": graph.unique_edges,
        "adjacency_entries": graph.adjacency_entries,
        "isolated_nodes": int(np.count_nonzero(np.diff(graph.indptr) == 0)),
        "component_count": len(sizes),
        "component_size_frequency": {str(int(size)): int(count) for size, count in zip(unique, counts, strict=True)},
        "largest_components": [
            {
                "component_id": int(index),
                "node_count": int(sizes[index]),
                "provider_count": int(provider_counts[index]),
                "patient_count": int(patient_counts[index]),
            }
            for index in order
        ],
        "graph_memory_bytes": int(graph.indptr.nbytes + graph.indices.nbytes + graph.edge_weights.nbytes + graph.node_types.nbytes),
        "provider_ids_reversible": True,
        "patient_ids_reversible": True,
        "component_semantics": "Observed shared-patient connectivity; components are not evidence of fraud or billing rings.",
    }


def _save_graph(path: Path, graph: BipartiteCSR, labels: np.ndarray, sizes: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **graph.numeric_arrays(),
        provider_ids=np.asarray(graph.provider_ids, dtype=str),
        patient_ids=np.asarray(graph.patient_ids, dtype=str),
        component_labels=labels,
        component_sizes=sizes,
    )


def _provider_features(
    graph: BipartiteCSR,
    lines: pd.DataFrame,
    claims: pd.DataFrame,
    profile: str,
    snapshot: str,
    labels: np.ndarray,
    sizes: np.ndarray,
    summaries: tuple[np.ndarray, ...],
    observation_start: pd.Timestamp,
    observation_end: pd.Timestamp,
    feature_asof: pd.Timestamp,
) -> pd.DataFrame:
    component_provider_counts, component_patient_counts = _component_node_counts(labels, graph.node_types, len(sizes))
    features = build_provider_summary_frame(graph, labels, sizes, summaries, component_provider_counts, component_patient_counts)
    line_summary = lines.groupby("provider_id", sort=False).agg(
        claim_line_count=("line_id", "size"),
        total_billed_cents=("billed_cents", "sum"),
    )
    claim_summary = claims.groupby("provider_id", sort=False)["claim_id"].nunique().rename("claim_count")
    features = features.merge(line_summary, left_on="provider_id", right_index=True, how="left", validate="one_to_one")
    features = features.merge(claim_summary, left_on="provider_id", right_index=True, how="left", validate="one_to_one")
    for column in ("claim_line_count", "claim_count", "total_billed_cents"):
        features[column] = features[column].fillna(0).astype(np.int64)
    features.insert(0, "profile", profile)
    features.insert(0, "source", "SYNTH")
    features["snapshot"] = snapshot
    features["feature_asof"] = pd.Timestamp(feature_asof).isoformat()
    features["observation_start"] = pd.Timestamp(observation_start).isoformat()
    features["observation_end"] = pd.Timestamp(observation_end).isoformat()
    features["input_label_fields"] = False
    return features


def _benchmark_full_graph(
    graph: BipartiteCSR,
    labels: np.ndarray,
    sizes: np.ndarray,
    repetitions: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[np.ndarray, ...]]:
    component_provider_counts, component_patient_counts = _component_node_counts(labels, graph.node_types, len(sizes))
    args = (
        graph.indptr,
        graph.indices,
        graph.edge_weights,
        graph.provider_count,
        labels,
        sizes,
        component_provider_counts,
        component_patient_counts,
    )
    py_bfs_seconds, python_components = _median_time(lambda: connected_components_python(graph.indptr, graph.indices), repetitions)
    bfs_kernel = numba.njit(connected_components_numba.py_func)
    numba_start = time.perf_counter()
    compiled_components = bfs_kernel(graph.indptr, graph.indices)
    bfs_compile = time.perf_counter() - numba_start
    numba_bfs_seconds, compiled_components = _median_time(lambda: bfs_kernel(graph.indptr, graph.indices), repetitions)
    bfs_equal = np.array_equal(python_components[0], compiled_components[0]) and np.array_equal(python_components[1], compiled_components[1])
    if not bfs_equal:
        raise AssertionError("Python and Numba BFS connected-component results differ")

    python_summary_seconds, python_summary = _median_time(lambda: provider_summaries_python(*args), repetitions)
    serial_kernel = numba.njit(provider_summaries_numba_serial.py_func)
    serial_start = time.perf_counter()
    serial_first = serial_kernel(*args)
    serial_compile = time.perf_counter() - serial_start
    serial_seconds, serial_summary = _median_time(lambda: serial_kernel(*args), repetitions)
    parallel_kernel = numba.njit(parallel=True)(provider_summaries_parallel.py_func)
    parallel_start = time.perf_counter()
    parallel_first = parallel_kernel(*args)
    parallel_compile = time.perf_counter() - parallel_start
    parallel_seconds, parallel_summary = _median_time(lambda: parallel_kernel(*args), repetitions)
    serial_equal = _summaries_equal(python_summary, serial_summary) and _summaries_equal(serial_first, serial_summary)
    parallel_equal = _summaries_equal(python_summary, parallel_summary) and _summaries_equal(parallel_first, parallel_summary)
    if not serial_equal or not parallel_equal:
        raise AssertionError("Python/Numba serial/parallel provider summary parity failed")

    diagnostic_stream = io.StringIO()
    with redirect_stdout(diagnostic_stream):
        parallel_kernel.parallel_diagnostics(level=2)
    diagnostics = diagnostic_stream.getvalue()
    (REPORTS / "numba_parallel_diagnostics").mkdir(parents=True, exist_ok=True)
    diagnostic_path = REPORTS / "numba_parallel_diagnostics" / f"{graph.provider_count}_providers.txt"
    diagnostic_path.write_text(diagnostics, encoding="utf-8")
    parallel_evidence = "parallel loop listing" in diagnostics.lower() and "loop #0" in diagnostics.lower()

    graph_rows = [
        {"operation": "connected_components_python", "warm_median_seconds": py_bfs_seconds, "compilation_seconds": 0.0, "numerical_parity": bfs_equal, "thread_count": 1, "parallelization_evidence": False},
        {"operation": "connected_components_numba_njit", "warm_median_seconds": numba_bfs_seconds, "compilation_seconds": bfs_compile, "numerical_parity": bfs_equal, "thread_count": 1, "parallelization_evidence": False},
        {"operation": "provider_summaries_python", "warm_median_seconds": python_summary_seconds, "compilation_seconds": 0.0, "numerical_parity": True, "thread_count": 1, "parallelization_evidence": False},
        {"operation": "provider_summaries_numba_serial", "warm_median_seconds": serial_seconds, "compilation_seconds": serial_compile, "numerical_parity": serial_equal, "thread_count": 1, "parallelization_evidence": False},
        {"operation": "provider_summaries_numba_parallel", "warm_median_seconds": parallel_seconds, "compilation_seconds": parallel_compile, "numerical_parity": parallel_equal, "thread_count": int(numba.get_num_threads()), "parallelization_evidence": parallel_evidence},
    ]
    common = {
        "provider_count": graph.provider_count,
        "patient_count": graph.patient_count,
        "node_count": graph.node_count,
        "unique_bipartite_edges": graph.unique_edges,
        "adjacency_entries": graph.adjacency_entries,
        "repetitions": repetitions,
        "process_peak_rss_bytes": peak_rss_bytes(),
        "numba_thread_count": int(numba.get_num_threads()),
        "numba_threading_layer": numba.threading_layer(),
        "parallel_diagnostics_path": str(diagnostic_path.relative_to(ROOT)),
        "parallelization_evidence": parallel_evidence,
        "bfs_python_numba_parity": bfs_equal,
        "summary_python_numba_serial_parity": serial_equal,
        "summary_python_numba_parallel_parity": parallel_equal,
    }
    return graph_rows, common, parallel_summary


def _run_snapshot(profile: str) -> dict[str, Any]:
    base = ROOT / "data/synthetic" / profile
    edge_path = ROOT / "data/processed/graph_track/SYNTH" / f"{profile}_provider_patient_edges.parquet"
    provider_path = base / "providers.parquet"
    beneficiary_path = base / "beneficiaries.parquet"
    lines_path = base / "claim_lines.parquet"
    claims_path = base / "claims.parquet"
    split_path = ROOT / "data/splits" / f"{profile}_chronological_lines.csv"
    for path in (edge_path, provider_path, beneficiary_path, lines_path, claims_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required source-local Unit IV input is missing: {path}")
    edges = pd.read_parquet(edge_path)
    providers = pd.read_parquet(provider_path)
    beneficiaries = pd.read_parquet(beneficiary_path)
    lines = pd.read_parquet(lines_path)
    claims = pd.read_parquet(claims_path)
    manifest = pd.read_csv(split_path, dtype={"claim_id": "string", "partition": "string"})
    if manifest.groupby("claim_id")["partition"].nunique().max() > 1:
        raise AssertionError("A claim is assigned to multiple chronological partitions")
    line_claims = set(lines["claim_id"].astype(str).unique())
    manifest_claims = set(manifest["claim_id"].dropna().astype(str).unique())
    if not line_claims.issubset(manifest_claims):
        raise AssertionError("Some claim lines are absent from the chronological split manifest")
    if "ring_id" in edges.columns or any(column in edges.columns for column in ("is_ring_member", "is_fraud", "is_upcoding")):
        raise AssertionError("Graph construction input includes labels or hidden simulation truth")

    date_min, date_max = pd.Timestamp(lines["service_date"].min()), pd.Timestamp(lines["service_date"].max())
    full_graph = build_bipartite_csr(edges, providers["provider_id"], beneficiaries["patient_id"])
    full_labels, full_sizes = connected_components_numba(full_graph.indptr, full_graph.indices)
    full_python_labels, full_python_sizes = connected_components_python(full_graph.indptr, full_graph.indices)
    if not np.array_equal(full_labels, full_python_labels) or not np.array_equal(full_sizes, full_python_sizes):
        raise AssertionError("Full-period Python and Numba graph traversal disagree")
    full_rows, benchmark_meta, full_parallel_summary = _benchmark_full_graph(full_graph, full_labels, full_sizes)
    full_summary = _component_summary(full_graph, full_labels, full_sizes)
    full_pairs, pair_meta = shared_patient_pair_counts(full_graph)

    train_manifest = manifest.loc[manifest["partition"].eq("train")]
    heldout_manifest = manifest.loc[~manifest["partition"].eq("train")]
    train_claim_ids = set(train_manifest["claim_id"].dropna().astype(str))
    heldout_claim_ids = set(heldout_manifest["claim_id"].dropna().astype(str))
    if train_claim_ids.intersection(heldout_claim_ids):
        raise AssertionError("Chronological train and held-out claim IDs overlap")
    train_lines = lines.loc[lines["claim_id"].astype(str).isin(train_claim_ids)].copy()
    if train_lines.empty:
        raise AssertionError("Chronological training graph has no claim lines")
    cutoff = pd.Timestamp(train_lines["service_date"].max())
    future_lines = lines.loc[lines["claim_id"].astype(str).isin(heldout_claim_ids)]
    if not future_lines.empty and cutoff >= pd.Timestamp(future_lines["service_date"].min()):
        raise AssertionError("Historical graph cutoff does not precede held-out service dates")
    historical_edges = train_lines.groupby(["provider_id", "patient_id"], as_index=False, sort=True).agg(
        service_count=("line_id", "size"),
        first_service_date=("service_date", "min"),
        last_service_date=("service_date", "max"),
    )
    eligible_providers = providers.loc[pd.to_datetime(providers["effective_from"]) <= cutoff, "provider_id"]
    eligible_patients = beneficiaries.loc[
        (pd.to_datetime(beneficiaries["enrollment_start"]) <= cutoff)
        & (pd.to_datetime(beneficiaries["enrollment_end"]) >= pd.Timestamp(train_lines["service_date"].min())),
        "patient_id",
    ]
    historical_graph = build_bipartite_csr(historical_edges, eligible_providers, eligible_patients)
    historical_labels, historical_sizes = connected_components_numba(historical_graph.indptr, historical_graph.indices)
    historical_python = connected_components_python(historical_graph.indptr, historical_graph.indices)
    if not np.array_equal(historical_labels, historical_python[0]) or not np.array_equal(historical_sizes, historical_python[1]):
        raise AssertionError("Historical Python and Numba graph traversal disagree")
    hist_cp, hist_cb = _component_node_counts(historical_labels, historical_graph.node_types, len(historical_sizes))
    hist_parallel = provider_summaries_parallel(
        historical_graph.indptr, historical_graph.indices, historical_graph.edge_weights,
        historical_graph.provider_count, historical_labels, historical_sizes, hist_cp, hist_cb,
    )
    historical_summary = _component_summary(historical_graph, historical_labels, historical_sizes)
    historical_pairs, historical_pair_meta = shared_patient_pair_counts(historical_graph)

    output_root = ROOT / "data/processed/unit4/graph" / profile
    output_root.mkdir(parents=True, exist_ok=True)
    _save_graph(output_root / "full_period_csr.npz", full_graph, full_labels, full_sizes)
    _save_graph(output_root / "historical_train_only_csr.npz", historical_graph, historical_labels, historical_sizes)
    full_features = _provider_features(full_graph, lines, claims, profile, "retrospective_full_period", full_labels, full_sizes, full_parallel_summary, date_min, date_max, date_max)
    train_claims = claims.loc[claims["claim_id"].astype(str).isin(train_claim_ids)].copy()
    historical_features = _provider_features(
        historical_graph, train_lines, train_claims, profile, "historical_train_only",
        historical_labels, historical_sizes, hist_parallel,
        pd.Timestamp(train_lines["service_date"].min()), cutoff, cutoff,
    )
    full_feature_path = ROOT / "data/processed/unit4/provider_features" / f"{profile}_full_period.parquet"
    hist_feature_path = ROOT / "data/processed/unit4/provider_features" / f"{profile}_historical_train_only.parquet"
    full_feature_path.parent.mkdir(parents=True, exist_ok=True)
    full_features.to_parquet(full_feature_path, index=False, compression="zstd")
    historical_features.to_parquet(hist_feature_path, index=False, compression="zstd")
    full_pairs.to_csv(output_root / "shared_patient_provider_pairs_full_period.csv", index=False)
    historical_pairs.to_csv(output_root / "shared_patient_provider_pairs_train_only.csv", index=False)
    pd.DataFrame({"component_id": np.arange(len(full_sizes)), "node_count": full_sizes}).to_csv(output_root / "full_period_component_sizes.csv", index=False)
    pd.DataFrame({"component_id": np.arange(len(historical_sizes)), "node_count": historical_sizes}).to_csv(output_root / "historical_component_sizes.csv", index=False)

    graph_summary = {
        "profile": profile,
        "source": "SYNTH",
        "dataset_origin": "existing Track C fictional DEMO/ USD synthetic claim data; no data regeneration",
        "full_period_descriptive": {
            **full_summary,
            "observation_start": date_min.date().isoformat(),
            "observation_end": date_max.date().isoformat(),
            "csr_validation": validate_bipartite_csr(full_graph),
            "shared_patient_pair_summary": pair_meta,
            "largest_shared_patient_pairs": full_pairs.sort_values("shared_patient_count", ascending=False).head(20).to_dict(orient="records"),
            "features_file": str(full_feature_path.relative_to(ROOT)),
            "csr_file": str((output_root / "full_period_csr.npz").relative_to(ROOT)),
        },
        "historical_train_only": {
            **historical_summary,
            "observation_start": pd.Timestamp(train_lines["service_date"].min()).date().isoformat(),
            "observation_end": cutoff.date().isoformat(),
            "feature_asof": cutoff.date().isoformat(),
            "heldout_min_service_date": pd.Timestamp(future_lines["service_date"].min()).date().isoformat() if not future_lines.empty else None,
            "strictly_before_heldout": bool(future_lines.empty or cutoff < pd.Timestamp(future_lines["service_date"].min())),
            "train_claim_line_count": len(train_lines),
            "heldout_claim_ids_used": 0,
            "future_edges_used": 0,
            "ring_labels_or_hidden_truth_used": False,
            "csr_validation": validate_bipartite_csr(historical_graph),
            "shared_patient_pair_summary": historical_pair_meta,
            "largest_shared_patient_pairs": historical_pairs.sort_values("shared_patient_count", ascending=False).head(20).to_dict(orient="records"),
            "features_file": str(hist_feature_path.relative_to(ROOT)),
            "csr_file": str((output_root / "historical_train_only_csr.npz").relative_to(ROOT)),
        },
        "benchmark": benchmark_meta,
        "input_rows": {
            "full_period_source_edges": len(edges),
            "full_period_lines": len(lines),
            "full_period_claim_headers": len(claims),
            "providers_in_master": len(providers),
            "patients_in_master": len(beneficiaries),
        },
        "numba": {
            "version": numba.__version__,
            "thread_count": int(numba.get_num_threads()),
            "threading_layer": numba.threading_layer(),
            "bfs_and_serial_parallel_summary_parity": True,
            "parallelization_evidence": benchmark_meta["parallelization_evidence"],
            "parallel_diagnostics_path": benchmark_meta["parallel_diagnostics_path"],
        },
        "benchmark_operations": full_rows,
        "historical_feature_semantics": "Features use only claim IDs assigned to the chronological training partition; full-period graph is descriptive and retrospective.",
        "provider_holdout_semantics": "The full-period graph is transductive/descriptive. Historical feature snapshots contain only training-period edges; provider holdout labels are not inputs.",
        "generated_at_utc": pd.Timestamp.now(tz=timezone.utc).isoformat(),
    }
    result_path = output_root / "graph_summary.json"
    write_json(result_path, graph_summary)

    REPORTS.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS / "graph_summary.json"
    if summary_path.exists():
        combined = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        combined = {"profiles": {}}
    combined.setdefault("profiles", {})[profile] = graph_summary
    write_json(summary_path, combined)

    bench_path = REPORTS / "graph_benchmark.csv"
    benchmark_df = pd.DataFrame(full_rows)
    benchmark_df.insert(0, "profile", profile)
    benchmark_df["input_nodes"] = full_graph.node_count
    benchmark_df["input_edges"] = full_graph.unique_edges
    benchmark_df["repetitions"] = 3
    benchmark_df["process_peak_rss_bytes"] = peak_rss_bytes()
    if bench_path.exists():
        existing = pd.read_csv(bench_path)
        existing = existing.loc[~existing["profile"].eq(profile)]
        benchmark_df = pd.concat([existing, benchmark_df], ignore_index=True)
    benchmark_df.to_csv(bench_path, index=False)
    plot_graph_parallel_benchmark(benchmark_df, REPORTS / "figures/graph_serial_parallel_benchmark.png")

    feature_rows = [
        ("source", "SYNTH", "Source-local Track C profile; never pooled with external labels."),
        ("provider_id", "provider identifier", "Join key only; excluded from fitted feature vectors."),
        ("feature_asof", "timestamp", "Latest permitted service date in this graph snapshot."),
        ("observation_start / observation_end", "timestamps", "Observed graph input period."),
        ("graph_degree", "count", "Unique patient neighbors after provider-patient edge deduplication."),
        ("encounter_count", "count", "Sum of observed service_count edge weights."),
        ("shared_patient_count", "count", "Unique patient neighbors connected to more than one provider."),
        ("shared_patient_ratio", "ratio", "Shared patients divided by unique patient neighbors; zero when degree is zero."),
        ("peer_provider_count", "count", "Distinct other providers reachable through at least one shared patient."),
        ("mean_patient_degree / max_patient_degree", "count", "Mean and maximum provider degree among the provider's patient neighbors."),
        ("component_size / component_provider_count / component_patient_count", "count", "Connectivity context from the source-local bipartite graph; not a fraud label."),
        ("claim_line_count / claim_count / total_billed_cents", "count / integer cents", "Observed claim volume and submitted charges in this snapshot only."),
    ]
    (REPORTS / "graph_feature_dictionary.csv").write_text(
        "feature,unit,definition\n" + "\n".join(
            '"' + name.replace('"', '""') + '","' + unit.replace('"', '""') + '","' + definition.replace('"', '""') + '"'
            for name, unit, definition in feature_rows
        ) + "\n",
        encoding="utf-8",
    )

    figure_root = REPORTS / "figures"
    plot_peer_z_histogram(profile, ROOT, figure_root / f"peer_z_score_histogram_{profile}.png")
    plot_provider_claim_volume(full_features, profile, figure_root / f"provider_claim_volume_{profile}.png")
    plot_specialty_service_heatmap(lines, profile, figure_root / f"specialty_setting_heatmap_{profile}.png")
    plot_component_distribution(full_sizes, profile, figure_root / f"graph_component_sizes_{profile}.png")
    plot_bipartite_example(edges, profile, figure_root / f"bipartite_graph_example_{profile}.png")
    print(json.dumps({
        "status": "complete",
        "profile": profile,
        "full_period": {key: full_summary[key] for key in ("provider_count", "patient_count", "node_count", "unique_bipartite_edges", "component_count", "isolated_nodes")},
        "historical_train_only": {key: historical_summary[key] for key in ("provider_count", "patient_count", "node_count", "unique_bipartite_edges", "component_count", "isolated_nodes")},
        "historical_feature_asof": cutoff.date().isoformat(),
        "bfs_and_parallel_summary_parity": True,
        "parallelization_evidence": benchmark_meta["parallelization_evidence"],
        "summary": str(summary_path.relative_to(ROOT)),
        "feature_files": [str(full_feature_path.relative_to(ROOT)), str(hist_feature_path.relative_to(ROOT))],
        "figures": [str(p.relative_to(ROOT)) for p in figure_root.glob(f"*_{profile}.png")],
    }, indent=2, default=str), flush=True)
    return graph_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    return parser


if __name__ == "__main__":
    run_profile = build_parser().parse_args().profile
    _run_snapshot(run_profile)
