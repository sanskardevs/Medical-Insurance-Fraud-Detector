"""Source-local provider-patient CSR graphs and leakage-safe graph features."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from numba import njit, prange


@dataclass(frozen=True)
class BipartiteCSR:
    indptr: np.ndarray
    indices: np.ndarray
    edge_weights: np.ndarray
    node_types: np.ndarray
    provider_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    unique_edges: int

    @property
    def node_count(self) -> int:
        return len(self.indptr) - 1

    @property
    def provider_count(self) -> int:
        return len(self.provider_ids)

    @property
    def patient_count(self) -> int:
        return len(self.patient_ids)

    @property
    def adjacency_entries(self) -> int:
        return len(self.indices)

    def numeric_arrays(self) -> dict[str, np.ndarray]:
        return {
            "indptr": self.indptr,
            "indices": self.indices,
            "edge_weights": self.edge_weights,
            "node_types": self.node_types,
        }


def build_bipartite_csr(
    edges: pd.DataFrame,
    provider_ids: Any = (),
    patient_ids: Any = (),
) -> BipartiteCSR:
    required = {"provider_id", "patient_id"}
    if not required.issubset(edges.columns):
        raise ValueError(f"Edge table must contain {sorted(required)}")
    frame = edges.loc[:, ["provider_id", "patient_id"] + (["service_count"] if "service_count" in edges else [])].copy()
    frame = frame.dropna(subset=["provider_id", "patient_id"])
    frame["provider_id"] = frame["provider_id"].astype(str)
    frame["patient_id"] = frame["patient_id"].astype(str)
    if "service_count" not in frame:
        frame["service_count"] = 1
    frame["service_count"] = pd.to_numeric(frame["service_count"], errors="coerce")
    if frame["service_count"].isna().any() or (frame["service_count"] <= 0).any():
        raise ValueError("Edge encounter counts must be positive integers")
    if (frame["service_count"] != np.floor(frame["service_count"])).any():
        raise ValueError("Edge encounter counts must be integers")
    p_ids = tuple(sorted({str(v) for v in provider_ids if not pd.isna(v)} | set(frame["provider_id"].tolist())))
    b_ids = tuple(sorted({str(v) for v in patient_ids if not pd.isna(v)} | set(frame["patient_id"].tolist())))
    if len(p_ids) > np.iinfo(np.int32).max or len(p_ids) + len(b_ids) > np.iinfo(np.int32).max:
        raise OverflowError("Graph node namespace exceeds int32 CSR neighbor indices")
    if frame.empty:
        grouped = pd.DataFrame(columns=["provider_id", "patient_id", "service_count"])
    else:
        grouped = frame.groupby(["provider_id", "patient_id"], as_index=False, sort=True)["service_count"].sum()
    if not grouped.empty and grouped["service_count"].max() > np.iinfo(np.int64).max:
        raise OverflowError("Encounter count exceeds int64")
    p_map = {value: i for i, value in enumerate(p_ids)}
    b_map = {value: i for i, value in enumerate(b_ids)}
    p_index = grouped["provider_id"].map(p_map).to_numpy(dtype=np.int64) if len(grouped) else np.empty(0, dtype=np.int64)
    b_index = grouped["patient_id"].map(b_map).to_numpy(dtype=np.int64) + len(p_ids) if len(grouped) else np.empty(0, dtype=np.int64)
    weights = grouped["service_count"].to_numpy(dtype=np.int64) if len(grouped) else np.empty(0, dtype=np.int64)
    rows = np.concatenate((p_index, b_index))
    cols = np.concatenate((b_index, p_index)).astype(np.int32, copy=False)
    all_weights = np.concatenate((weights, weights))
    node_count = len(p_ids) + len(b_ids)
    degrees = np.bincount(rows, minlength=node_count).astype(np.int64)
    indptr = np.empty(node_count + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(degrees, out=indptr[1:])
    order = np.lexsort((cols, rows))
    indices = cols[order]
    edge_weights = all_weights[order]
    node_types = np.concatenate((np.zeros(len(p_ids), dtype=np.int8), np.ones(len(b_ids), dtype=np.int8)))
    graph = BipartiteCSR(indptr, indices, edge_weights, node_types, p_ids, b_ids, len(grouped))
    validate_bipartite_csr(graph)
    return graph


def validate_bipartite_csr(graph: BipartiteCSR) -> dict[str, Any]:
    n = graph.node_count
    if graph.indptr.dtype != np.int64 or graph.indices.dtype != np.int32 or graph.edge_weights.dtype != np.int64:
        raise AssertionError("CSR arrays do not use the documented int64/int32/int64 types")
    if len(graph.indptr) != n + 1 or graph.indptr[0] != 0 or graph.indptr[-1] != len(graph.indices):
        raise AssertionError("CSR offsets are malformed")
    if np.any(np.diff(graph.indptr) < 0) or np.any(graph.indices < 0) or np.any(graph.indices >= n):
        raise AssertionError("CSR contains invalid offsets or neighbor indices")
    if len(graph.edge_weights) != len(graph.indices) or np.any(graph.edge_weights <= 0):
        raise AssertionError("CSR edge weights are malformed")
    row_ids = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.indptr))
    if len(row_ids):
        if np.any(graph.node_types[row_ids] == graph.node_types[graph.indices]):
            raise AssertionError("A bipartite edge connects nodes in the same namespace")
        forward = np.rec.fromarrays([row_ids, graph.indices.astype(np.int64), graph.edge_weights], names="a,b,w")
        reverse = np.rec.fromarrays([graph.indices.astype(np.int64), row_ids, graph.edge_weights], names="a,b,w")
        if not np.array_equal(np.sort(forward, order=["a", "b"]), np.sort(reverse, order=["a", "b"])):
            raise AssertionError("CSR adjacency entries are not reciprocal with matching encounter weights")
    provider_nodes = np.flatnonzero(graph.node_types == 0)
    patient_nodes = np.flatnonzero(graph.node_types == 1)
    return {
        "valid": True,
        "provider_nodes": len(provider_nodes),
        "patient_nodes": len(patient_nodes),
        "node_count": n,
        "unique_bipartite_edges": graph.unique_edges,
        "adjacency_entries": len(graph.indices),
        "isolated_nodes": int(np.count_nonzero(np.diff(graph.indptr) == 0)),
        "reciprocal_edges": len(graph.indices) == 2 * graph.unique_edges,
        "all_edges_cross_namespaces": True,
    }


def connected_components_python(indptr: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(indptr) - 1
    labels = np.full(n, -1, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    sizes: list[int] = []
    component = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        head = 0
        tail = 1
        queue[0] = start
        labels[start] = component
        while head < tail:
            node = queue[head]
            head += 1
            for position in range(indptr[node], indptr[node + 1]):
                neighbor = indices[position]
                if labels[neighbor] < 0:
                    labels[neighbor] = component
                    queue[tail] = neighbor
                    tail += 1
        sizes.append(tail)
        component += 1
    return labels, np.asarray(sizes, dtype=np.int64)


@njit
def connected_components_numba(indptr: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(indptr) - 1
    labels = np.full(n, -1, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    sizes = np.zeros(n, dtype=np.int64)
    component = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        head = 0
        tail = 1
        queue[0] = start
        labels[start] = component
        while head < tail:
            node = queue[head]
            head += 1
            for position in range(indptr[node], indptr[node + 1]):
                neighbor = indices[position]
                if labels[neighbor] < 0:
                    labels[neighbor] = component
                    queue[tail] = neighbor
                    tail += 1
        sizes[component] = tail
        component += 1
    return labels, sizes[:component]


def _component_node_counts(
    labels: np.ndarray,
    node_types: np.ndarray,
    component_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    provider_counts = np.bincount(labels[node_types == 0], minlength=component_count).astype(np.int64)
    patient_counts = np.bincount(labels[node_types == 1], minlength=component_count).astype(np.int64)
    return provider_counts, patient_counts


def provider_summaries_python(
    indptr: np.ndarray,
    indices: np.ndarray,
    edge_weights: np.ndarray,
    provider_count: int,
    component_labels: np.ndarray,
    component_sizes: np.ndarray,
    component_provider_counts: np.ndarray,
    component_patient_counts: np.ndarray,
) -> tuple[np.ndarray, ...]:
    unique_patients = np.zeros(provider_count, dtype=np.int64)
    encounters = np.zeros(provider_count, dtype=np.int64)
    shared_patients = np.zeros(provider_count, dtype=np.int64)
    peer_provider_counts = np.zeros(provider_count, dtype=np.int64)
    mean_patient_degree = np.zeros(provider_count, dtype=np.float64)
    max_patient_degree = np.zeros(provider_count, dtype=np.int64)
    component_size = np.zeros(provider_count, dtype=np.int64)
    provider_count_in_component = np.zeros(provider_count, dtype=np.int64)
    patient_count_in_component = np.zeros(provider_count, dtype=np.int64)
    for provider in range(provider_count):
        start, stop = int(indptr[provider]), int(indptr[provider + 1])
        unique_patients[provider] = stop - start
        encounters[provider] = int(np.sum(edge_weights[start:stop], dtype=np.int64))
        peers: set[int] = set()
        degree_total = 0
        max_degree = 0
        for position in range(start, stop):
            patient = int(indices[position])
            patient_start, patient_stop = int(indptr[patient]), int(indptr[patient + 1])
            patient_degree = patient_stop - patient_start
            degree_total += patient_degree
            max_degree = max(max_degree, patient_degree)
            if patient_degree > 1:
                shared_patients[provider] += 1
            for other_position in range(patient_start, patient_stop):
                other = int(indices[other_position])
                if other != provider:
                    peers.add(other)
        peer_provider_counts[provider] = len(peers)
        mean_patient_degree[provider] = degree_total / (stop - start) if stop > start else 0.0
        max_patient_degree[provider] = max_degree
        component = int(component_labels[provider])
        component_size[provider] = int(component_sizes[component])
        provider_count_in_component[provider] = int(component_provider_counts[component])
        patient_count_in_component[provider] = int(component_patient_counts[component])
    return (
        unique_patients, encounters, shared_patients, peer_provider_counts,
        mean_patient_degree, max_patient_degree, component_size,
        provider_count_in_component, patient_count_in_component,
    )


@njit
def provider_summaries_numba_serial(
    indptr: np.ndarray,
    indices: np.ndarray,
    edge_weights: np.ndarray,
    provider_count: int,
    component_labels: np.ndarray,
    component_sizes: np.ndarray,
    component_provider_counts: np.ndarray,
    component_patient_counts: np.ndarray,
) -> tuple[np.ndarray, ...]:
    unique_patients = np.zeros(provider_count, dtype=np.int64)
    encounters = np.zeros(provider_count, dtype=np.int64)
    shared_patients = np.zeros(provider_count, dtype=np.int64)
    peer_provider_counts = np.zeros(provider_count, dtype=np.int64)
    mean_patient_degree = np.zeros(provider_count, dtype=np.float64)
    max_patient_degree = np.zeros(provider_count, dtype=np.int64)
    component_size = np.zeros(provider_count, dtype=np.int64)
    provider_count_in_component = np.zeros(provider_count, dtype=np.int64)
    patient_count_in_component = np.zeros(provider_count, dtype=np.int64)
    for provider in range(provider_count):
        start, stop = indptr[provider], indptr[provider + 1]
        degree = stop - start
        unique_patients[provider] = degree
        peer_seen = np.zeros(provider_count, dtype=np.uint8)
        encounters_for_provider = 0
        degree_total = 0
        max_degree = 0
        shared_count = 0
        for position in range(start, stop):
            patient = indices[position]
            patient_start, patient_stop = indptr[patient], indptr[patient + 1]
            patient_degree = patient_stop - patient_start
            encounters_for_provider += edge_weights[position]
            degree_total += patient_degree
            if patient_degree > max_degree:
                max_degree = patient_degree
            if patient_degree > 1:
                shared_count += 1
            for other_position in range(patient_start, patient_stop):
                other = indices[other_position]
                if other < provider_count and other != provider:
                    peer_seen[other] = 1
        peer_count = 0
        for other in range(provider_count):
            peer_count += peer_seen[other]
        encounters[provider] = encounters_for_provider
        shared_patients[provider] = shared_count
        peer_provider_counts[provider] = peer_count
        mean_patient_degree[provider] = degree_total / degree if degree > 0 else 0.0
        max_patient_degree[provider] = max_degree
        component = component_labels[provider]
        component_size[provider] = component_sizes[component]
        provider_count_in_component[provider] = component_provider_counts[component]
        patient_count_in_component[provider] = component_patient_counts[component]
    return (
        unique_patients, encounters, shared_patients, peer_provider_counts,
        mean_patient_degree, max_patient_degree, component_size,
        provider_count_in_component, patient_count_in_component,
    )


@njit(parallel=True)
def provider_summaries_parallel(
    indptr: np.ndarray,
    indices: np.ndarray,
    edge_weights: np.ndarray,
    provider_count: int,
    component_labels: np.ndarray,
    component_sizes: np.ndarray,
    component_provider_counts: np.ndarray,
    component_patient_counts: np.ndarray,
) -> tuple[np.ndarray, ...]:
    unique_patients = np.zeros(provider_count, dtype=np.int64)
    encounters = np.zeros(provider_count, dtype=np.int64)
    shared_patients = np.zeros(provider_count, dtype=np.int64)
    peer_provider_counts = np.zeros(provider_count, dtype=np.int64)
    mean_patient_degree = np.zeros(provider_count, dtype=np.float64)
    max_patient_degree = np.zeros(provider_count, dtype=np.int64)
    component_size = np.zeros(provider_count, dtype=np.int64)
    provider_count_in_component = np.zeros(provider_count, dtype=np.int64)
    patient_count_in_component = np.zeros(provider_count, dtype=np.int64)
    for provider in prange(provider_count):
        start, stop = indptr[provider], indptr[provider + 1]
        degree = stop - start
        unique_patients[provider] = degree
        peer_seen = np.zeros(provider_count, dtype=np.uint8)
        encounters_for_provider = 0
        degree_total = 0
        max_degree = 0
        shared_count = 0
        for position in range(start, stop):
            patient = indices[position]
            patient_start, patient_stop = indptr[patient], indptr[patient + 1]
            patient_degree = patient_stop - patient_start
            encounters_for_provider += edge_weights[position]
            degree_total += patient_degree
            if patient_degree > max_degree:
                max_degree = patient_degree
            if patient_degree > 1:
                shared_count += 1
            for other_position in range(patient_start, patient_stop):
                other = indices[other_position]
                if other < provider_count and other != provider:
                    peer_seen[other] = 1
        peer_count = 0
        for other in range(provider_count):
            peer_count += peer_seen[other]
        encounters[provider] = encounters_for_provider
        shared_patients[provider] = shared_count
        peer_provider_counts[provider] = peer_count
        mean_patient_degree[provider] = degree_total / degree if degree > 0 else 0.0
        max_patient_degree[provider] = max_degree
        component = component_labels[provider]
        component_size[provider] = component_sizes[component]
        provider_count_in_component[provider] = component_provider_counts[component]
        patient_count_in_component[provider] = component_patient_counts[component]
    return (
        unique_patients, encounters, shared_patients, peer_provider_counts,
        mean_patient_degree, max_patient_degree, component_size,
        provider_count_in_component, patient_count_in_component,
    )


PROVIDER_SUMMARY_FIELDS = (
    "graph_degree", "encounter_count", "shared_patient_count", "peer_provider_count",
    "mean_patient_degree", "max_patient_degree", "component_size",
    "provider_count_in_component", "patient_count_in_component",
)


def build_provider_summary_frame(
    graph: BipartiteCSR,
    labels: np.ndarray,
    component_sizes: np.ndarray,
    summaries: tuple[np.ndarray, ...],
    component_provider_counts: np.ndarray,
    component_patient_counts: np.ndarray,
) -> pd.DataFrame:
    frame = pd.DataFrame({"provider_id": graph.provider_ids})
    for name, values in zip(PROVIDER_SUMMARY_FIELDS, summaries, strict=True):
        frame[name] = values
    frame["shared_patient_ratio"] = np.divide(
        frame["shared_patient_count"].to_numpy(dtype=np.float64),
        frame["graph_degree"].to_numpy(dtype=np.float64),
        out=np.zeros(len(frame), dtype=np.float64),
        where=frame["graph_degree"].to_numpy() > 0,
    )
    frame["component_id"] = labels[:graph.provider_count]
    frame["component_provider_count"] = component_provider_counts[frame["component_id"].to_numpy(dtype=np.int64)]
    frame["component_patient_count"] = component_patient_counts[frame["component_id"].to_numpy(dtype=np.int64)]
    return frame


def shared_patient_pair_counts(
    graph: BipartiteCSR,
    max_patient_degree: int = 200,
    max_pair_expansions: int = 2_000_000,
) -> tuple[pd.DataFrame, dict[str, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    skipped_patients = 0
    skipped_expansions = 0
    expansions = 0
    for patient_node in range(graph.provider_count, graph.node_count):
        start, stop = int(graph.indptr[patient_node]), int(graph.indptr[patient_node + 1])
        neighbors = graph.indices[start:stop]
        degree = len(neighbors)
        if degree < 2:
            continue
        expected = degree * (degree - 1) // 2
        if degree > max_patient_degree or expansions + expected > max_pair_expansions:
            skipped_patients += 1
            skipped_expansions += expected
            continue
        provider_indices = [int(v) for v in neighbors]
        for left, right in combinations(provider_indices, 2):
            key = (left, right) if left < right else (right, left)
            counts[key] += 1
        expansions += expected
    rows = [
        {"provider_id_a": graph.provider_ids[a], "provider_id_b": graph.provider_ids[b], "shared_patient_count": value}
        for (a, b), value in sorted(counts.items())
    ]
    return pd.DataFrame(rows, columns=["provider_id_a", "provider_id_b", "shared_patient_count"]), {
        "provider_pairs_with_shared_patients": len(rows),
        "pair_expansions_processed": expansions,
        "patients_skipped_by_pair_expansion_bound": skipped_patients,
        "pair_expansions_skipped": skipped_expansions,
        "max_patient_degree_for_pair_expansion": max_patient_degree,
        "max_pair_expansions": max_pair_expansions,
    }


def graph_arrays_for_storage(graph: BipartiteCSR, labels: np.ndarray) -> dict[str, np.ndarray]:
    return {**graph.numeric_arrays(), "component_labels": labels.astype(np.int64, copy=False)}


def provider_feature_records(frame: pd.DataFrame, provider_map: dict[str, int]) -> tuple[np.ndarray, dict[str, int]]:
    required = {"provider_id", "claim_line_count", "claim_count", "total_billed_cents", *PROVIDER_SUMMARY_FIELDS, "shared_patient_ratio"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Provider feature frame is missing fields: {sorted(missing)}")
    dtype = np.dtype([
        ("provider", "<i4"), ("claim_line_count", "<i8"), ("claim_count", "<i8"),
        ("total_billed_cents", "<i8"), ("graph_degree", "<i8"), ("encounter_count", "<i8"),
        ("shared_patient_count", "<i8"), ("shared_patient_ratio", "<f8"),
        ("peer_provider_count", "<i8"), ("mean_patient_degree", "<f8"), ("max_patient_degree", "<i8"),
        ("component_size", "<i8"), ("provider_count_in_component", "<i8"),
        ("patient_count_in_component", "<i8"),
    ])
    result = np.zeros(len(frame), dtype=dtype)
    result["provider"] = frame["provider_id"].astype(str).map(provider_map).to_numpy(dtype=np.int32)
    for column in ("claim_line_count", "claim_count", "total_billed_cents", "graph_degree", "encounter_count", "shared_patient_count", "peer_provider_count", "max_patient_degree", "component_size", "provider_count_in_component", "patient_count_in_component"):
        field = "graph_degree" if column == "graph_degree" else column
        result[field] = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=np.int64)
    result["shared_patient_ratio"] = pd.to_numeric(frame["shared_patient_ratio"], errors="raise").to_numpy(dtype=np.float64)
    result["mean_patient_degree"] = pd.to_numeric(frame["mean_patient_degree"], errors="raise").to_numpy(dtype=np.float64)
    return result, provider_map
