"""Fixture tests for source-local CSR graphs and connected components."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from payer_audit.graph import (
    build_bipartite_csr,
    connected_components_numba,
    connected_components_python,
    shared_patient_pair_counts,
    validate_bipartite_csr,
)


ROOT = Path(__file__).resolve().parents[1]


class BipartiteGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.edges = pd.read_csv(ROOT / "data/processed/graph_track/fixtures/provider_patient_edges.csv")
        cls.expected = json.loads((ROOT / "data/labels/GRAPH_FIXTURES/expected_graph_structure.json").read_text())
        cls.providers = ["FIX-P01", "FIX-P02", "FIX-P03", "FIX-P04", "FIX-P05", "FIX-P06"]
        cls.patients = ["FIX-B01", "FIX-B02", "FIX-B03", "FIX-B04", "FIX-B05"]
        cls.graph = build_bipartite_csr(cls.edges, cls.providers, cls.patients)

    def test_csr_offsets_reciprocity_and_cross_namespace_edges(self) -> None:
        result = validate_bipartite_csr(self.graph)
        self.assertTrue(result["valid"])
        self.assertEqual(result["provider_nodes"], 6)
        self.assertEqual(result["patient_nodes"], 5)
        self.assertEqual(result["node_count"], 11)
        self.assertEqual(result["unique_bipartite_edges"], 6)
        self.assertEqual(result["adjacency_entries"], 12)
        self.assertTrue(result["all_edges_cross_namespaces"])
        self.assertEqual(result["isolated_nodes"], 2)

    def test_duplicate_edge_is_deduplicated_and_encounters_are_preserved(self) -> None:
        provider = self.graph.provider_ids.index("FIX-P01")
        patient = self.graph.provider_count + self.graph.patient_ids.index("FIX-B01")
        start, stop = self.graph.indptr[provider:provider + 2]
        matches = np.flatnonzero(self.graph.indices[start:stop] == patient)
        self.assertEqual(len(matches), 1)
        self.assertEqual(int(self.graph.edge_weights[start + matches[0]]), 2)

    def test_python_and_numba_bfs_match_fixture_components_and_isolates(self) -> None:
        python_labels, python_sizes = connected_components_python(self.graph.indptr, self.graph.indices)
        numba_labels, numba_sizes = connected_components_numba(self.graph.indptr, self.graph.indices)
        self.assertTrue(np.array_equal(python_labels, numba_labels))
        self.assertTrue(np.array_equal(python_sizes, numba_sizes))
        self.assertEqual(sorted(python_sizes.tolist()), [1, 1, 2, 3, 4])
        components: dict[int, set[str]] = {}
        for index, label in enumerate(python_labels):
            if index < self.graph.provider_count:
                name = self.graph.provider_ids[index]
            else:
                name = self.graph.patient_ids[index - self.graph.provider_count]
            components.setdefault(int(label), set()).add(name)
        observed = {frozenset(values) for values in components.values() if len(values) > 1}
        expected = {frozenset(values) for values in self.expected["connected_components"]}
        self.assertEqual(observed, expected)

    def test_empty_edge_set_keeps_isolated_nodes(self) -> None:
        empty = pd.DataFrame(columns=["provider_id", "patient_id", "service_count"])
        graph = build_bipartite_csr(empty, ["P0", "P1"], ["B0"])
        labels, sizes = connected_components_numba(graph.indptr, graph.indices)
        self.assertEqual(graph.unique_edges, 0)
        self.assertEqual(graph.node_count, 3)
        self.assertEqual(sorted(sizes.tolist()), [1, 1, 1])
        self.assertTrue(np.all(labels >= 0))

    def test_shared_patient_pairs_are_counted_without_ring_labels(self) -> None:
        pairs, metadata = shared_patient_pair_counts(self.graph)
        match = pairs.loc[
            pairs["provider_id_a"].eq("FIX-P01") & pairs["provider_id_b"].eq("FIX-P02"),
            "shared_patient_count",
        ]
        self.assertEqual(match.tolist(), [1])
        self.assertGreaterEqual(metadata["provider_pairs_with_shared_patients"], 2)
        self.assertNotIn("ring_id", pairs.columns)

    def test_repeated_input_edges_keep_distinct_edge_weights(self) -> None:
        duplicate = pd.concat([self.edges, self.edges.iloc[[0]]], ignore_index=True)
        graph = build_bipartite_csr(duplicate, self.providers, self.patients)
        provider = graph.provider_ids.index("FIX-P01")
        patient = graph.provider_count + graph.patient_ids.index("FIX-B01")
        start, stop = graph.indptr[provider:provider + 2]
        where = np.flatnonzero(graph.indices[start:stop] == patient)
        self.assertEqual(len(where), 1)
        self.assertEqual(int(graph.edge_weights[start + where[0]]), 3)


if __name__ == "__main__":
    unittest.main()
