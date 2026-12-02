"""Numerical parity and pipeline checks for Unit IV parallel features."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import numba

from payer_audit.graph import (
    _component_node_counts,
    build_bipartite_csr,
    build_provider_summary_frame,
    connected_components_numba,
    provider_summaries_numba_serial,
    provider_summaries_parallel,
    provider_summaries_python,
)
from run_pipeline import build_dispatch_plan


ROOT = Path(__file__).resolve().parents[1]


class ProviderParallelSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        edges = pd.read_csv(ROOT / "data/processed/graph_track/fixtures/provider_patient_edges.csv")
        graph = build_bipartite_csr(
            edges,
            ["FIX-P01", "FIX-P02", "FIX-P03", "FIX-P04", "FIX-P05", "FIX-P06"],
            ["FIX-B01", "FIX-B02", "FIX-B03", "FIX-B04", "FIX-B05"],
        )
        labels, sizes = connected_components_numba(graph.indptr, graph.indices)
        provider_counts, patient_counts = _component_node_counts(labels, graph.node_types, len(sizes))
        cls.graph, cls.labels, cls.sizes = graph, labels, sizes
        cls.args = (
            graph.indptr, graph.indices, graph.edge_weights, graph.provider_count,
            labels, sizes, provider_counts, patient_counts,
        )

    def test_numba_serial_and_prange_outputs_match_python_reference(self) -> None:
        python = provider_summaries_python(*self.args)
        serial = provider_summaries_numba_serial(*self.args)
        parallel = provider_summaries_parallel(*self.args)
        self.assertEqual(len(python), 9)
        self.assertEqual(len(parallel[0]), self.graph.provider_count)
        for expected, actual in zip(python, serial, strict=True):
            self.assertTrue(np.allclose(expected, actual, rtol=1e-12, atol=1e-12))
        for expected, actual in zip(python, parallel, strict=True):
            self.assertTrue(np.allclose(expected, actual, rtol=1e-12, atol=1e-12))

    def test_shared_patient_features_and_isolates_are_observable_counts(self) -> None:
        summaries = provider_summaries_parallel(*self.args)
        features = build_provider_summary_frame(
            self.graph, self.labels, self.sizes, summaries,
            *_component_node_counts(self.labels, self.graph.node_types, len(self.sizes)),
        ).set_index("provider_id")
        self.assertEqual(int(features.loc["FIX-P01", "graph_degree"]), 1)
        self.assertEqual(int(features.loc["FIX-P01", "encounter_count"]), 2)
        self.assertEqual(int(features.loc["FIX-P01", "shared_patient_count"]), 1)
        self.assertEqual(int(features.loc["FIX-P01", "peer_provider_count"]), 1)
        self.assertEqual(float(features.loc["FIX-P04", "shared_patient_ratio"]), 0.0)

    def test_all_pipeline_reuses_completed_units_and_includes_unit_five(self) -> None:
        plan = build_dispatch_plan("all", "pilot", python="/python")
        self.assertEqual(set(row["unit"] for row in plan), {1, 2, 3, 4, 5})
        for unit in (1, 2, 3):
            step = next(row for row in plan if row["unit"] == unit)
            self.assertIn("reuse_files", step)
            self.assertTrue(step["validation"]["verified"])
        unit4 = [row for row in plan if row["unit"] == 4]
        commands = " ".join(" ".join(row.get("command", [])) for row in unit4)
        if len(unit4) == 1 and "reuse_files" in unit4[0]:
            self.assertNotIn("command", unit4[0])
        else:
            self.assertIn("run_unit4_graph.py", commands)
            self.assertIn("run_unit4_storage.py", commands)
        self.assertTrue(any(row["unit"] == 5 for row in plan))
        self.assertNotIn("run_unit2", commands)

    def test_historical_graph_outputs_are_train_only_and_label_free(self) -> None:
        summary = json.loads((ROOT / "data/processed/unit4/graph/main/graph_summary.json").read_text())
        historical = summary["historical_train_only"]
        self.assertTrue(historical["strictly_before_heldout"])
        self.assertEqual(historical["heldout_claim_ids_used"], 0)
        self.assertEqual(historical["future_edges_used"], 0)
        self.assertFalse(historical["ring_labels_or_hidden_truth_used"])
        features = pd.read_parquet(ROOT / historical["features_file"])
        self.assertTrue(features["input_label_fields"].eq(False).all())
        self.assertNotIn("ring_id", features.columns)

    def test_phase1_through_phase5_snapshot_verifies_unchanged(self) -> None:
        verification = json.loads((ROOT / "reports/phase6/preservation_verification.json").read_text())
        self.assertTrue(verification["phase1_through_phase5_files_unchanged"])
        self.assertEqual(verification["changed_protected_files"], [])
        self.assertEqual(verification["missing_previous_files"], [])


if __name__ == "__main__":
    unittest.main()
