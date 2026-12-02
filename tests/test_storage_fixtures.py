"""Round-trip checks for storage and graph/numerical fixture readiness."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from payer_audit.data.storage_fixtures import CLAIM_DTYPE, create_storage_smoke

ROOT = Path(__file__).resolve().parents[1]


class StorageFixtureTests(unittest.TestCase):
    def test_structured_dtype_size_and_memmap_hdf5_parquet_roundtrip(self) -> None:
        self.assertEqual(CLAIM_DTYPE.itemsize, 40)
        result = json.loads((ROOT / "data/storage/smoke/storage_smoke_summary.json").read_text())
        self.assertTrue(result["memmap_roundtrip_equal"])
        self.assertTrue(result["hdf5_roundtrip_equal"])
        self.assertTrue(result["parquet_roundtrip_schema_and_count_equal"])
        self.assertEqual(result["structured_flags_nonzero_count"], 0)

    def test_numerical_and_graph_fixtures_are_present(self) -> None:
        numerical = ROOT / "data/synthetic/numerical_fixtures"
        expected = pd.read_csv(numerical / "expected_group_summaries.csv")
        self.assertEqual(set(expected.loc[expected.expected_count == 0, "group_id"]), {1, 4})
        c_order = np.load(numerical / "provider_procedure_matrix_c_order.npy")
        f_order = np.load(numerical / "provider_procedure_matrix_f_order.npy")
        self.assertTrue(c_order.flags.c_contiguous)
        self.assertTrue(f_order.flags.f_contiguous)
        graph = json.loads((ROOT / "data/labels/GRAPH_FIXTURES/expected_graph_structure.json").read_text())
        self.assertEqual(graph["isolated_nodes"], ["FIX-P04", "FIX-B04"])

    def test_identifier_dictionaries_are_reversible(self) -> None:
        mapping = json.loads((ROOT / "data/storage/smoke/identifier_dictionaries.json").read_text())
        for kind in mapping["to_int"]:
            for identifier, integer in mapping["to_int"][kind].items():
                self.assertEqual(mapping["from_int"][kind][str(integer)], identifier)


if __name__ == "__main__":
    unittest.main()
