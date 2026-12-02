"""Reproducibility and scenario shape checks for Track C."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd
import yaml

from payer_audit.data.generator import _base_tables

ROOT = Path(__file__).resolve().parents[1]


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = yaml.safe_load((ROOT / "configs/generation.yaml").read_text(encoding="utf-8"))

    def _small(self, seed: int = 42):
        settings = dict(self.config["profiles"]["pilot"])
        settings.update(claims=2_000, patients=1_000, providers=100, seed=seed, dataset_id=f"TEST_{seed}")
        return _base_tables(settings)

    def test_same_seed_reproduces_claims_and_truth(self) -> None:
        left, right = self._small(), self._small()
        for table in ("claim_lines", "claim_labels", "service_occurrence_truth"):
            pd.testing.assert_frame_equal(left["tables"][table], right["tables"][table])

    def test_different_seed_changes_generated_records(self) -> None:
        left, right = self._small(42), self._small(43)
        self.assertFalse(left["tables"]["claim_lines"].equals(right["tables"]["claim_lines"]))

    def test_configured_scenario_counts_are_exact_at_pilot_size(self) -> None:
        result = self._small()
        counts = result["metadata"]["scenario_counts"]
        self.assertEqual(counts, {"upcoding": 40, "phantom_billing": 35, "duplicate_billing": 15, "billing_ring_related": 10})
        labels = result["tables"]["claim_labels"]
        self.assertEqual(int(labels["is_fraud"].sum()), 100)


if __name__ == "__main__":
    unittest.main()
