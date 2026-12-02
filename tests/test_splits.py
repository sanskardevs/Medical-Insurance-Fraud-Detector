"""Split integrity and group leakage checks."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class SplitTests(unittest.TestCase):
    def test_d01_provider_groups_are_exclusive_and_test_is_unlabeled(self) -> None:
        split = pd.read_csv(ROOT / "data/splits/D01_labeled_provider_splits.csv")
        test = pd.read_csv(ROOT / "data/splits/D01_unlabeled_test_claims.csv")
        self.assertEqual(set(split["partition"]), {"train", "validation", "test"})
        self.assertTrue(split["provider_id"].is_unique)
        self.assertEqual(set(test["partition"]), {"original_unlabeled_test"})
        self.assertTrue(test["potential_fraud"].isna().all())

    def test_synthetic_chronological_and_provider_holdout_manifests(self) -> None:
        for name in ("pilot", "main", "external_validation"):
            base = ROOT / "data/splits" / name
            chron = pd.read_csv(ROOT / "data/splits" / f"{name}_chronological_claims.csv")
            hold = pd.read_csv(ROOT / "data/splits" / f"{name}_provider_holdout_claims.csv")
            provider = pd.read_csv(ROOT / "data/splits" / f"{name}_provider_groups.csv")
            self.assertEqual(set(chron["partition"]), {"train", "validation", "test"})
            self.assertEqual(set(hold["provider_group_partition"]), {"train", "validation", "test"})
            self.assertTrue(provider["provider_id"].is_unique)
            ring_labels = pd.read_parquet(ROOT / "data/labels" / f"SYNTH_{name.upper()}" / "billing_ring_labels.parquet")
            grouped_rings = ring_labels.merge(provider, on="provider_id", validate="one_to_one")
            self.assertTrue((grouped_rings.groupby("ring_id")["partition"].nunique() == 1).all())
            self.assertTrue((base.with_name(f"{name}_split_summary.csv")).exists())
            labels = pd.read_parquet(ROOT / "data/labels" / f"SYNTH_{name.upper()}" / "duplicate_truth.parquet")
            split_map = chron.set_index("claim_id")["partition"].to_dict()
            for row in labels.itertuples(index=False):
                self.assertEqual(split_map[row.source_claim_id], split_map[row.duplicate_claim_id])


if __name__ == "__main__":
    unittest.main()
