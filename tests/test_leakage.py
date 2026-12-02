"""Guard feature contracts, point-in-time fields and label separation."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from payer_audit.data.contracts import assert_no_truth_leakage

ROOT = Path(__file__).resolve().parents[1]


class LeakageTests(unittest.TestCase):
    def test_model_features_have_no_truth_fields(self) -> None:
        features = pd.read_parquet(ROOT / "data/synthetic/main/model_features.parquet")
        assert_no_truth_leakage(features.columns.tolist())
        labels = pd.read_parquet(ROOT / "data/labels/SYNTH_MAIN/claim_labels.parquet")
        self.assertNotIn("is_fraud", features.columns)
        self.assertIn("is_fraud", labels.columns)

    def test_complexity_feature_asof_precedes_every_service(self) -> None:
        lines = pd.read_parquet(ROOT / "data/synthetic/main/claim_lines.parquet", columns=["service_date", "complexity_feature_asof"])
        self.assertTrue((pd.to_datetime(lines["complexity_feature_asof"]) < pd.to_datetime(lines["service_date"])).all())

    def test_d08_feature_timestamp_remains_unknown(self) -> None:
        lines = pd.read_parquet(ROOT / "data/interim/D08/claim_lines.parquet")
        self.assertTrue(lines["complexity_feature_asof"].isna().all())
        self.assertTrue(lines["complexity_availability"].str.contains("No source as-of timestamp").all())


if __name__ == "__main__":
    unittest.main()
