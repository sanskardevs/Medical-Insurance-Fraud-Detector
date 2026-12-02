"""Contract checks for the acquired, source-separated normalized tables."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class NormalizationTests(unittest.TestCase):
    def test_d01_train_test_claim_counts_and_provider_label_scope(self) -> None:
        train_parts = sorted((ROOT / "data/interim/D01/train/claims").glob("*.parquet"))
        test_parts = sorted((ROOT / "data/interim/D01/test/claims").glob("*.parquet"))
        train_rows = sum(len(pd.read_parquet(path, columns=["claim_id"])) for path in train_parts)
        test_rows = sum(len(pd.read_parquet(path, columns=["claim_id"])) for path in test_parts)
        labels = pd.read_parquet(ROOT / "data/labels/D01/provider_labels_train.parquet")
        self.assertEqual(train_rows, 558_211)
        self.assertEqual(test_rows, 135_392)
        self.assertEqual(int(labels["potential_fraud"].sum()), 506)
        self.assertEqual(int((labels["potential_fraud"] == 0).sum()), 4_904)
        self.assertFalse((ROOT / "data/interim/D01/train/claim_labels.parquet").exists())

    def test_d01_procedure_slots_are_not_claim_lines(self) -> None:
        self.assertFalse((ROOT / "data/interim/D01/train/claim_lines.parquet").exists())
        part = next((ROOT / "data/interim/D01/train/procedure_slots").glob("*.parquet"))
        frame = pd.read_parquet(part)
        self.assertIn("ICD-9-CM procedure", frame["code_system"].iloc[0])
        self.assertTrue(frame["procedure_code"].dtype.name in {"string", "object"})

    def test_d07_and_d08_remain_separate_and_retain_label_provenance(self) -> None:
        d07 = pd.read_parquet(ROOT / "data/interim/D07/claim_lines.parquet")
        d08 = pd.read_parquet(ROOT / "data/interim/D08/claim_lines.parquet")
        d07_labels = pd.read_parquet(ROOT / "data/labels/D07/claim_labels.parquet")
        d08_labels = pd.read_parquet(ROOT / "data/labels/D08/claim_labels.parquet")
        self.assertEqual(len(d07), 65_190)
        self.assertEqual(len(d08), 12_845)
        self.assertEqual(int(d07_labels["is_fraud"].sum()), 1_513)
        self.assertEqual(int(d08_labels["is_fraud"].sum()), 647)
        self.assertFalse((d07_labels["fraud_scheme"] == "phantom_billing").any())
        self.assertTrue(d08["complexity_feature_asof"].isna().all())
        self.assertTrue(d07["billed_amt"].notna().all())
        self.assertTrue(d08["billed_amt"].notna().all())

    def test_d05_fy2023_versions_and_code_strings_are_present(self) -> None:
        files = sorted((ROOT / "data/interim/D05").rglob("*.parquet"))
        self.assertEqual(len(files), 6)
        for path in files:
            frame = pd.read_parquet(path)
            self.assertTrue(frame["code_version"].eq("FY2023").all())
            if "code" in frame:
                self.assertTrue(frame["code"].dtype.name in {"string", "object"})


if __name__ == "__main__":
    unittest.main()
