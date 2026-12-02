"""Integration contracts for Unit III source, split, output and dispatch behavior."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from payer_audit.vectorized import provider_procedure_matrices  # noqa: E402
from run_pipeline import build_dispatch_plan  # noqa: E402
from run_unit3_vectorized import _load_chronological_lines, _load_profile  # noqa: E402


class ProviderProcedureMatrixTests(unittest.TestCase):
    def _aggregates(self) -> pd.DataFrame:
        return pd.DataFrame({
            "source": ["SYNTH"] * 5,
            "provider_id": ["P1", "P1", "P2", "P3", "P1"],
            "specialty": ["FM", "FM", "FM", "FM", "IM"],
            "service_year": [2025, 2025, 2025, 2025, 2025],
            "setting": ["office", "office", "office", "office", "office"],
            "cpt_code": ["DEMO-001", "DEMO-002", "DEMO-001", "DEMO-001", "DEMO-001"],
            "total_billed_cents": [30000, 20000, 50000, 70000, 30000],
            "service_units": [3, 2, 5, 7, 3],
            "line_count": [2, 1, 1, 1, 1],
            "charge_per_service": [100.0, 100.0, 100.0, 100.0, 100.0],
        })

    def test_each_specialty_year_setting_is_a_separate_matrix(self) -> None:
        matrices = provider_procedure_matrices(self._aggregates())
        self.assertEqual(len(matrices), 2)
        fm = next(item for item in matrices if item["specialty"] == "FM")
        self.assertEqual(fm["shape"], [3, 2])
        self.assertEqual(fm["provider_ids"].tolist(), ["P1", "P2", "P3"])
        self.assertEqual(fm["procedure_codes"].tolist(), ["DEMO-001", "DEMO-002"])
        self.assertAlmostEqual(fm["charge_per_service"][0, 0], 100.0)
        self.assertTrue(np.isnan(fm["charge_per_service"][1, 1]))
        self.assertFalse(fm["support_mask"][1, 1])
        self.assertEqual(fm["observed_cells"], 4)
        self.assertEqual(fm["missing_cells"], 2)
        self.assertEqual(fm["density"], 4 / 6)
        self.assertEqual(fm["itemsize"], 8)

    def test_integer_cents_weight_service_units_not_individual_line_ratios(self) -> None:
        from payer_audit.vectorized import segmented_charge_aggregate

        # $100/1 unit and $120/3 units combine to $55 per service, not $80.
        values = segmented_charge_aggregate([0, 0], [10000, 12000], [1, 3])
        self.assertAlmostEqual(values.loc[0, "charge_per_service"], 55.0)


class Unit3RealDataAndPipelineTests(unittest.TestCase):
    def test_chronological_training_period_precedes_validation_and_test(self) -> None:
        lines, _ = _load_profile("main")
        tagged = _load_chronological_lines("main", lines)
        dates = tagged.groupby("partition")["service_date"].agg(["min", "max"])
        train_end = dates.loc["train", "max"]
        self.assertLess(train_end, dates.loc["validation", "min"])
        self.assertLess(dates.loc["validation", "max"], dates.loc["test", "min"])
        self.assertEqual(str(dates.loc["train", "max"].date()), "2025-05-31")

    def test_operational_scores_keep_labels_separate(self) -> None:
        path = ROOT / "data/processed/unit3/main/divergence_scores/historical_claim_lines_test.parquet"
        if not path.is_file():
            self.skipTest("Main Unit III execution has not run yet.")
        scores = pd.read_parquet(path)
        self.assertNotIn("is_upcoding", scores.columns)
        self.assertNotIn("is_phantom_billing", scores.columns)
        self.assertNotIn("primary_scenario", scores.columns)
        self.assertTrue(scores["source"].eq("SYNTH").all())
        self.assertTrue(scores["reference_provenance"].str.contains("train partition only").all())

    def test_phase4_artifacts_are_unchanged_by_unit3(self) -> None:
        path = ROOT / "reports/phase5/preservation_verification.json"
        if not path.is_file():
            self.skipTest("Unit III preservation check has not run yet.")
        verification = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(verification["phase1_through_phase4_data_models_reports_and_reference_files_unchanged"])
        self.assertEqual(verification["missing_previous_protected_files"], [])
        self.assertEqual(verification["changed_previous_protected_files"], [])

    def test_unit3_dispatch_does_not_start_unit2_or_retrain_models(self) -> None:
        plan = build_dispatch_plan("3", "main", python="/python")
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["unit"], 3)
        if plan[0]["kind"] == "execute":
            self.assertIn("run_unit3_vectorized.py", plan[0]["command"][1])
            self.assertNotIn("run_unit2", " ".join(plan[0]["command"]))
        else:
            self.assertTrue(plan[0]["validation"]["verified"])

    def test_all_recognizes_units_one_through_five_and_reuses_completed_outputs(self) -> None:
        plan = build_dispatch_plan("all", "pilot", python="/python")
        self.assertEqual(set(row["unit"] for row in plan), {1, 2, 3, 4, 5})
        unit2 = next(row for row in plan if row["unit"] == 2)
        self.assertIn("reuse_files", unit2)
        self.assertNotIn("command", unit2)
        unit3 = next(row for row in plan if row["unit"] == 3)
        self.assertIn("reuse_files", unit3)
        self.assertTrue(unit2["validation"]["verified"])
        self.assertTrue(unit3["validation"]["verified"])
        unit4 = [row for row in plan if row["unit"] == 4]
        if len(unit4) == 1 and "reuse_files" in unit4[0]:
            self.assertNotIn("command", unit4[0])
        else:
            commands = " ".join(" ".join(row.get("command", [])) for row in unit4)
            self.assertIn("run_unit4_graph.py", commands)
            self.assertIn("run_unit4_storage.py", commands)
        self.assertTrue(any(row["unit"] == 5 for row in plan))


if __name__ == "__main__":
    unittest.main()
