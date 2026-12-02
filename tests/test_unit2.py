"""Focused known-answer and integration checks for Phase 4 Unit II."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from payer_audit.anomaly import (  # noqa: E402
    EmpiricalPercentileMap,
    build_anomaly_pipelines,
    combine_anomaly_scores,
    oriented_anomaly_score,
)
from payer_audit.classifier import build_provider_classifiers  # noqa: E402
from payer_audit.evaluation import (  # noqa: E402
    aggregate_line_scores_to_claim,
    evaluate_binary_scores,
    select_f1_threshold,
)
from payer_audit.features import D01_FEATURE_COLUMNS, build_d01_provider_features  # noqa: E402
from payer_audit.preprocessing import build_preprocessor  # noqa: E402
from payer_audit.statistics import (  # noqa: E402
    REQUIRED_CHARGE_FORMULA,
    build_heldout_design,
    create_training_design,
    fit_charge_ols,
    predict_charge_ols,
    predict_from_saved_charge_artifact,
    serialize_charge_artifact,
)
from run_pipeline import build_dispatch_plan  # noqa: E402
from run_unit2_statistics import combine_observable_review_scores  # noqa: E402


def _trackc_rows() -> pd.DataFrame:
    rows = []
    for repeat, (specialty, code) in product(range(3), product(("Cardiology", "Primary"), ("DEMO-001", "DEMO-002"))):
        row_number = len(rows)
        rows.append({
            "source": "SYNTH",
            "claim_id": f"C{row_number // 2:03d}",
            "line_id": f"L{row_number:03d}",
            "provider_id": f"P{row_number % 5:02d}",
            "patient_id": f"B{row_number % 7:02d}",
            "service_date": "2025-04-10",
            "submission_date": "2025-04-15",
            "complexity_feature_asof": "2025-03-31",
            "specialty": specialty,
            "cpt_code": code,
            "patient_complexity": float((repeat + row_number) % 4),
            "billed_amt": float(100 + 20 * (specialty == "Cardiology") + 15 * (code == "DEMO-002") + repeat * 2 + row_number),
        })
    return pd.DataFrame(rows)


class Unit2FeatureTests(unittest.TestCase):
    def test_d01_features_aggregate_to_one_provider_and_keep_labels_out(self) -> None:
        claims = pd.DataFrame([
            {"source": "D01", "cohort": "train", "claim_id": "C1", "provider_id": "P1", "patient_id": "B1", "claim_start_date": "2009-01-04", "claim_end_date": "2009-01-05", "setting": "Inpatient", "reimbursed_amt": 100.0, "deductible_amt_paid": 10.0, "potential_fraud": 1},
            {"source": "D01", "cohort": "train", "claim_id": "C2", "provider_id": "P1", "patient_id": "B1", "claim_start_date": "2009-01-18", "claim_end_date": "2009-01-18", "setting": "outpatient", "reimbursed_amt": 200.0, "deductible_amt_paid": np.nan, "potential_fraud": 1},
            {"source": "D01", "cohort": "train", "claim_id": "C3", "provider_id": "P1", "patient_id": "B2", "claim_start_date": "2009-03-12", "claim_end_date": "2009-03-14", "setting": "inpatient", "reimbursed_amt": 300.0, "deductible_amt_paid": 30.0, "potential_fraud": 1},
            {"source": "D01", "cohort": "train", "claim_id": "C4", "provider_id": "P2", "patient_id": "B3", "claim_start_date": "2009-02-02", "claim_end_date": "2009-02-02", "setting": "outpatient", "reimbursed_amt": np.nan, "deductible_amt_paid": 5.0, "potential_fraud": 0},
        ])
        diagnoses = pd.DataFrame([
            {"source": "D01", "cohort": "train", "claim_id": "C1", "diagnosis_code": "001"},
            {"source": "D01", "cohort": "train", "claim_id": "C1", "diagnosis_code": "250"},
            {"source": "D01", "cohort": "train", "claim_id": "C2", "diagnosis_code": "001"},
            {"source": "D01", "cohort": "train", "claim_id": "C4", "diagnosis_code": "401"},
        ])
        procedures = pd.DataFrame([
            {"source": "D01", "cohort": "train", "claim_id": "C1", "procedure_code": "36.15"},
            {"source": "D01", "cohort": "train", "claim_id": "C1", "procedure_code": "36.15"},
            {"source": "D01", "cohort": "train", "claim_id": "C4", "procedure_code": "00.10"},
        ])
        result = build_d01_provider_features(claims, diagnoses, procedures)
        features = result.features.set_index("provider_id")
        self.assertEqual(len(features), 2)
        self.assertTrue(features.index.is_unique)
        self.assertNotIn("potential_fraud", features.columns)
        self.assertEqual(D01_FEATURE_COLUMNS, result.metadata["feature_columns"])
        self.assertEqual(int(features.loc["P1", "claim_count"]), 3)
        self.assertEqual(int(features.loc["P1", "unique_beneficiary_count"]), 2)
        self.assertEqual(float(features.loc["P1", "total_reimbursement_usd"]), 600.0)
        self.assertEqual(float(features.loc["P1", "mean_reimbursement_usd"]), 200.0)
        self.assertEqual(int(features.loc["P1", "diagnosis_slot_count"]), 3)
        self.assertEqual(int(features.loc["P1", "distinct_diagnosis_code_count"]), 2)
        self.assertEqual(int(features.loc["P1", "procedure_slot_count"]), 2)
        self.assertAlmostEqual(float(features.loc["P1", "deductible_missing_fraction"]), 1 / 3)
        self.assertGreater(float(features.loc["P1", "monthly_claim_volume_cv"]), 0)
        self.assertEqual(result.metadata["genuine_claim_lines_used"], False)
        self.assertIn("retrospective", result.metadata["prediction_type"])


class Unit2StatisticsTests(unittest.TestCase):
    def test_exact_formula_interaction_and_unknown_categories(self) -> None:
        self.assertEqual(REQUIRED_CHARGE_FORMULA, "billed_amt ~ C(specialty) * C(cpt_code) + patient_complexity")
        train = _trackc_rows()
        design = create_training_design(train)
        self.assertIn("Intercept", design.X_train.columns)
        self.assertTrue(any(":" in str(column) for column in design.X_train.columns))
        self.assertEqual(design.metadata["observed_training_specialty_code_pairs"], 4)
        unknown = train.iloc[[0]].copy()
        unknown["specialty"] = "Unseen specialty"
        _, status, _, handling = build_heldout_design(unknown, design.design_info, design.schema)
        self.assertEqual(status.iloc[0], "UNKNOWN_CATEGORY_UNSCORABLE")
        self.assertEqual(handling["unknown_category_rows"], 1)

    def test_ols_residual_diagnostics_and_json_artifact_reload(self) -> None:
        train = _trackc_rows()
        fit = fit_charge_ols(train, thread_limit=1)
        self.assertEqual(fit.metadata["formula"], REQUIRED_CHARGE_FORMULA)
        self.assertEqual(fit.metadata["matrix_rank"], fit.metadata["matrix_columns"])
        self.assertGreater(fit.metadata["residual_scale_training_sqrt_mse"], 0)
        self.assertIn("internally_studentized_training_residual", fit.training_predictions)
        heldout = train.iloc[:4].copy()
        direct, _ = predict_charge_ols(fit, heldout)
        with tempfile.TemporaryDirectory() as directory:
            artifact = serialize_charge_artifact(fit, Path(directory) / "charge.json")
            reloaded, _, _ = predict_from_saved_charge_artifact(artifact, heldout)
        np.testing.assert_allclose(reloaded, direct["expected_billed_amt"].to_numpy(), rtol=1e-9, atol=1e-8)

    def test_complexity_must_be_known_before_service(self) -> None:
        invalid = _trackc_rows().iloc[:1].copy()
        invalid["complexity_feature_asof"] = invalid["service_date"]
        with self.assertRaisesRegex(ValueError, "strictly before service"):
            create_training_design(invalid)

    def test_observable_combination_is_weighted_and_rejects_mismatched_inputs(self) -> None:
        combined = combine_observable_review_scores([1, 0], [0.2, 0.8])
        np.testing.assert_allclose(combined, [0.6, 0.4])
        with self.assertRaisesRegex(ValueError, "counts differ"):
            combine_observable_review_scores([1], [0.1, 0.2])


class Unit2PreprocessingAndModelTests(unittest.TestCase):
    def test_preprocessor_is_fit_on_training_rows_and_ignores_unseen_category(self) -> None:
        train = pd.DataFrame({"amount": [1.0, 3.0, np.nan], "kind": ["A", "B", "A"]})
        transform = build_preprocessor(["amount"], ["kind"])
        pipeline = Pipeline([("preprocessor", transform), ("model", LogisticRegression())])
        pipeline.fit(train, [0, 1, 0])
        fitted = pipeline.named_steps["preprocessor"]
        scaler = fitted.named_transformers_["numeric"].named_steps["scaler"]
        categories = fitted.named_transformers_["categorical"].named_steps["onehot"].categories_[0]
        self.assertAlmostEqual(float(scaler.mean_[0]), 2.0)
        self.assertEqual(set(categories), {"A", "B"})
        transformed = fitted.transform(pd.DataFrame({"amount": [100.0], "kind": ["NEW"]}))
        self.assertEqual(transformed.shape[1], 3)
        self.assertTrue(np.isfinite(transformed).all())

    def test_anomaly_scores_point_upward_for_obvious_outliers(self) -> None:
        train = pd.DataFrame({"x": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]})
        probe = pd.DataFrame({"x": [0.4, 10.0]})
        models = build_anomaly_pipelines(["x"], random_state=7, isolation_forest_n_estimators=40, lof_n_neighbors=3)
        for name, pipeline in models.items():
            pipeline.fit(train)
            scores = oriented_anomaly_score(pipeline, probe)
            self.assertGreater(scores[1], scores[0], name)
        self.assertTrue(models["lof_novelty"].named_steps["detector"].novelty)

    def test_validation_cdf_normalization_and_ensemble(self) -> None:
        normalizer = EmpiricalPercentileMap().fit([0.0, 1.0, 2.0, 3.0])
        mapped = normalizer.transform([0.0, 3.0])
        np.testing.assert_allclose(mapped, [0.25, 1.0])
        combined = combine_anomaly_scores([0.0, 3.0], [1.0, 2.0], normalizer, normalizer)
        np.testing.assert_allclose(combined["ensemble_score"], [0.375, 0.875])
        weighted = combine_anomaly_scores([0.0, 3.0], [1.0, 2.0], normalizer, normalizer,
                                          if_weight=0.25, lof_weight=0.75)
        np.testing.assert_allclose(weighted["ensemble_score"], [0.4375, 0.8125])

    def test_threshold_metrics_and_line_to_claim_aggregation(self) -> None:
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        selected = select_f1_threshold(labels, scores)
        self.assertEqual(selected["threshold"], 0.8)
        metrics = evaluate_binary_scores(labels, scores, threshold=selected["threshold"])
        self.assertEqual(metrics["confusion_matrix"], {"tn": 2, "fp": 0, "fn": 0, "tp": 2})
        self.assertEqual(metrics["average_precision"], 1.0)
        lines = pd.DataFrame({
            "source": ["D07", "D07", "D08"], "claim_id": ["C1", "C1", "C1"],
            "line_id": ["L1", "L2", "L1"], "score": [0.2, 0.9, 0.1], "positive": [0, 1, 0],
        })
        claims = aggregate_line_scores_to_claim(lines, score_column="score", label_column="positive")
        self.assertEqual(len(claims), 2)
        self.assertEqual(float(claims.loc[claims["source"].eq("D07"), "score"].iloc[0]), 0.9)
        self.assertEqual(int(claims.loc[claims["source"].eq("D07"), "positive"].iloc[0]), 1)

    def test_suggested_classifiers_use_only_blueprint_estimators(self) -> None:
        models = build_provider_classifiers(["x"], random_state=42)
        self.assertEqual(set(models), {"logistic_regression", "hist_gradient_boosting"})
        self.assertEqual(models["logistic_regression"].named_steps["classifier"].class_weight, "balanced")


class Unit2PipelineAndArtifactTests(unittest.TestCase):
    def test_configuration_and_dispatch_cover_implemented_units(self) -> None:
        config = yaml.safe_load((ROOT / "configs/unit2.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config["charge_model"]["formula"], REQUIRED_CHARGE_FORMULA)
        plan = build_dispatch_plan("all", "pilot", python="/python")
        self.assertEqual(set(step["unit"] for step in plan), {1, 2, 3, 4, 5})
        self.assertIn("reuse_files", plan[1])
        self.assertTrue(all("/python" in step.get("command", ["/python"])[0] for step in plan))
        unit3 = build_dispatch_plan("3", "pilot", python="/python")
        self.assertEqual(len(unit3), 1)
        if unit3[0]["kind"] == "reuse":
            self.assertTrue(unit3[0]["validation"]["verified"])
        else:
            self.assertIn("run_unit3_vectorized.py", unit3[0]["command"][1])
        unit4 = build_dispatch_plan("4", "pilot", python="/python")
        self.assertEqual({step["unit"] for step in unit4}, {4})
        if unit4[0]["kind"] == "reuse":
            self.assertTrue(unit4[0]["validation"]["verified"])
        else:
            self.assertEqual(len(unit4), 2)
            self.assertIn("run_unit4_graph.py", unit4[0]["command"][1])
            self.assertIn("run_unit4_storage.py", unit4[1]["command"][1])
        unit5 = build_dispatch_plan("5", "pilot", python="/python")
        self.assertTrue(all(step["unit"] == 5 for step in unit5))

    def test_phase4_snapshot_covers_prior_phase_outputs(self) -> None:
        snapshot = json.loads((ROOT / "reports/phase4/preservation_before.json").read_text(encoding="utf-8"))
        paths = {row["path"] for row in snapshot["files"]}
        self.assertTrue(any(path.startswith("data/") for path in paths))
        self.assertTrue(any(path.startswith("reports/phase1/") for path in paths))
        self.assertTrue(any(path.startswith("reports/phase2/") for path in paths))
        self.assertTrue(any(path.startswith("reports/phase3/") for path in paths))

    def test_main_profile_outputs_and_preservation_report_are_complete(self) -> None:
        report_dir = ROOT / "reports/phase4"
        required = [
            "execution_summary.md", "feature_dictionary.csv", "feature_availability_report.csv",
            "split_validation.json", "design_matrix_summary.json", "ols_summary.txt",
            "regression_metrics.csv", "residual_diagnostics.json", "provider_model_metrics.csv",
            "synthetic_subtype_metrics.csv", "threshold_selection.json", "model_artifact_manifest.json",
            "pipeline_execution_summary.json", "unit2_syllabus_coverage.csv",
            "preservation_verification.json",
        ]
        missing = [name for name in required if not (report_dir / name).is_file()]
        self.assertEqual(missing, [])
        pipeline = json.loads((report_dir / "pipeline_execution_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline["status"], "complete")
        design = json.loads((report_dir / "design_matrix_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(design["matrix_rank"], design["matrix_columns"])
        self.assertEqual(design["observed_training_specialty_code_pairs"], 600)
        self.assertEqual(design["possible_training_level_combinations"], 600)
        provider_metrics = pd.read_csv(report_dir / "provider_model_metrics.csv")
        self.assertTrue({"average_precision", "confusion_tp", "review_rate"}.issubset(provider_metrics.columns))
        verification = json.loads((report_dir / "preservation_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(verification["previous_phase1_phase2_phase3_data_reports_unchanged"])
        self.assertTrue(verification["raw_files_match"])
        self.assertTrue(verification["archive_members_match"])


if __name__ == "__main__":
    unittest.main()
