"""Focused Unit V unit tests; long framework training is kept out of unittest."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from payer_audit.deep_classifier import (  # noqa: E402
    ProviderMLP,
    assemble_trackc_features,
    evaluate_binary_scores,
    select_review_threshold,
    training_positive_class_weight,
)
from payer_audit.spark_job import _pandas_expected_cells  # noqa: E402


class Unit5SparkParityTests(unittest.TestCase):
    def test_pandas_reference_uses_training_lines_only(self):
        expected = _pandas_expected_cells(ROOT, "pilot")
        self.assertGreater(len(expected), 0)
        self.assertTrue(expected.peer_count.ge(0).all())
        self.assertTrue(expected.loc[expected.peer_count < 5, "peer_z_score"].isna().all())

    def test_spark_parity_helper_checks_integer_and_float_fields(self):
        from payer_audit.spark_job import _parity_report

        row = {
            "provider_id": "P1", "specialty": "S", "cpt_code": "DEMO-1", "service_year": 2025,
            "setting": "office", "line_count": 2, "claim_count": 1, "total_billed_cents": 300,
            "service_units": 3, "charge_per_service": 1.0, "all_peer_count": 6, "peer_count": 5,
            "peer_mean": 1.0, "peer_variance": 0.0, "peer_std": 0.0, "peer_z_score": np.nan,
        }
        frame = pd.DataFrame([row])
        report = _parity_report(frame, frame.copy(), 2)
        self.assertTrue(report["passed"])
        changed = frame.copy()
        changed.loc[0, "total_billed_cents"] = 301
        self.assertFalse(_parity_report(frame, changed, 2)["passed"])


class Unit5TrackCTests(unittest.TestCase):
    def _fixtures(self):
        roster = pd.DataFrame({"provider_id": ["P1", "P2", "P3", "P4"]})
        amount = pd.DataFrame({"provider_id": roster.provider_id, "total_billed_usd": [10, 20, 30, 40]})
        graph = pd.DataFrame({
            "provider_id": roster.provider_id,
            "graph_degree": [1, 2, 3, 4], "encounter_count": [2, 3, 4, 5],
            "shared_patient_count": [0, 1, 2, 3], "peer_provider_count": [0, 1, 2, 3],
            "mean_patient_degree": [1.0, 1.5, 2.0, 2.5], "max_patient_degree": [1, 2, 3, 4],
            "shared_patient_ratio": [0.0, 0.5, 0.5, 0.75], "snapshot": ["historical_train_only"] * 4,
            "feature_asof": ["2025-05-31"] * 4, "input_label_fields": [False] * 4,
            "component_id": [0, 0, 0, 0],
        })
        groups = pd.DataFrame({
            "provider_id": roster.provider_id,
            "partition": ["train", "train", "validation", "test"],
            "group_type": ["ring_group", "ring_group", "provider", "provider"],
            "group_key": ["R1", "R1", "P3", "P4"],
        })
        labels = pd.DataFrame({"provider_id": ["P1", "P2"], "ring_id": ["R1", "R1"], "is_ring_member": [1, 1]})
        return amount, graph, groups, labels, roster

    def test_graph_join_uses_historical_features_and_generator_complement(self):
        result = assemble_trackc_features(*self._fixtures())
        self.assertEqual(result.ring_member.tolist(), [1, 1, 0, 0])
        self.assertNotIn("component_id", result.columns)
        self.assertTrue(result.feature_asof.eq("2025-05-31").all())
        self.assertTrue(result.ring_label_provenance.str.contains("synthetic").all())

    def test_ring_group_split_integrity_on_main_manifest(self):
        labels = pd.read_parquet(ROOT / "data/labels/SYNTH_MAIN/billing_ring_labels.parquet")
        groups = pd.read_csv(ROOT / "data/splits/main_provider_groups.csv")
        merged = labels.merge(groups, on="provider_id", validate="one_to_one")
        self.assertTrue(merged.groupby("ring_id").partition.nunique().eq(1).all())
        self.assertTrue(merged.ring_id.eq(merged.group_key).all())
        self.assertEqual(merged.partition.value_counts().to_dict(), {"train": 70, "validation": 20, "test": 10})


class Unit5ModelTests(unittest.TestCase):
    def test_threshold_and_metrics_use_passed_threshold(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.05, 0.3, 0.65, 0.9])
        threshold = select_review_threshold(labels, scores)
        metrics = evaluate_binary_scores(labels, scores, threshold)
        self.assertGreater(threshold, 0.3)
        self.assertEqual(metrics["test_support"], 4)
        self.assertEqual(metrics["confusion_tp"], 2)

    def test_positive_class_weight_comes_from_training_counts(self):
        self.assertEqual(training_positive_class_weight([0, 0, 0, 1]), 3.0)

    def test_pytorch_forward_loss_and_reload_consistency(self):
        try:
            import torch
            from torch import nn
        except ImportError:
            self.skipTest("PyTorch Unit V extra is unavailable in this environment.")
        torch.set_num_threads(1)
        model = ProviderMLP(4)
        matrix = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.3, 0.4, 0.5, 0.6]], dtype=torch.float32)
        labels = torch.tensor([0.0, 1.0])
        logits = model(matrix)
        self.assertEqual(tuple(logits.shape), (2,))
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0]))(logits, labels)
        self.assertTrue(torch.isfinite(loss))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            torch.save(model.state_dict(), path)
            restored = ProviderMLP(4)
            restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
            restored.eval()
            self.assertTrue(torch.allclose(model(matrix), restored(matrix), atol=1e-7, rtol=0))

    def test_keras_reconstruction_shape_and_error(self):
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest("TensorFlow Unit V extra is unavailable in this environment.")
        from payer_audit.autoencoder import build_autoencoder, reconstruction_error

        model = build_autoencoder(3, seed=7)
        values = np.ones((4, 3), dtype=np.float32)
        reconstructed = model(values, training=False).numpy()
        self.assertEqual(reconstructed.shape, (4, 3))
        errors = reconstruction_error(model, values)
        self.assertEqual(errors.shape, (4,))
        self.assertTrue(np.isfinite(errors).all())


class Unit5IntegrationTests(unittest.TestCase):
    def test_pipeline_dispatch_includes_unit5_and_all_units(self):
        spec = importlib.util.spec_from_file_location("project_run_pipeline", ROOT / "run_pipeline.py")
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        pilot = module.build_dispatch_plan("5", "pilot", python="python")
        self.assertTrue(all(item["unit"] == 5 for item in pilot))
        if "reuse_files" in pilot[0]:
            self.assertTrue(pilot[0]["validation"]["verified"])
            self.assertEqual(len(pilot), 1)
        else:
            self.assertEqual(len(pilot), 2)
            self.assertTrue(all("run_unit5_" in item["command"][1] for item in pilot))
        all_steps = module.build_dispatch_plan("all", "pilot", python="python")
        self.assertEqual(set(item["unit"] for item in all_steps), {1, 2, 3, 4, 5})

    def test_pipeline_does_not_reuse_historical_reports_without_local_artifacts(self):
        import run_pipeline

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reports = root / "reports/phase7"
            reports.mkdir(parents=True)
            (reports / "spark_summary_pilot.json").write_text(json.dumps({"profile": "pilot"}))
            (reports / "spark_parity_pilot.json").write_text(json.dumps({"passed": True}))
            (reports / "neural_execution_pilot.json").write_text(json.dumps({"profile": "pilot", "status": "complete"}))
            (reports / "model_artifact_manifest.json").write_text(json.dumps({"artifact_count": 0, "artifacts": []}))
            (reports / "wheel_verification.json").write_text(json.dumps({"status": "passed"}))
            with patch.object(run_pipeline, "ROOT", root):
                plan = run_pipeline.build_dispatch_plan("5", "pilot", python="python")
            self.assertEqual(len(plan), 2)
            self.assertTrue(all(step["kind"] == "execute" for step in plan))

    def test_previous_outputs_match_phase7_preservation_snapshot(self):
        snapshot_path = ROOT / "reports/phase7/preservation_snapshot.json"
        if not snapshot_path.is_file():
            self.skipTest("Phase 7 preservation snapshot is not present.")
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        protected = [
            row for row in snapshot["files"]
            if row["path"].startswith(("data/", "models/", "references/", "reports/phase1/", "reports/phase2/", "reports/phase3/", "reports/phase4/", "reports/phase5/", "reports/phase6/"))
        ]
        changed = []
        for row in protected:
            path = ROOT / row["path"]
            if not path.is_file():
                changed.append(row["path"])
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != row["sha256"]:
                changed.append(row["path"])
        self.assertEqual(changed, [])


if __name__ == "__main__":
    unittest.main()
