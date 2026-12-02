from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from payer_audit.exceptions import SchemaValidationError, UnsupportedSourceError
from payer_audit.ingest import (
    ClaimSource,
    ClaimSourceFactory,
    HLT008Adapter,
    HealthClaimsAdapter,
    KaggleAdapter,
    SyntheticClaimsAdapter,
)

ROOT = Path(__file__).resolve().parents[1]


class SourceAdapterTests(unittest.TestCase):
    def test_factory_selects_each_concrete_adapter(self) -> None:
        self.assertIsInstance(ClaimSourceFactory.create("D01", root=ROOT, cohort="test"), KaggleAdapter)
        self.assertIsInstance(ClaimSourceFactory.create("D07", root=ROOT), HealthClaimsAdapter)
        self.assertIsInstance(ClaimSourceFactory.create("D08", root=ROOT), HLT008Adapter)
        self.assertIsInstance(ClaimSourceFactory.create("synthetic", root=ROOT, profile="pilot"), SyntheticClaimsAdapter)

    def test_unsupported_source_has_a_meaningful_exception(self) -> None:
        with self.assertRaises(UnsupportedSourceError) as caught:
            ClaimSourceFactory.create("D02", root=ROOT)
        self.assertEqual(caught.exception.reason_code, "SOURCE_ADAPTER_NOT_REGISTERED")
        self.assertIn("D02", str(caught.exception))

    def test_abc_enforces_the_common_adapter_interface(self) -> None:
        self.assertEqual(ClaimSource.__abstractmethods__, {"load", "normalize", "validate"})
        self.assertTrue(issubclass(KaggleAdapter, ClaimSource))
        self.assertTrue(issubclass(HealthClaimsAdapter, ClaimSource))
        self.assertTrue(issubclass(HLT008Adapter, ClaimSource))
        self.assertTrue(issubclass(SyntheticClaimsAdapter, ClaimSource))

    def test_d01_preserves_grain_and_does_not_load_provider_labels(self) -> None:
        adapter = KaggleAdapter(ROOT, cohort="train")
        batch = adapter.normalize(adapter.load())
        report = adapter.validate(batch)
        self.assertEqual(len(batch.claims), 558_211)
        self.assertTrue(batch.lines.empty)
        self.assertGreater(len(batch.procedure_slots), 0)
        self.assertFalse(report["procedure_slots_are_claim_lines"])
        self.assertEqual(report["provider_label_grain"], "provider; labels intentionally not loaded or propagated")
        self.assertNotIn("provider_labels", batch.tables)
        self.assertTrue(batch.claims["billed_amt"].isna().all())

    def test_d07_and_d08_keep_source_specific_fields_separate(self) -> None:
        d07 = HealthClaimsAdapter(ROOT).normalize()
        d08 = HLT008Adapter(ROOT).normalize()
        self.assertEqual(len(d07.lines), 65_190)
        self.assertTrue(d07.lines["cpt_code"].isna().all())
        self.assertEqual(len(d08.lines), 12_845)
        self.assertEqual(d08.lines["cpt_code"].dtype.name, "string")
        self.assertTrue(d08.lines["cpt_code"].astype(str).str.fullmatch(r"(?:\d{5}|[A-Z]\d{4})").all())
        self.assertTrue(d08.lines["complexity_feature_asof"].isna().all())
        self.assertNotIn("claim_labels", d07.tables)
        self.assertNotIn("claim_labels", d08.tables)

    def test_hidden_truth_columns_are_rejected_from_audit_inputs(self) -> None:
        adapter = SyntheticClaimsAdapter(ROOT, profile="pilot")
        tables = adapter.load()
        tables["bad_truth_fixture"] = pd.DataFrame({"source": ["SYNTH"], "service_occurred": [0]})
        with self.assertRaises(SchemaValidationError) as caught:
            adapter.normalize(tables)
        self.assertEqual(caught.exception.reason_code, "TRUTH_TABLE_IN_AUDIT_INPUT")


if __name__ == "__main__":
    unittest.main()
