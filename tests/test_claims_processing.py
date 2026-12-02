from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from payer_audit.claims_processing import (
    melt_code_slots,
    peer_reference_lookup,
    provider_procedure_pivot,
    provider_summary,
    read_csv_typed,
    validated_left_join,
)
from payer_audit.exceptions import SchemaValidationError
from payer_audit.ingest import NormalizedBatch, SyntheticClaimsAdapter

ROOT = Path(__file__).resolve().parents[1]


class ClaimsProcessingTests(unittest.TestCase):
    def test_many_to_one_join_preserves_rows_and_reports_unmatched_keys(self) -> None:
        left = pd.DataFrame({"source": ["D07", "D07", "D07"], "provider_id": ["P1", "P1", "P2"]})
        right = pd.DataFrame({"source": ["D07", "D07"], "provider_id": ["P1", "P2"], "specialty": ["A", "B"]})
        joined, report = validated_left_join(left, right, keys=["provider_id"])
        self.assertEqual(len(joined), 3)
        self.assertEqual(report["rows_before"], report["rows_after"])
        self.assertEqual(report["unmatched_rows"], 0)
        self.assertEqual(report["cardinality"], "many_to_one")

    def test_duplicate_reference_keys_are_detected(self) -> None:
        left = pd.DataFrame({"source": ["D07"], "provider_id": ["P1"]})
        right = pd.DataFrame({"source": ["D07", "D07"], "provider_id": ["P1", "P1"]})
        with self.assertRaises(SchemaValidationError) as caught:
            validated_left_join(left, right, keys=["provider_id"])
        self.assertEqual(caught.exception.reason_code, "JOIN_REFERENCE_KEY_DUPLICATE")

    def test_cross_source_join_is_blocked(self) -> None:
        left = pd.DataFrame({"source": ["D01"], "provider_id": ["123"]})
        right = pd.DataFrame({"source": ["D02"], "provider_id": ["123"]})
        with self.assertRaises(SchemaValidationError) as caught:
            validated_left_join(left, right, keys=["provider_id"])
        self.assertEqual(caught.exception.reason_code, "CROSS_SOURCE_JOIN_BLOCKED")

    def test_csv_reader_keeps_leading_zero_identifiers_and_codes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "codes.csv"
            path.write_text("claim_id,code\n001,00012\n", encoding="utf-8")
            frame = read_csv_typed(path, dtype_overrides={"claim_id": "string", "code": "string"})
        self.assertEqual(frame.loc[0, "claim_id"], "001")
        self.assertEqual(frame.loc[0, "code"], "00012")

    def test_melt_preserves_code_strings_and_drops_only_blank_slots(self) -> None:
        source = pd.DataFrame({"claim_id": ["C1", "C2"], "diag_1": pd.Series(["0012", pd.NA], dtype="string"), "diag_2": pd.Series(["0456", ""], dtype="string")})
        melted = melt_code_slots(source, id_vars=["claim_id"], code_columns=["diag_1", "diag_2"], code_system="ICD-9-CM")
        self.assertEqual(melted["code"].tolist(), ["0012", "0456"])
        self.assertEqual(set(melted["code_system"]), {"ICD-9-CM"})

    def test_pivot_groupby_aggregation_and_method_chaining(self) -> None:
        adapter = SyntheticClaimsAdapter(ROOT, profile="pilot")
        batch = adapter.normalize()
        summary = provider_summary(batch)
        matrix = provider_procedure_pivot(batch.lines)
        self.assertEqual(int(summary["claim_count"].sum()), len(batch.claims))
        self.assertEqual(len(matrix), batch.providers["provider_id"].nunique())
        self.assertIn("summary_scope", summary)
        self.assertTrue(summary["reimbursement_coverage"].eq(0).all())
        self.assertTrue(summary["total_reimbursed_amt"].isna().all())

    def test_peer_lookup_is_source_local_and_retrospective(self) -> None:
        batch = SyntheticClaimsAdapter(ROOT, profile="pilot").normalize()
        result, report = peer_reference_lookup(batch)
        self.assertEqual(len(result), len(batch.lines))
        self.assertTrue(report["row_count_preserved"])
        self.assertEqual(report["status"], "SUPPORTED_RETROSPECTIVE_LOOKUP")
        self.assertFalse(report["scoring_implemented"])
        self.assertIn("reference_charge", result)


if __name__ == "__main__":
    unittest.main()
