"""Offline checks for the Phase 1 source configuration and inspector."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.download_data import AnchorParser
from scripts.inspect_data import classify_columns, fixed_width_fields, inspect_delimited, load_config, sha256_file


class Phase1MetadataTests(unittest.TestCase):
    def test_all_eight_source_records_are_configured(self) -> None:
        datasets = load_config()["datasets"]
        self.assertEqual(set(datasets), {f"D{i:02}" for i in range(1, 9)})
        self.assertIn("Provider-level", datasets["D01"]["label_scope"])
        self.assertIn("INR", datasets["D06"]["currency"] or "INR")
        self.assertEqual(datasets["D06"]["generation_deferred_to"], "Phase 2")

    def test_column_roles_are_reported_without_claiming_key_validation(self) -> None:
        roles = classify_columns(["claim_id", "provider_npi", "billed_amount", "icd_code", "fraud_label"])
        self.assertEqual(roles["potential_key_or_foreign_key_fields"], ["claim_id", "provider_npi"])
        self.assertIn("billed_amount", roles["monetary_fields"])
        self.assertIn("icd_code", roles["diagnosis_procedure_or_modifier_fields"])
        self.assertEqual(roles["fraud_label_fields"], ["fraud_label"])

    def test_chunked_csv_inspection_preserves_codes_and_counts_nulls_duplicates(self) -> None:
        content = (
            "claim_id,procedure_code,billed_amt,provider_id,optional\n"
            "c1,00123,100.0,p1,\n"
            "c2,04567,200.0,p2,ok\n"
            "c2,04567,200.0,p2,ok\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "claims.csv"
            path.write_text(content, encoding="utf-8")
            record = inspect_delimited(
                lambda: path.open("rb"),
                "claims.csv",
                "D08",
                {"currency": "USD", "string_columns": ["procedure_code"]},
                path.stat().st_size,
            )
        self.assertEqual(record["row_count"], 3)
        self.assertEqual(record["column_count"], 5)
        self.assertEqual(record["duplicate_record_count"], 1)
        self.assertEqual(record["missing_value_counts"]["optional"], 1)
        self.assertEqual(record["column_dtypes"]["procedure_code"], "string")

    def test_sha256_matches_standard_digest(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.bin"
            path.write_bytes(b"phase1")
            self.assertEqual(sha256_file(path), hashlib.sha256(b"phase1").hexdigest())

    def test_cms_icd_fixed_width_records_preserve_code_strings(self) -> None:
        parsed = fixed_width_fields(
            "icd10cm_codes_2023.txt",
            "A000    Cholera due to Vibrio cholerae 01, biovar cholerae\r\n",
        )
        self.assertEqual(parsed, (["code", "description"], ["A000", "Cholera due to Vibrio cholerae 01, biovar cholerae"]))
        order = fixed_width_fields(
            "icd10cm_order_2023.txt",
            "00001 A00     0 Cholera                                                      Cholera\r\n",
        )
        self.assertEqual(order[1], ["00001", "A00", "0", "Cholera", "Cholera"])

    def test_anchor_parser_collects_download_labels_and_urls(self) -> None:
        parser = AnchorParser()
        parser.feed('<a href="/files/one.zip">Practitioner PTP Edits v330r0</a>')
        self.assertEqual(parser.links, [("Practitioner PTP Edits v330r0", "/files/one.zip")])


if __name__ == "__main__":
    unittest.main()
