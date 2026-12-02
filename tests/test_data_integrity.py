"""End-to-end integrity checks over locally generated Phase 2 products."""

from __future__ import annotations

import unittest
from pathlib import Path

from payer_audit.data.validation import validate_normalized_sources, validate_synthetic_profile, verify_raw_checksums

ROOT = Path(__file__).resolve().parents[1]


class DataIntegrityTests(unittest.TestCase):
    def test_phase1_raw_hashes_and_archive_members_match(self) -> None:
        result = verify_raw_checksums(ROOT)
        self.assertEqual(result["raw_files_checked"], 63)
        self.assertGreater(result["archive_members_checked"], 50)
        self.assertTrue(result["raw_files_match"])
        self.assertTrue(result["archive_members_match"])

    def test_normalized_source_joins_and_source_grains(self) -> None:
        result = validate_normalized_sources(ROOT)
        self.assertEqual(result["D01"]["train_claims"], 558_211)
        self.assertEqual(result["D01"]["test_claims"], 135_392)
        self.assertEqual(result["D01"]["provider_overlap"], 0)
        self.assertEqual(result["D01"]["beneficiary_overlap"], 54_452)
        self.assertTrue(result["D01"]["claim_billed_amt_is_null"])
        self.assertTrue(result["D01"]["source_local_many_to_one_joins_keep_row_counts"])
        self.assertTrue(result["D01"]["claim_dates_parse_and_are_chronological"])
        self.assertEqual(result["D05"]["versions"], ["FY2023"])
        self.assertTrue(result["D05"]["code_columns_preserved_as_strings"])
        self.assertTrue(result["D08"]["member_fk_valid"])
        self.assertTrue(result["D08"]["billing_provider_fk_valid"])
        self.assertTrue(result["D08"]["rendering_provider_fk_valid"])
        self.assertTrue(result["D08"]["validated_member_and_provider_joins_keep_rows"])

    def test_synthetic_main_integrity(self) -> None:
        result = validate_synthetic_profile(ROOT / "data/synthetic/main", ROOT / "data/labels/SYNTH_MAIN", ROOT / "data/splits")
        self.assertTrue(result["validation_passed"], result["failed_checks"])

    def test_synthetic_profiles_use_disjoint_claim_provider_patient_ids(self) -> None:
        profiles = ("pilot", "main", "external_validation")
        for table, column in (("claims", "claim_id"), ("providers", "provider_id"), ("beneficiaries", "patient_id")):
            values = []
            for name in profiles:
                frame = __import__("pandas").read_parquet(ROOT / "data/synthetic" / name / f"{table}.parquet", columns=[column])
                values.append(set(frame[column].astype(str)))
            for index, left in enumerate(values):
                for right in values[index + 1:]:
                    self.assertTrue(left.isdisjoint(right), f"{table} IDs overlap across profiles")


if __name__ == "__main__":
    unittest.main()
