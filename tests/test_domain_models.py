from __future__ import annotations

import unittest
from datetime import datetime
import json

import pandas as pd

from payer_audit.exceptions import InvalidAmountError, InvalidClaimDateError, InvalidProcedureCodeError, SchemaValidationError
from payer_audit.schemas import ClaimHeader, ProcedureLine, Provider


class DomainModelTests(unittest.TestCase):
    def test_valid_domain_objects_and_claim_composition(self) -> None:
        provider = Provider(source="SYNTH", provider_id="P1", specialty="Family Medicine")
        line = ProcedureLine(
            source="SYNTH", claim_id="C1", line_id="1", provider_id="P1", patient_id="B1",
            service_date=pd.Timestamp("2024-01-01"), code_system="DEMO", cpt_code="DEMO-001",
            units=1, billed_amt="12.34", currency="USD",
        )
        claim = ClaimHeader(
            source="SYNTH", claim_id="C1", provider_id="P1", patient_id="B1",
            claim_start_date=pd.Timestamp("2024-01-01"), claim_end_date=pd.Timestamp("2024-01-01"),
            submission_date=pd.Timestamp("2024-01-03"), currency="USD", billed_amt=12.34,
            procedure_lines=[line],
        )
        self.assertEqual(provider.to_dict()["specialty"], "Family Medicine")
        self.assertEqual(claim.to_dict()["procedure_lines"][0]["billed_amt"], "12.34")
        self.assertIn("provider_id='P1'", repr(provider))
        self.assertIn("claim_id='C1'", repr(claim))
        self.assertEqual(line.to_dict()["service_date"], "2024-01-01T00:00:00")

    def test_required_identifiers_are_validated(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            Provider(source="D01", provider_id="")
        self.assertEqual(caught.exception.reason_code, "REQUIRED_IDENTIFIER_MISSING")
        with self.assertRaises(SchemaValidationError):
            ProcedureLine(source="D08", claim_id="C", line_id="1", provider_id="", patient_id="B")

    def test_claim_dates_and_submission_chronology(self) -> None:
        with self.assertRaises(InvalidClaimDateError) as caught:
            ClaimHeader(source="S", claim_id="C", provider_id="P", patient_id="B", claim_start_date="2024-02-02", claim_end_date="2024-02-01")
        self.assertEqual(caught.exception.reason_code, "CLAIM_DATE_RANGE_INVALID")
        with self.assertRaises(InvalidClaimDateError) as caught:
            ClaimHeader(source="S", claim_id="C", provider_id="P", patient_id="B", claim_end_date="2024-02-02", submission_date="2024-02-01")
        self.assertEqual(caught.exception.reason_code, "SUBMISSION_BEFORE_SERVICE_END")

    def test_amounts_and_units_are_validated(self) -> None:
        with self.assertRaises(InvalidAmountError):
            ClaimHeader(source="S", claim_id="C", provider_id="P", patient_id="B", billed_amt=-1, currency="USD")
        with self.assertRaises(InvalidAmountError):
            ClaimHeader(source="S", claim_id="C", provider_id="P", patient_id="B", reimbursed_amt=float("inf"), currency="USD")
        with self.assertRaises(InvalidProcedureCodeError):
            ProcedureLine(source="S", claim_id="C", line_id="1", provider_id="P", patient_id="B", units=0)

    def test_missing_optional_source_information_is_preserved(self) -> None:
        provider = Provider(source="D01", provider_id="provider-001", specialty=pd.NA)
        claim = ClaimHeader(source="D01", claim_id="claim-001", provider_id="provider-001", patient_id="beneficiary-001", reimbursed_amt=25.0, currency="USD")
        self.assertIs(provider.specialty, pd.NA)
        self.assertIsNone(claim.claim_start_date)
        self.assertEqual(claim.reimbursed_amt, 25.0)
        self.assertIsNone(claim.billed_amt)

    def test_serialization_handles_numpy_scalars_and_missing_values(self) -> None:
        provider = Provider(source="D01", provider_id="provider-001", specialty=pd.NA)
        line = ProcedureLine(source="S", claim_id="C", line_id="1", provider_id="P", patient_id="B", units=__import__("numpy").int64(2), billed_amt=__import__("numpy").float64(12.5), currency="USD")
        serialized = json.dumps({"provider": provider.to_dict(), "line": line.to_dict()})
        self.assertIn('"specialty": null', serialized)
        self.assertIn('"units": 2', serialized)
        self.assertIn('"billed_amt": 12.5', serialized)

    def test_line_parent_association_is_checked(self) -> None:
        claim = ClaimHeader(source="S", claim_id="C1", provider_id="P1", patient_id="B1")
        line = ProcedureLine(source="S", claim_id="C2", line_id="1", provider_id="P1", patient_id="B1")
        with self.assertRaises(SchemaValidationError):
            line.validate_parent_claim(claim)
        with self.assertRaises(SchemaValidationError):
            claim.add_procedure_line(line)


if __name__ == "__main__":
    unittest.main()
