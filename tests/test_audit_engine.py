from __future__ import annotations

import unittest

import pandas as pd

from payer_audit.audit import ClaimAuditEngine, summarize_findings
from payer_audit.exceptions import SchemaValidationError
from payer_audit.ingest import NormalizedBatch


def make_batch(
    *,
    lines: list[dict] | None = None,
    docs: list[dict] | None = None,
    source: str = "SYNTH",
    claim_billed_amt: float | None = None,
    claim_billed_cents: int | None = None,
    line_total_cents: int | None = None,
    include_truth: bool = False,
) -> NormalizedBatch:
    line_rows = lines if lines is not None else [{
        "source": source, "claim_id": "C1", "line_id": "1", "provider_id": "P1", "patient_id": "B1",
        "service_date": pd.Timestamp("2024-01-10"), "submission_date": pd.Timestamp("2024-01-20"),
        "specialty": "Family Medicine", "code_system": "DEMO", "cpt_code": "DEMO-001",
        "procedure_category": "evaluation", "units": 1, "billed_amt": 10.0, "billed_cents": 1000,
        "currency": "USD", "modifier": "", "place_of_service": "11", "setting": "office",
    }]
    if line_total_cents is not None and len(line_rows) == 1:
        line_rows[0]["billed_cents"] = line_total_cents
        line_rows[0]["billed_amt"] = line_total_cents / 100
    line_frame = pd.DataFrame(line_rows)
    if not line_frame.empty:
        claims = line_frame.groupby(["source", "claim_id", "provider_id", "patient_id", "setting", "currency"], as_index=False).agg(
            claim_start_date=("service_date", "min"), claim_end_date=("service_date", "max"), submission_date=("submission_date", "max"),
            billed_amt=("billed_amt", "sum"), billed_cents=("billed_cents", "sum"),
        )
    else:
        claims = pd.DataFrame([{"source": source, "claim_id": "C1", "provider_id": "P1", "patient_id": "B1", "claim_start_date": pd.Timestamp("2024-01-01"), "claim_end_date": pd.Timestamp("2024-01-01"), "submission_date": pd.NaT, "setting": "inpatient", "currency": "USD", "billed_amt": pd.NA, "billed_cents": pd.NA}])
    claims["reimbursed_amt"] = pd.NA
    if claim_billed_amt is not None:
        claims["billed_amt"] = claim_billed_amt
    if claim_billed_cents is not None:
        claims["billed_cents"] = claim_billed_cents
    providers = pd.DataFrame({"source": [source], "provider_id": ["P1"], "specialty": ["Family Medicine"]})
    beneficiaries = pd.DataFrame({"source": [source], "patient_id": ["B1"]})
    tables = {"claims": claims, "claim_lines": line_frame, "providers": providers, "beneficiaries": beneficiaries,
              "service_documentation": pd.DataFrame(docs or []), "service_events": pd.DataFrame(),
              "diagnoses": pd.DataFrame(), "procedure_catalog": pd.DataFrame(), "peer_reference": pd.DataFrame(),
              "coding_rules_demo": pd.DataFrame()}
    if include_truth:
        tables["service_occurrence_truth"] = pd.DataFrame({"source": [source], "service_occurred": [0]})
    return NormalizedBatch(source=source, profile="test-fixture" if source == "SYNTH" else None, tables=tables)


class AuditEngineTests(unittest.TestCase):
    def test_duplicate_fingerprint_is_review_and_distinct_claim_count_is_correct(self) -> None:
        common = {"source": "SYNTH", "provider_id": "P1", "patient_id": "B1", "submission_date": pd.Timestamp("2024-02-01"), "specialty": "Family Medicine", "code_system": "DEMO", "cpt_code": "DEMO-001", "procedure_category": "evaluation", "units": 1, "billed_amt": 10.0, "billed_cents": 1000, "currency": "USD", "modifier": "", "place_of_service": "11", "setting": "office"}
        lines = [
            {**common, "claim_id": "C1", "line_id": "1", "service_date": pd.Timestamp("2024-01-10")},
            {**common, "claim_id": "C2", "line_id": "1", "service_date": pd.Timestamp("2024-01-10")},
            {**common, "claim_id": "C3", "line_id": "1", "service_date": pd.Timestamp("2024-01-11")},
        ]
        result = ClaimAuditEngine().audit(make_batch(lines=lines))
        findings = [f for f in result.findings if f.rule_id == "DUPLICATE_BILLING_FINGERPRINT" and f.status == "REVIEW"]
        self.assertEqual(len(findings), 2)  # one affected group plus its aggregate rule summary
        self.assertEqual(set(findings[0].evidence["affected_claim_ids"]), {"C1", "C2"})
        self.assertEqual(result.summary["unique_claim_denominator"], 3)
        summary = summarize_findings(result)
        row = summary[(summary["rule_id"] == "DUPLICATE_BILLING_FINGERPRINT") & (summary["status"] == "REVIEW")].iloc[0]
        self.assertEqual(row["unique_claims_affected"], 2)
        self.assertEqual(row["unique_claim_denominator"], 3)

    def test_legitimate_repeated_service_on_another_date_is_not_a_duplicate(self) -> None:
        lines = [
            {"source": "SYNTH", "claim_id": "C1", "line_id": "1", "provider_id": "P1", "patient_id": "B1", "service_date": pd.Timestamp("2024-01-10"), "submission_date": pd.Timestamp("2024-01-20"), "code_system": "DEMO", "cpt_code": "DEMO-001", "units": 1, "billed_amt": 10.0, "billed_cents": 1000, "currency": "USD", "setting": "office"},
            {"source": "SYNTH", "claim_id": "C2", "line_id": "1", "provider_id": "P1", "patient_id": "B1", "service_date": pd.Timestamp("2024-01-11"), "submission_date": pd.Timestamp("2024-01-21"), "code_system": "DEMO", "cpt_code": "DEMO-001", "units": 1, "billed_amt": 10.0, "billed_cents": 1000, "currency": "USD", "setting": "office"},
        ]
        result = ClaimAuditEngine().audit(make_batch(lines=lines))
        duplicate = [f for f in result.findings if f.rule_id == "DUPLICATE_BILLING_FINGERPRINT" and f.reason_code == "REPEATED_BILLING_FINGERPRINT"]
        self.assertEqual(duplicate, [])

    def test_missing_documentation_is_review_not_phantom_fraud(self) -> None:
        doc = {"source": "SYNTH", "claim_id": "C1", "line_id": "1", "documentation_status": "missing", "observed_at": pd.NaT, "documented_code": None, "documented_units": None, "evidence_source": None}
        result = ClaimAuditEngine().audit(make_batch(docs=[doc]))
        signal = [f for f in result.findings if f.rule_id == "SERVICE_DOCUMENTATION" and f.reason_code == "DOCUMENTATION_NOT_OBSERVED_AT_CUTOFF"]
        self.assertEqual(len(signal), 1)
        self.assertEqual(signal[0].status, "REVIEW")
        self.assertIn("not proof", signal[0].message)
        self.assertFalse(result.summary["hidden_service_truth_loaded"])

    def test_delayed_documentation_after_cutoff_is_not_used(self) -> None:
        doc = {"source": "SYNTH", "claim_id": "C1", "line_id": "1", "documentation_status": "delayed", "observed_at": pd.Timestamp("2024-02-01"), "documented_code": "DEMO-001", "documented_units": 1, "evidence_source": "fixture"}
        result = ClaimAuditEngine().audit(make_batch(docs=[doc]), audit_cutoff="2024-01-31")
        signal = [f for f in result.findings if f.rule_id == "SERVICE_DOCUMENTATION" and f.status == "REVIEW"]
        self.assertTrue(signal)
        self.assertTrue(all(f.audit_cutoff == "2024-01-31" for f in signal))

    def test_future_services_are_excluded_from_point_in_time_signals(self) -> None:
        line = {"source": "SYNTH", "claim_id": "C1", "line_id": "1", "provider_id": "P1", "patient_id": "B1", "service_date": pd.Timestamp("2024-02-01"), "submission_date": pd.Timestamp("2024-02-10"), "code_system": "DEMO", "cpt_code": "DEMO-001", "units": 1, "billed_amt": 10.0, "billed_cents": 1000, "currency": "USD", "setting": "inpatient"}
        doc = {"source": "SYNTH", "claim_id": "C1", "line_id": "1", "documentation_status": "observed", "observed_at": pd.Timestamp("2024-02-12"), "documented_code": "DEMO-001", "documented_units": 1, "evidence_source": "fixture"}
        batch = make_batch(lines=[line], docs=[doc])
        batch.tables["coding_rules_demo"] = pd.DataFrame([{"rule_id": "R1", "code1": "DEMO-001", "code2": "DEMO-021", "setting": "inpatient", "effective_date": "2024-01-01", "deletion_date": "2025-01-01", "modifier_indicator": 0, "rule_origin": "Fictional academic test fixture; unofficial and not CMS NCCI."}])
        result = ClaimAuditEngine().audit(batch, audit_cutoff="2024-01-31")
        self.assertNotIn("DEMO_EDIT_PAIR_MATCHED", {finding.reason_code for finding in result.findings})
        self.assertIn("NO_DOCUMENTABLE_LINES_AT_CUTOFF", {finding.reason_code for finding in result.findings})
        self.assertIn("NO_RECORDS_AT_CUTOFF", {finding.reason_code for finding in result.findings})

    def test_documentation_observed_exactly_at_cutoff_is_available(self) -> None:
        doc = {"source": "SYNTH", "claim_id": "C1", "line_id": "1", "documentation_status": "observed", "observed_at": pd.Timestamp("2024-01-31"), "documented_code": "DEMO-001", "documented_units": 1, "evidence_source": "fixture"}
        result = ClaimAuditEngine().audit(make_batch(docs=[doc]), audit_cutoff="2024-01-31")
        summary = [f for f in result.findings if f.rule_id == "SERVICE_DOCUMENTATION" and f.reason_code == "DOCUMENTATION_MATCHED"]
        self.assertEqual(len(summary), 1)

    def test_observed_documentation_match_does_not_require_or_read_hidden_truth(self) -> None:
        doc = {"source": "SYNTH", "claim_id": "C1", "line_id": "1", "documentation_status": "observed", "observed_at": pd.Timestamp("2024-01-10"), "documented_code": "DEMO-001", "documented_units": 1, "evidence_source": "fixture"}
        result = ClaimAuditEngine().audit(make_batch(docs=[doc]))
        summary = [f for f in result.findings if f.rule_id == "SERVICE_DOCUMENTATION" and f.reason_code == "DOCUMENTATION_MATCHED"]
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0].status, "PASS")
        self.assertFalse(result.summary["hidden_service_truth_loaded"])

    def test_documented_code_mismatch_creates_review(self) -> None:
        doc = {"source": "SYNTH", "claim_id": "C1", "line_id": "1", "documentation_status": "observed", "observed_at": pd.Timestamp("2024-01-10"), "documented_code": "DEMO-002", "documented_units": 1, "evidence_source": "fixture"}
        result = ClaimAuditEngine().audit(make_batch(docs=[doc]))
        mismatch = [f for f in result.findings if f.rule_id == "SERVICE_DOCUMENTATION" and f.reason_code == "DOCUMENTED_SERVICE_MISMATCH"]
        self.assertEqual(len(mismatch), 1)
        self.assertEqual(mismatch[0].status, "REVIEW")

    def test_claim_line_reconciliation_uses_integer_cents(self) -> None:
        valid = ClaimAuditEngine().audit(make_batch(claim_billed_cents=1000, line_total_cents=1000))
        invalid = ClaimAuditEngine().audit(make_batch(claim_billed_cents=1200, line_total_cents=1000))
        self.assertIn("CLAIM_LINE_CENTS_RECONCILED", {f.reason_code for f in valid.findings})
        self.assertIn("CLAIM_LINE_CENTS_MISMATCH", {f.reason_code for f in invalid.findings})

    def test_source_local_peer_lookup_rows_are_retained_with_retrospective_origin(self) -> None:
        batch = make_batch()
        batch.tables["peer_reference"] = pd.DataFrame([{
            "source": "SYNTH", "reference_year": 2024, "specialty": "Family Medicine", "cpt_code": "DEMO-001",
            "setting": "office", "service_count": 25, "reference_charge": 9.50,
            "reference_origin": "Synthetic peer fixture; not CMS or market data.",
        }])
        result = ClaimAuditEngine().audit(batch)
        self.assertEqual(len(result.peer_reference_rows), 1)
        self.assertEqual(result.peer_reference_rows.loc[0, "reference_charge"], 9.5)
        self.assertIn("retrospective", result.peer_reference_rows.loc[0, "peer_reference_timing"])

    def test_missing_billed_charge_and_official_ncci_are_not_evaluable(self) -> None:
        result = ClaimAuditEngine().audit(make_batch(source="D01", lines=[], claim_billed_amt=None))
        missing_charge = [f for f in result.findings if f.rule_id == "CLAIM_SUBMITTED_CHARGE"]
        self.assertTrue(missing_charge)
        self.assertEqual(missing_charge[0].status, "NOT_EVALUABLE")
        self.assertEqual(missing_charge[0].status, "NOT_EVALUABLE")

    def test_engine_rejects_hidden_truth_table(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            ClaimAuditEngine().audit(make_batch(include_truth=True))
        self.assertEqual(caught.exception.reason_code, "TRUTH_TABLE_IN_AUDIT_INPUT")

    def test_fictional_ncci_batch_review_does_not_abort_other_checks(self) -> None:
        lines = [
            {"source": "SYNTH", "claim_id": "C1", "line_id": "1", "provider_id": "P1", "patient_id": "B1", "service_date": pd.Timestamp("2024-06-01"), "submission_date": pd.Timestamp("2024-06-10"), "code_system": "DEMO", "cpt_code": "DEMO-001", "units": 1, "billed_amt": 10.0, "billed_cents": 1000, "currency": "USD", "setting": "inpatient"},
            {"source": "SYNTH", "claim_id": "C1", "line_id": "2", "provider_id": "P1", "patient_id": "B1", "service_date": pd.Timestamp("2024-06-01"), "submission_date": pd.Timestamp("2024-06-10"), "code_system": "DEMO", "cpt_code": "DEMO-021", "units": 1, "billed_amt": 10.0, "billed_cents": 1000, "currency": "USD", "setting": "inpatient"},
        ]
        batch = make_batch(lines=lines)
        batch.tables["coding_rules_demo"] = pd.DataFrame([{"rule_id": "R1", "code1": "DEMO-001", "code2": "DEMO-021", "setting": "inpatient", "effective_date": "2024-01-01", "deletion_date": "2025-01-01", "modifier_indicator": 0, "rule_origin": "Fictional academic test fixture; unofficial and not CMS NCCI."}])
        result = ClaimAuditEngine().audit(batch)
        self.assertIn("DEMO_EDIT_PAIR_MATCHED", {finding.reason_code for finding in result.findings})
        self.assertIn("SOURCE_ADAPTER_VALIDATED", {finding.reason_code for finding in result.findings})
        self.assertEqual(result.summary["official_ncci_status"], "UNAVAILABLE; no official NCCI edits evaluated")


if __name__ == "__main__":
    unittest.main()
