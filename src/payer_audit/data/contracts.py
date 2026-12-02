"""Canonical tables and guardrails for source-specific data tracks."""

from __future__ import annotations

CLAIM_LINE_COLUMNS = [
    "source", "claim_id", "line_id", "provider_id", "patient_id", "service_date",
    "submission_date", "specialty", "code_system", "cpt_code", "procedure_category",
    "units", "billed_amt", "currency", "modifier", "place_of_service",
    "patient_complexity", "complexity_feature_asof",
]

FORBIDDEN_FEATURE_COLUMNS = {
    "is_fraud", "is_upcoding", "is_phantom_billing", "is_duplicate_billing",
    "is_ring_related", "primary_scenario", "fraud_scheme", "fraud_pattern_type",
    "fraud_label", "potential_fraud", "ring_id", "is_ring_member", "service_occurred",
    "performed_code", "performed_units", "truth_provenance", "generator_scenario",
    "duplicate_group_id", "scenario_id",
}

TABLE_SCHEMAS = {
    "providers": ["source", "provider_id", "specialty", "facility_type", "region",
                  "network_status", "effective_from", "effective_to"],
    "beneficiaries": ["source", "patient_id", "birth_year", "enrollment_start", "enrollment_end"],
    "patient_complexity_history": [
        "source", "patient_id", "feature_asof", "chronic_condition_count", "complexity_score",
        "patient_complexity", "feature_provenance",
    ],
    "claims": [
        "source", "claim_id", "provider_id", "patient_id", "claim_start_date", "claim_end_date",
        "submission_date", "setting", "currency", "reimbursed_amt", "billed_amt",
    ],
    "claim_lines": CLAIM_LINE_COLUMNS,
    "diagnoses": ["source", "claim_id", "diagnosis_seq", "code_system", "diagnosis_code", "code_version"],
    "procedure_catalog": [
        "procedure_code", "code_system", "procedure_category", "complexity_level", "reference_charge",
        "expected_service_units", "compatible_specialties",
    ],
    "peer_reference": [
        "source", "reference_year", "specialty", "cpt_code", "setting", "service_count",
        "reference_charge", "reference_origin",
    ],
    "coding_rules_demo": [
        "rule_id", "code1", "code2", "setting", "effective_date", "deletion_date",
        "modifier_indicator", "rule_origin",
    ],
    "service_events_demo": [
        "event_id", "patient_id", "provider_id", "service_date", "observed_at", "performed_code",
        "performed_units", "documentation_status", "evidence_source",
    ],
    "claim_labels": [
        "source", "claim_id", "is_fraud", "is_upcoding", "is_phantom_billing", "is_duplicate_billing",
        "is_ring_related", "primary_scenario", "label_provenance",
    ],
    "line_labels": ["source", "claim_id", "line_id", "is_upcoding", "is_phantom_billing", "simulated_truth_provenance"],
    "provider_labels": ["source", "provider_id", "potential_fraud", "label_scope", "label_provenance"],
    "billing_ring_labels": ["ring_id", "provider_id", "active_from", "active_to", "is_ring_member"],
}


def assert_no_truth_leakage(columns: list[str] | tuple[str, ...]) -> None:
    """Reject labels and latent truth from an observable/model-feature table."""
    normalized = {str(column).casefold() for column in columns}
    leaked = sorted(normalized & FORBIDDEN_FEATURE_COLUMNS)
    if leaked:
        raise ValueError(f"Truth/label columns are forbidden in observable features: {leaked}")

