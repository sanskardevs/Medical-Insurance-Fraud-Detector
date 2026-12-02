from __future__ import annotations

import unittest

import pandas as pd

from payer_audit.exceptions import NCCIProcedureEditError
from payer_audit.rules import evaluate_procedure_pairs


def pair_lines(
    code1: str = "DEMO-001",
    code2: str = "DEMO-021",
    *,
    day: str = "2024-06-01",
    setting1: str = "inpatient",
    setting2: str | None = None,
    code_system: str = "DEMO",
    modifier1: str = "",
    modifier2: str = "",
) -> pd.DataFrame:
    rows = []
    for line_id, code, setting, modifier in (
        ("1", code1, setting1, modifier1),
        ("2", code2, setting2 or setting1, modifier2),
    ):
        rows.append({
            "source": "SYNTH", "claim_id": "C1", "line_id": line_id,
            "provider_id": "P1", "patient_id": "B1", "service_date": pd.Timestamp(day),
            "setting": setting, "code_system": code_system, "cpt_code": code, "modifier": modifier,
        })
    return pd.DataFrame(rows)


def demo_rule(**overrides) -> pd.DataFrame:
    row = {
        "rule_id": "DEMO-R1", "code1": "DEMO-001", "code2": "DEMO-021",
        "setting": "inpatient", "effective_date": "2024-01-01", "deletion_date": "2025-01-01",
        "modifier_indicator": 0, "rule_origin": "Fictional academic test fixture; unofficial and not CMS NCCI.",
    }
    row.update(overrides)
    return pd.DataFrame([row])


class RuleEngineTests(unittest.TestCase):
    def test_active_fictional_incompatible_pair_is_reviewed(self) -> None:
        result = evaluate_procedure_pairs(pair_lines(), demo_rule())
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].outcome, "APPLICABLE_INCOMPATIBLE_PAIR")
        self.assertEqual(result[0].status, "REVIEW")
        self.assertEqual(result[0].official_reference_status, "UNAVAILABLE")
        self.assertIn("not CMS NCCI", result[0].reference_origin)

    def test_no_matching_pair_has_an_explicit_pass_outcome(self) -> None:
        result = evaluate_procedure_pairs(pair_lines("DEMO-003", "DEMO-024"), demo_rule())
        self.assertEqual([row.outcome for row in result], ["NO_APPLICABLE_EDIT"])
        self.assertEqual(result[0].status, "PASS")

    def test_effective_start_is_inclusive_and_deletion_is_exclusive(self) -> None:
        starts_on = evaluate_procedure_pairs(pair_lines(day="2024-01-01"), demo_rule())
        deletes_on = evaluate_procedure_pairs(pair_lines(day="2025-01-01"), demo_rule())
        self.assertEqual(starts_on[0].outcome, "APPLICABLE_INCOMPATIBLE_PAIR")
        self.assertEqual(deletes_on[0].outcome, "EXPIRED_RULE")

    def test_expired_and_future_rules_are_not_applied(self) -> None:
        expired = evaluate_procedure_pairs(pair_lines(day="2025-02-01"), demo_rule())
        future = evaluate_procedure_pairs(pair_lines(day="2024-01-01"), demo_rule(effective_date="2024-02-01"))
        self.assertEqual(expired[0].outcome, "EXPIRED_RULE")
        self.assertEqual(future[0].outcome, "FUTURE_EFFECTIVE_RULE")
        self.assertEqual(expired[0].status, "NOT_EVALUABLE")
        self.assertEqual(future[0].status, "NOT_EVALUABLE")

    def test_wrong_setting_is_not_called_an_edit_violation(self) -> None:
        result = evaluate_procedure_pairs(pair_lines(setting1="office"), demo_rule())
        self.assertEqual(result[0].outcome, "WRONG_SETTING")
        self.assertEqual(result[0].status, "NOT_EVALUABLE")

    def test_modifier_evidence_requires_human_review_and_missing_evidence_is_unknown(self) -> None:
        rules = demo_rule(modifier_indicator=1)
        with_modifier = evaluate_procedure_pairs(pair_lines(modifier1="59"), rules)
        without_modifier = evaluate_procedure_pairs(pair_lines(), rules)
        self.assertEqual(with_modifier[0].outcome, "MODIFIER_REVIEW_REQUIRED")
        self.assertEqual(with_modifier[0].status, "REVIEW")
        self.assertEqual(without_modifier[0].outcome, "MODIFIER_EVIDENCE_MISSING")
        self.assertEqual(without_modifier[0].status, "NOT_EVALUABLE")

    def test_unsupported_code_system_is_not_compared_to_demo_rules(self) -> None:
        result = evaluate_procedure_pairs(pair_lines(code_system="D08 source-reported CPT"), demo_rule())
        self.assertEqual(len(result), 2)
        self.assertTrue(all(row.outcome == "UNSUPPORTED_CODE_SYSTEM" for row in result))
        self.assertTrue(all(row.status == "NOT_EVALUABLE" for row in result))

    def test_strict_demo_mode_raises_custom_exception(self) -> None:
        with self.assertRaises(NCCIProcedureEditError) as caught:
            evaluate_procedure_pairs(pair_lines(), demo_rule(), strict=True)
        self.assertEqual(caught.exception.reason_code, "NCCI_DEMO_ACTIVE_PAIR")
        self.assertEqual(caught.exception.context["rule_id"], "DEMO-R1")

    def test_different_provider_patient_or_date_is_not_compared(self) -> None:
        lines = pair_lines()
        lines.loc[1, "provider_id"] = "P2"
        result = evaluate_procedure_pairs(lines, demo_rule())
        self.assertEqual([row.outcome for row in result], ["NO_APPLICABLE_EDIT", "NO_APPLICABLE_EDIT"])


if __name__ == "__main__":
    unittest.main()
