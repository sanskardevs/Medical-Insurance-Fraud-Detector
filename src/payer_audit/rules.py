"""Version/date-aware procedure-pair review using fictional Track C fixtures only."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from payer_audit.claims_processing import validated_left_join
from payer_audit.exceptions import NCCIProcedureEditError


DEMO_ORIGIN = "Fictional academic test fixture; unofficial and not CMS NCCI."


def observable_documentation_signals(
    lines: pd.DataFrame,
    documentation: pd.DataFrame,
    *,
    cutoff_column: str = "submission_date",
) -> pd.DataFrame:
    """Apply Unit I documentation rules at each line's own observable cutoff.

    The billed line and observable documentation table are joined source-locally.
    Documentation is available only when its ``observed_at`` date is on or before
    the line-level submission cutoff. A missing or mismatched record is a review
    signal, never evidence that the service did not occur.
    """
    required_lines = {"source", "claim_id", "line_id", "provider_id", "service_date", "cpt_code", "units", cutoff_column}
    required_docs = {"source", "claim_id", "line_id", "documentation_status", "observed_at", "documented_code", "documented_units"}
    missing_lines = sorted(required_lines - set(lines.columns))
    missing_docs = sorted(required_docs - set(documentation.columns))
    if missing_lines or missing_docs:
        raise ValueError(f"Documentation evidence fields missing: lines={missing_lines}, documentation={missing_docs}")
    line_fields = ["source", "claim_id", "line_id", "provider_id", "service_date", "cpt_code", "units", cutoff_column]
    doc_fields = ["source", "claim_id", "line_id", "documentation_status", "observed_at", "documented_code", "documented_units"]
    joined, join_report = validated_left_join(
        lines[line_fields].copy(), documentation[doc_fields].copy(),
        keys=["claim_id", "line_id"], validate="one_to_one",
    )
    if not join_report["row_count_preserved"]:
        raise ValueError("Line-level documentation join changed the billed-line row count.")
    service = pd.to_datetime(joined["service_date"], errors="coerce")
    cutoff = pd.to_datetime(joined[cutoff_column], errors="coerce")
    observed = pd.to_datetime(joined["observed_at"], errors="coerce")
    eligible = (service.notna() & cutoff.notna() & service.le(cutoff)).fillna(False)
    status_observed = joined["documentation_status"].astype("string").fillna("missing").ne("missing")
    available = (eligible & observed.notna() & observed.le(cutoff) & status_observed).fillna(False)
    code_mismatch = (
        available
        & joined["cpt_code"].notna()
        & joined["documented_code"].notna()
        & joined["cpt_code"].astype("string").ne(joined["documented_code"].astype("string"))
    ).fillna(False)
    billed_units = pd.to_numeric(joined["units"], errors="coerce")
    documented_units = pd.to_numeric(joined["documented_units"], errors="coerce")
    units_mismatch = (available & billed_units.notna() & documented_units.notna() & billed_units.ne(documented_units)).fillna(False)
    missing_at_cutoff = eligible & ~available
    review = missing_at_cutoff | code_mismatch | units_mismatch
    status = pd.Series("NOT_EVALUABLE_SERVICE_AFTER_CUTOFF", index=joined.index, dtype="object")
    status.loc[missing_at_cutoff] = "DOCUMENTATION_NOT_OBSERVED_AT_CUTOFF"
    status.loc[available & ~(code_mismatch | units_mismatch)] = "DOCUMENTATION_MATCHED"
    status.loc[code_mismatch | units_mismatch] = "DOCUMENTED_SERVICE_MISMATCH"
    result = joined[["source", "claim_id", "line_id", "provider_id", "service_date", cutoff_column]].copy()
    result["documentation_observed_at"] = observed
    result["documentation_review_signal"] = review.astype("int8")
    result["documentation_reason"] = status
    result["documentation_available_at_cutoff"] = available.astype(bool)
    result["documentation_cutoff"] = cutoff
    result["rule_provenance"] = "Unit I observable documentation rule; no hidden service-occurrence truth"
    result.attrs["join_report"] = join_report
    return result


@dataclass(frozen=True)
class ProcedureEditResult:
    source: str
    claim_id: str | None
    line_ids: tuple[str, ...]
    rule_id: str | None
    outcome: str
    status: str
    reason_code: str
    message: str
    service_date: str | None
    setting: str | None
    modifier_evidence: tuple[str, ...]
    reference_origin: str
    official_reference_status: str = "UNAVAILABLE"

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["line_ids"] = list(self.line_ids)
        value["modifier_evidence"] = list(self.modifier_evidence)
        return value


def _present(value: Any) -> bool:
    return value is not None and not pd.isna(value) and str(value).strip() != ""


def _day(value: Any) -> pd.Timestamp | None:
    if not _present(value):
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else pd.Timestamp(parsed).normalize()


def _ordered_pair(code_a: str, code_b: str) -> tuple[str, str]:
    return tuple(sorted((code_a, code_b)))


def _status_for_pair(
    pair_rows: pd.DataFrame,
    rule_row: pd.Series,
    service_day: pd.Timestamp,
    *,
    strict: bool,
) -> ProcedureEditResult:
    source = str(pair_rows.iloc[0].get("source", "UNKNOWN"))
    claim_ids = tuple(sorted(set(pair_rows["claim_id"].astype(str))))
    line_ids = tuple(sorted(set(pair_rows["line_id"].astype(str))))
    claim_id = claim_ids[0] if len(claim_ids) == 1 else ",".join(claim_ids)
    setting_values = pair_rows.get("setting", pd.Series(dtype="object")).dropna().astype(str).str.casefold().unique()
    rule_setting = str(rule_row["setting"]).casefold()
    modifiers = tuple(sorted({str(value).strip() for value in pair_rows.get("modifier", pd.Series(dtype="object")) if _present(value)}))
    modifier_indicator = pd.to_numeric(pd.Series([rule_row.get("modifier_indicator")]), errors="coerce").iloc[0]
    rule_id = str(rule_row["rule_id"])
    origin = str(rule_row.get("rule_origin", DEMO_ORIGIN))
    base = {
        "source": source,
        "claim_id": claim_id,
        "line_ids": line_ids,
        "rule_id": rule_id,
        "service_date": service_day.date().isoformat(),
        "setting": ",".join(sorted(setting_values)) or None,
        "modifier_evidence": modifiers,
        "reference_origin": origin,
    }
    if len(setting_values) != 1 or setting_values[0] != rule_setting:
        return ProcedureEditResult(
            **base,
            outcome="WRONG_SETTING",
            status="NOT_EVALUABLE",
            reason_code="EDIT_SETTING_MISMATCH",
            message="The pair does not have exactly one setting that matches the fictional rule setting.",
        )
    if pd.isna(modifier_indicator):
        return ProcedureEditResult(
            **base,
            outcome="MISSING_MODIFIER_INDICATOR",
            status="NOT_EVALUABLE",
            reason_code="EDIT_MODIFIER_INDICATOR_MISSING",
            message="The reference row does not specify a modifier indicator.",
        )
    if int(modifier_indicator) == 1 and not modifiers:
        return ProcedureEditResult(
            **base,
            outcome="MODIFIER_EVIDENCE_MISSING",
            status="NOT_EVALUABLE",
            reason_code="EDIT_MODIFIER_EVIDENCE_MISSING",
            message="The fictional rule permits modifier review, but no modifier evidence was supplied.",
        )
    if int(modifier_indicator) == 1:
        return ProcedureEditResult(
            **base,
            outcome="MODIFIER_REVIEW_REQUIRED",
            status="REVIEW",
            reason_code="EDIT_MODIFIER_REVIEW_REQUIRED",
            message="A modifier is present; its validity requires human review and is not presumed.",
        )
    if strict:
        raise NCCIProcedureEditError(
            "An active incompatible pair matched a fictional procedure-edit fixture.",
            reason_code="NCCI_DEMO_ACTIVE_PAIR",
            context={"rule_id": rule_id, "claim_id": claim_id, "line_ids": line_ids},
        )
    return ProcedureEditResult(
        **base,
        outcome="APPLICABLE_INCOMPATIBLE_PAIR",
        status="REVIEW",
        reason_code="DEMO_EDIT_PAIR_MATCHED",
        message="The supplied fictional pair fixture matched; review the service context.",
    )


def evaluate_procedure_pairs(
    lines: pd.DataFrame,
    rules: pd.DataFrame | None,
    *,
    strict: bool = False,
    official_ncci_available: bool = False,
) -> list[ProcedureEditResult]:
    """Check same-source/provider/patient/date pairs against unofficial demo rules.

    Effective dates are inclusive at the start and exclusive at deletion: a rule
    is active when ``service_date >= effective_date`` and before ``deletion_date``.
    """
    if lines.empty:
        return []
    required = {"source", "claim_id", "line_id", "provider_id", "patient_id", "service_date", "code_system", "cpt_code"}
    if not required.issubset(lines.columns):
        missing = sorted(required - set(lines.columns))
        return [ProcedureEditResult(
            source=str(lines["source"].iloc[0]) if "source" in lines and len(lines) else "UNKNOWN",
            claim_id=None, line_ids=(), rule_id=None, outcome="MISSING_PROCEDURE_EVIDENCE",
            status="NOT_EVALUABLE", reason_code="PROCEDURE_FIELDS_MISSING",
            message=f"Required procedure-pair evidence is unavailable: {', '.join(missing)}.",
            service_date=None, setting=None, modifier_evidence=(),
            reference_origin="No compatible reference was evaluated.",
            official_reference_status="UNAVAILABLE",
        )]

    frames: list[ProcedureEditResult] = []
    demo_lines = lines.loc[lines["code_system"].astype("string").eq("DEMO")].copy()
    unsupported_lines = lines.loc[~lines.index.isin(demo_lines.index)]
    for row in unsupported_lines.itertuples(index=False):
        frames.append(ProcedureEditResult(
            source=str(getattr(row, "source")), claim_id=str(getattr(row, "claim_id")),
            line_ids=(str(getattr(row, "line_id")),), rule_id=None,
            outcome="UNSUPPORTED_CODE_SYSTEM", status="NOT_EVALUABLE",
            reason_code="OFFICIAL_REFERENCE_UNAVAILABLE",
            message="No licensed, version-compatible official NCCI reference is available for this code system.",
            service_date=_day(getattr(row, "service_date")).date().isoformat() if _day(getattr(row, "service_date")) is not None else None,
            setting=str(getattr(row, "setting", "")) or None,
            modifier_evidence=tuple([str(getattr(row, "modifier"))]) if _present(getattr(row, "modifier", None)) else (),
            reference_origin="Official NCCI reference unavailable; fictional DEMO rules are not applied.",
            official_reference_status="UNAVAILABLE",
        ))
    if demo_lines.empty:
        return frames

    demo_rules = rules.copy() if rules is not None else pd.DataFrame()
    if not demo_rules.empty:
        demo_rules = demo_rules.loc[
            demo_rules.get("rule_origin", pd.Series(index=demo_rules.index, dtype="object"))
            .astype("string").str.contains("Fictional|unofficial", case=False, na=False)
        ].copy()
    if demo_rules.empty:
        for row in demo_lines.itertuples(index=False):
            frames.append(ProcedureEditResult(
                source=str(getattr(row, "source")), claim_id=str(getattr(row, "claim_id")),
                line_ids=(str(getattr(row, "line_id")),), rule_id=None,
                outcome="OFFICIAL_REFERENCE_UNAVAILABLE", status="NOT_EVALUABLE",
                reason_code="NCCI_REFERENCE_UNAVAILABLE",
                message="The fictional demo rule table is unavailable; official NCCI edits are license-gated.",
                service_date=_day(getattr(row, "service_date")).date().isoformat() if _day(getattr(row, "service_date")) is not None else None,
                setting=str(getattr(row, "setting", "")) or None,
                modifier_evidence=(),
                reference_origin="Official NCCI reference unavailable.",
                official_reference_status="UNAVAILABLE",
            ))
        return frames

    demo_rules["_pair"] = demo_rules.apply(lambda row: _ordered_pair(str(row["code1"]), str(row["code2"])), axis=1)
    demo_rules["_effective"] = demo_rules["effective_date"].map(_day)
    demo_rules["_deletion"] = demo_rules["deletion_date"].map(_day)
    group_columns = ["source", "provider_id", "patient_id", "service_date"]
    seen: set[tuple[Any, ...]] = set()
    for _, group in demo_lines.groupby(group_columns, dropna=False, sort=False):
        group = group.copy()
        service_day = _day(group["service_date"].iloc[0])
        if service_day is None or group["cpt_code"].isna().any():
            for row in group.loc[group["cpt_code"].isna() | group["service_date"].isna()].itertuples(index=False):
                frames.append(ProcedureEditResult(
                    source=str(getattr(row, "source")), claim_id=str(getattr(row, "claim_id")),
                    line_ids=(str(getattr(row, "line_id")),), rule_id=None,
                    outcome="MISSING_PROCEDURE_OR_DATE", status="NOT_EVALUABLE",
                    reason_code="PROCEDURE_OR_DATE_EVIDENCE_MISSING",
                    message="A procedure code or service date is missing, so pair applicability cannot be evaluated.",
                    service_date=None, setting=str(getattr(row, "setting", "")) or None,
                    modifier_evidence=(), reference_origin=DEMO_ORIGIN,
                ))
            continue
        rows = list(group.index)
        group_had_rule = False
        for offset, left_index in enumerate(rows):
            for right_index in rows[offset + 1:]:
                left = group.loc[left_index]
                right = group.loc[right_index]
                if left["provider_id"] != right["provider_id"] or left["patient_id"] != right["patient_id"]:
                    continue
                pair = _ordered_pair(str(left["cpt_code"]), str(right["cpt_code"]))
                matches = demo_rules.loc[demo_rules["_pair"].map(lambda value: value == pair)]
                if matches.empty:
                    continue
                group_had_rule = True
                line_pair = group.loc[[left_index, right_index]].copy()
                settings = set(line_pair.get("setting", pd.Series(dtype="object")).dropna().astype(str).str.casefold())
                active = matches.loc[
                    matches["_effective"].map(lambda day: day is not None and day <= service_day)
                    & matches["_deletion"].map(lambda day: day is None or service_day < day)
                ]
                if not active.empty:
                    candidate_rules = active
                    applicable = candidate_rules.loc[candidate_rules["setting"].astype(str).str.casefold().isin(settings)]
                    if applicable.empty:
                        selected_rule = candidate_rules.iloc[0]
                    else:
                        selected_rule = applicable.iloc[0]
                    key = (str(selected_rule["rule_id"]), str(line_pair.iloc[0]["claim_id"]), tuple(sorted(line_pair["line_id"].astype(str))))
                    if key in seen:
                        continue
                    seen.add(key)
                    frames.append(_status_for_pair(line_pair, selected_rule, service_day, strict=strict))
                    continue
                future = matches.loc[matches["_effective"].map(lambda day: day is not None and service_day < day)]
                outcome = "FUTURE_EFFECTIVE_RULE" if not future.empty else "EXPIRED_RULE"
                selected_rule = (future if not future.empty else matches).iloc[0]
                frames.append(ProcedureEditResult(
                    source=str(left["source"]), claim_id=str(left["claim_id"]),
                    line_ids=tuple(sorted((str(left["line_id"]), str(right["line_id"])))),
                    rule_id=str(selected_rule["rule_id"]), outcome=outcome,
                    status="NOT_EVALUABLE", reason_code="EDIT_NOT_ACTIVE_ON_SERVICE_DATE",
                    message="A matching fictional rule exists but is outside its effective-date interval.",
                    service_date=service_day.date().isoformat(),
                    setting=",".join(sorted(settings)) or None,
                    modifier_evidence=(), reference_origin=str(selected_rule.get("rule_origin", DEMO_ORIGIN)),
                ))
        if not group_had_rule:
            first = group.iloc[0]
            frames.append(ProcedureEditResult(
                source=str(first["source"]),
                claim_id=",".join(sorted(group["claim_id"].astype(str).unique())),
                line_ids=tuple(sorted(group["line_id"].astype(str).unique())),
                rule_id=None,
                outcome="NO_APPLICABLE_EDIT",
                status="PASS",
                reason_code="NO_APPLICABLE_DEMO_EDIT",
                message="No procedure pair in this source-local provider/patient/date group matches the supplied fictional edit table.",
                service_date=service_day.date().isoformat(),
                setting=str(first.get("setting")) if _present(first.get("setting")) else None,
                modifier_evidence=(),
                reference_origin=DEMO_ORIGIN,
            ))
    return frames

