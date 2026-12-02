"""Vectorized, review-first claim checks with standardized audit findings."""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

import pandas as pd

from payer_audit.claims_processing import (
    peer_reference_lookup,
    validate_batch_joins,
)
from payer_audit.exceptions import NCCIProcedureEditError, PayerAuditError, SchemaValidationError
from payer_audit.ingest import ClaimSource, NormalizedBatch
from payer_audit.rules import ProcedureEditResult, evaluate_procedure_pairs


ENGINE_VERSION = "0.3.0"
ALLOWED_STATUSES = {"PASS", "REVIEW", "INVALID", "NOT_EVALUABLE"}


def _jsonable(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _date_string(value: Any) -> str | None:
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(parsed) else pd.Timestamp(parsed).date().isoformat()


@dataclass
class AuditFinding:
    audit_id: str
    source: str
    cohort_or_profile: str | None
    claim_id: str | None
    line_id: str | None
    provider_id: str | None
    rule_id: str
    reason_code: str
    status: str
    message: str
    evidence: dict[str, Any]
    reference_origin: str | None
    audit_cutoff: str | None
    audit_timestamp: str
    engine_version: str = ENGINE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class AuditResult:
    source: str
    cohort_or_profile: str | None
    findings: list[AuditFinding]
    summary: dict[str, Any]
    join_report: dict[str, Any]
    runtime_seconds: float
    peer_reference_rows: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for finding in self.findings:
            row = finding.to_dict()
            row["evidence"] = json.dumps(row["evidence"], sort_keys=True, default=str)
            rows.append(row)
        return pd.DataFrame(rows)


class ClaimAuditEngine:
    """Run supported source-local checks and return review findings, never verdicts."""

    def __init__(self, *, engine_version: str = ENGINE_VERSION) -> None:
        self.engine_version = engine_version
        self._findings: list[AuditFinding] = []
        self._batch: NormalizedBatch | None = None
        self._cutoff: pd.Timestamp | None = None
        self._audit_timestamp = datetime.now(timezone.utc).isoformat()
        self._execution_errors: list[dict[str, Any]] = []
        self._peer_reference_rows = pd.DataFrame()

    def _add(
        self,
        *,
        rule_id: str,
        status: str,
        reason_code: str,
        message: str,
        claim_id: Any = None,
        line_id: Any = None,
        provider_id: Any = None,
        evidence: dict[str, Any] | None = None,
        reference_origin: str | None = None,
    ) -> AuditFinding:
        if status not in ALLOWED_STATUSES:
            raise ValueError(f"Unsupported audit finding status: {status}")
        assert self._batch is not None
        claim = None if claim_id is None or pd.isna(claim_id) else str(claim_id)
        line = None if line_id is None or pd.isna(line_id) else str(line_id)
        provider = None if provider_id is None or pd.isna(provider_id) else str(provider_id)
        identity = "|".join((self._batch.source, str(self._batch.cohort or self._batch.profile or ""), rule_id, claim or "", line or "", reason_code))
        audit_id = str(uuid.uuid5(uuid.NAMESPACE_URL, identity))
        finding = AuditFinding(
            audit_id=audit_id,
            source=self._batch.source,
            cohort_or_profile=self._batch.cohort or self._batch.profile,
            claim_id=claim,
            line_id=line,
            provider_id=provider,
            rule_id=rule_id,
            reason_code=reason_code,
            status=status,
            message=message,
            evidence=_jsonable(evidence or {}),
            reference_origin=reference_origin,
            audit_cutoff=self._cutoff.date().isoformat() if self._cutoff is not None else None,
            audit_timestamp=self._audit_timestamp,
            engine_version=self.engine_version,
        )
        self._findings.append(finding)
        return finding

    @staticmethod
    def _bad_amount_mask(values: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(values, errors="coerce")
        finite = numeric.map(lambda value: bool(math.isfinite(float(value))) if pd.notna(value) else True)
        not_numeric = values.notna() & numeric.isna()
        return not_numeric | ~finite | numeric.lt(0).fillna(False)

    @staticmethod
    def _record_keys(frame: pd.DataFrame, mask: pd.Series, *, line: bool = False) -> list[dict[str, Any]]:
        fields = [column for column in ("claim_id", "line_id" if line else None, "provider_id") if column and column in frame]
        return frame.loc[mask, fields].head(10).astype("string").to_dict(orient="records")

    def _summary_check(
        self,
        rule_id: str,
        *,
        status: str,
        reason_code: str,
        message: str,
        numerator: int = 0,
        denominator: int = 0,
        reference_origin: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        evidence = {"affected_rows": int(numerator), "eligible_rows": int(denominator)}
        evidence.update(details or {})
        self._add(
            rule_id=rule_id,
            status=status,
            reason_code=reason_code,
            message=message,
            evidence=evidence,
            reference_origin=reference_origin,
        )

    def _object_validation_demo(self, batch: NormalizedBatch) -> None:
        from payer_audit.schemas import ClaimHeader, ProcedureLine, Provider

        objects = []
        for _, row in batch.providers.head(5).iterrows():
            objects.append(("provider", Provider, {key: row.get(key) for key in ("source", "provider_id", "specialty", "facility_type", "region", "network_status", "effective_from", "effective_to")}))
        for _, row in batch.claims.head(5).iterrows():
            objects.append(("claim", ClaimHeader, {key: row.get(key) for key in ("source", "claim_id", "provider_id", "patient_id", "claim_start_date", "claim_end_date", "submission_date", "setting", "currency", "reimbursed_amt", "billed_amt")}))
        for _, row in batch.lines.head(5).iterrows():
            allowed = {
                key: row.get(key)
                for key in (
                    "source", "claim_id", "line_id", "provider_id", "patient_id", "service_date", "specialty",
                    "code_system", "cpt_code", "procedure_category", "units", "billed_amt", "currency", "modifier", "place_of_service",
                )
            }
            objects.append(("procedure_line", ProcedureLine, allowed))
        valid = 0
        failures: list[dict[str, Any]] = []
        for object_type, constructor, values in objects:
            try:
                constructor(**values)
                valid += 1
            except PayerAuditError as exc:
                failures.append({"object_type": object_type, "reason_code": exc.reason_code, **exc.context})
        if failures:
            self._summary_check(
                "DOMAIN_OBJECT_VALIDATION", status="INVALID", reason_code="DOMAIN_OBJECT_SAMPLE_INVALID",
                message="Representative domain rows failed object-level validation.", numerator=len(failures), denominator=len(objects),
                details={"samples": failures[:10]},
            )
        else:
            self._summary_check(
                "DOMAIN_OBJECT_VALIDATION", status="PASS", reason_code="DOMAIN_OBJECT_SAMPLE_VALID",
                message="Representative Provider, ClaimHeader and ProcedureLine records passed object-level validation.",
                numerator=0, denominator=len(objects),
            )

    def _schema_and_date_checks(self, batch: NormalizedBatch) -> None:
        claims = batch.claims
        lines = batch.lines
        required_claim = ["source", "claim_id", "provider_id", "patient_id"]
        missing_claim_cols = sorted(set(required_claim) - set(claims.columns))
        if missing_claim_cols:
            self._summary_check("CLAIM_SCHEMA", status="INVALID", reason_code="CLAIM_COLUMNS_MISSING", message="Claim table lacks required identifier columns.", numerator=1, denominator=1, details={"missing_columns": missing_claim_cols})
        else:
            self._summary_check("CLAIM_SCHEMA", status="PASS", reason_code="CLAIM_SCHEMA_VALID", message="Required claim identifier columns are present.", denominator=len(claims))
        if claims.empty:
            return
        for start_key, end_key, rule in (("claim_start_date", "claim_end_date", "CLAIM_DATE_CHRONOLOGY"),):
            if start_key not in claims or end_key not in claims:
                self._summary_check(rule, status="NOT_EVALUABLE", reason_code="CLAIM_DATE_FIELDS_UNAVAILABLE", message="The source does not expose both claim service-period dates.", denominator=len(claims))
                continue
            start = pd.to_datetime(claims[start_key], errors="coerce")
            end = pd.to_datetime(claims[end_key], errors="coerce")
            missing = start.isna() | end.isna()
            invalid = (~missing) & start.gt(end)
            if invalid.any():
                for index in claims.index[invalid][:1000]:
                    row = claims.loc[index]
                    self._add(rule_id=rule, status="INVALID", reason_code="CLAIM_DATE_RANGE_INVALID", message="Claim start date is after claim end date.", claim_id=row.get("claim_id"), provider_id=row.get("provider_id"), evidence={"claim_start_date": _date_string(row.get(start_key)), "claim_end_date": _date_string(row.get(end_key))})
            self._summary_check(rule, status="INVALID" if invalid.any() else "PASS", reason_code="CLAIM_DATE_RANGE_INVALID" if invalid.any() else "CLAIM_DATE_CHRONOLOGY_VALID", message="Claim service-period dates were checked for chronological order.", numerator=int(invalid.sum()), denominator=int((~missing).sum()), details={"missing_date_rows": int(missing.sum())})
        if "submission_date" in claims and "claim_end_date" in claims:
            submitted = pd.to_datetime(claims["submission_date"], errors="coerce")
            end = pd.to_datetime(claims["claim_end_date"], errors="coerce")
            comparable = submitted.notna() & end.notna()
            invalid = comparable & submitted.lt(end)
            self._summary_check("SUBMISSION_CHRONOLOGY", status="INVALID" if invalid.any() else "PASS", reason_code="SUBMISSION_BEFORE_SERVICE_END" if invalid.any() else "SUBMISSION_CHRONOLOGY_VALID", message="Submission dates were checked only where the source supplies them.", numerator=int(invalid.sum()), denominator=int(comparable.sum()), details={"submission_dates_missing": int(submitted.isna().sum())})
            for index in claims.index[invalid][:1000]:
                row = claims.loc[index]
                self._add(rule_id="SUBMISSION_CHRONOLOGY", status="INVALID", reason_code="SUBMISSION_BEFORE_SERVICE_END", message="Submission date precedes claim service-period end.", claim_id=row.get("claim_id"), provider_id=row.get("provider_id"), evidence={"claim_end_date": _date_string(row.get("claim_end_date")), "submission_date": _date_string(row.get("submission_date"))})
        if not lines.empty:
            if "service_date" in lines:
                service = pd.to_datetime(lines["service_date"], errors="coerce")
                missing = service.isna()
                self._summary_check("SERVICE_DATE", status="NOT_EVALUABLE" if missing.any() else "PASS", reason_code="SERVICE_DATE_MISSING" if missing.any() else "SERVICE_DATE_PRESENT", message="Service-line dates were checked where supplied.", numerator=int(missing.sum()), denominator=len(lines))
                for index in lines.index[missing][:1000]:
                    row = lines.loc[index]
                    self._add(rule_id="SERVICE_DATE", status="INVALID", reason_code="SERVICE_DATE_MISSING", message="A genuine claim line has no parseable service date.", claim_id=row.get("claim_id"), line_id=row.get("line_id"), provider_id=row.get("provider_id"))

    def _foreign_key_checks(self, batch: NormalizedBatch) -> None:
        claims = batch.claims
        for field_name, table, key, rule_id in (
            ("provider_id", batch.providers, "provider_id", "PROVIDER_FOREIGN_KEY"),
            ("patient_id", batch.beneficiaries, "patient_id", "PATIENT_FOREIGN_KEY"),
        ):
            if claims.empty or table.empty or field_name not in claims or key not in table:
                self._summary_check(rule_id, status="NOT_EVALUABLE", reason_code=f"{rule_id}_UNAVAILABLE", message=f"Source-local {field_name} evidence is not available.", denominator=len(claims))
                continue
            values = set(table[key].dropna().astype(str))
            missing = claims[field_name].isna() | ~claims[field_name].astype(str).isin(values)
            for index in claims.index[missing][:1000]:
                row = claims.loc[index]
                self._add(rule_id=rule_id, status="INVALID", reason_code=f"UNKNOWN_{field_name.upper()}", message=f"Claim refers to a {field_name} absent from the source-local reference table.", claim_id=row.get("claim_id"), provider_id=row.get("provider_id"), evidence={"reference_rows": len(table)})
            self._summary_check(rule_id, status="INVALID" if missing.any() else "PASS", reason_code=f"UNKNOWN_{field_name.upper()}" if missing.any() else f"{rule_id}_VALID", message=f"Source-local claim {field_name} keys were validated.", numerator=int(missing.sum()), denominator=len(claims), details={"reference_rows": len(table)})

    def _amount_checks(self, batch: NormalizedBatch) -> None:
        for frame, amount_field, rule_id, grain in (
            (batch.claims, "reimbursed_amt", "REIMBURSEMENT_AMOUNT", "claim"),
            (batch.claims, "billed_amt", "CLAIM_SUBMITTED_CHARGE", "claim"),
            (batch.lines, "billed_amt", "LINE_SUBMITTED_CHARGE", "line"),
        ):
            if amount_field not in frame or frame.empty:
                self._summary_check(rule_id, status="NOT_EVALUABLE", reason_code="AMOUNT_FIELD_UNAVAILABLE", message=f"No {grain}-level {amount_field} field is available.", denominator=len(frame))
                continue
            observed = frame[amount_field].notna()
            if not observed.any():
                self._summary_check(rule_id, status="NOT_EVALUABLE", reason_code="AMOUNT_VALUES_UNAVAILABLE", message=f"The source has no observed {amount_field} values; no substitute amount was used.", denominator=len(frame), details={"missing_rows": len(frame)})
                continue
            bad = self._bad_amount_mask(frame[amount_field])
            for index in frame.index[bad][:1000]:
                row = frame.loc[index]
                self._add(rule_id=rule_id, status="INVALID", reason_code="AMOUNT_INVALID", message=f"Observed {amount_field} is negative, nonfinite or nonnumeric.", claim_id=row.get("claim_id"), line_id=row.get("line_id"), provider_id=row.get("provider_id"), evidence={"field": amount_field, "value": _jsonable(row.get(amount_field)), "currency": row.get("currency")})
            currency = frame.get("currency", pd.Series(pd.NA, index=frame.index)).dropna().astype(str).unique()
            mixed = len(currency) > 1
            status = "INVALID" if bad.any() or mixed else "PASS"
            self._summary_check(rule_id, status=status, reason_code="AMOUNT_OR_CURRENCY_INVALID" if status == "INVALID" else "AMOUNT_VALUES_VALID", message=f"Observed {amount_field} values were checked independently of other monetary measures.", numerator=int(bad.sum()), denominator=int(observed.sum()), details={"missing_rows": int((~observed).sum()), "currencies": sorted(currency), "mixed_currency": mixed})
        if batch.lines.empty:
            self._summary_check("LINE_AMOUNT_CURRENCY", status="NOT_EVALUABLE", reason_code="NO_CLAIM_LINES", message="No genuine procedure lines are available for line-level amount validation.")

    def _line_reconciliation(self, batch: NormalizedBatch) -> None:
        claims, lines = batch.claims, batch.lines
        if batch.source != "SYNTH" or claims.empty or lines.empty or "billed_cents" not in claims or "billed_cents" not in lines:
            self._summary_check("CLAIM_LINE_CENTS_RECONCILIATION", status="NOT_EVALUABLE", reason_code="INTEGER_CENTS_RECONCILIATION_UNAVAILABLE", message="Exact integer-cent claim-line reconciliation is implemented only for Track C, where both cents fields exist.", denominator=len(claims))
            return
        grouped = lines.groupby(["source", "claim_id"], as_index=False).agg(line_total_cents=("billed_cents", "sum"))
        totals = claims[["source", "claim_id", "billed_cents"]].merge(grouped, on=["source", "claim_id"], how="left", validate="one_to_one")
        mismatch = totals["billed_cents"].ne(totals["line_total_cents"])
        for row in totals.loc[mismatch].head(1000).itertuples(index=False):
            self._add(rule_id="CLAIM_LINE_CENTS_RECONCILIATION", status="INVALID", reason_code="CLAIM_LINE_CENTS_MISMATCH", message="Claim billed cents do not equal the sum of its source-local line billed cents.", claim_id=row.claim_id, evidence={"claim_billed_cents": int(row.billed_cents), "line_total_cents": int(row.line_total_cents)})
        self._summary_check("CLAIM_LINE_CENTS_RECONCILIATION", status="INVALID" if mismatch.any() else "PASS", reason_code="CLAIM_LINE_CENTS_MISMATCH" if mismatch.any() else "CLAIM_LINE_CENTS_RECONCILED", message="Track C claim totals were reconciled using integer cents.", numerator=int(mismatch.sum()), denominator=len(totals), reference_origin="Track C synthetic source-specific claims and lines")

    def _duplicates(self, batch: NormalizedBatch) -> None:
        lines = batch.lines
        if lines.empty:
            self._summary_check("DUPLICATE_BILLING_FINGERPRINT", status="NOT_EVALUABLE", reason_code="NO_CLAIM_LINES", message="The source does not provide independently billed claim lines.")
            return
        work = lines.copy()
        observation_window = "retrospective whole supplied source table"
        unknown_submission = 0
        if self._cutoff is not None:
            if "service_date" not in work:
                self._summary_check("DUPLICATE_BILLING_FINGERPRINT", status="NOT_EVALUABLE", reason_code="CUTOFF_DATE_UNAVAILABLE", message="Service dates are required for a point-in-time duplicate signal.", denominator=len(work))
                return
            service = pd.to_datetime(work["service_date"], errors="coerce")
            eligible = service.le(self._cutoff)
            if "submission_date" in work:
                submitted = pd.to_datetime(work["submission_date"], errors="coerce")
                unknown_submission = int((eligible & submitted.isna()).sum())
                eligible &= submitted.notna() & submitted.le(self._cutoff)
            work = work.loc[eligible].copy()
            observation_window = f"point-in-time through {self._cutoff.date().isoformat()}; service and known submission dates at or before cutoff; equal timestamps included"
        if work.empty:
            self._summary_check("DUPLICATE_BILLING_FINGERPRINT", status="NOT_EVALUABLE", reason_code="NO_RECORDS_AT_CUTOFF", message="No claim lines satisfy the requested audit cutoff.", denominator=len(lines), details={"observation_window": observation_window, "unknown_submission_rows": unknown_submission})
            return
        code_field = "cpt_code" if "cpt_code" in work and work["cpt_code"].notna().any() else "procedure_category"
        fingerprint = [column for column in ("source", "provider_id", "patient_id", "service_date", code_field, "units", "billed_amt", "currency", "setting") if column in work]
        work["_fingerprint"] = pd.util.hash_pandas_object(work[fingerprint].astype("string"), index=False).astype("string")
        duplicated = work.groupby("_fingerprint", dropna=False).filter(lambda group: len(group) > 1)
        suspected_groups = 0
        for _, group in duplicated.groupby("_fingerprint", sort=False):
            claim_ids = sorted(group["claim_id"].dropna().astype(str).unique())
            if len(claim_ids) < 2:
                continue
            suspected_groups += 1
            first = group.iloc[0]
            self._add(
                rule_id="DUPLICATE_BILLING_FINGERPRINT", status="REVIEW", reason_code="REPEATED_BILLING_FINGERPRINT",
                message="Repeated observable billing attributes require review; repeated services can be legitimate.",
                claim_id=claim_ids[0], line_id=str(first.get("line_id")), provider_id=first.get("provider_id"),
                evidence={"affected_claim_ids": claim_ids, "affected_line_ids": group.get("line_id", pd.Series(dtype="object")).astype(str).tolist(), "fingerprint_fields": fingerprint, "observation_window": observation_window, "interpretation": "suspected repeated billing signal; not a fraud determination"},
            )
        self._summary_check(
            "DUPLICATE_BILLING_FINGERPRINT", status="REVIEW" if suspected_groups else "PASS",
            reason_code="REPEATED_BILLING_FINGERPRINT" if suspected_groups else "NO_REPEATED_FINGERPRINTS",
            message="Observable billing fingerprints were checked within the stated batch or cutoff window.",
            numerator=suspected_groups, denominator=len(work), details={"observation_window": observation_window, "unknown_submission_rows": unknown_submission, "fingerprint_fields": fingerprint, "groups_requiring_review": suspected_groups},
        )

    def _lines_available_at_cutoff(self, lines: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        if self._cutoff is None or lines.empty:
            return lines.copy(), {"rows_before": int(len(lines)), "rows_after": int(len(lines)), "unknown_submission_rows": 0}
        if "service_date" not in lines:
            return lines.iloc[0:0].copy(), {"rows_before": int(len(lines)), "rows_after": 0, "unknown_submission_rows": int(len(lines))}
        service = pd.to_datetime(lines["service_date"], errors="coerce")
        eligible = service.notna() & service.le(self._cutoff)
        unknown_submission = 0
        if "submission_date" in lines:
            submitted = pd.to_datetime(lines["submission_date"], errors="coerce")
            unknown_submission = int((eligible & submitted.isna()).sum())
            eligible &= submitted.notna() & submitted.le(self._cutoff)
        selected = lines.loc[eligible].copy()
        return selected, {
            "rows_before": int(len(lines)),
            "rows_after": int(len(selected)),
            "unknown_submission_rows": unknown_submission,
        }

    def _documentation(self, batch: NormalizedBatch) -> None:
        lines, docs = batch.lines, batch.service_documentation
        if batch.source != "SYNTH" or lines.empty or docs.empty:
            self._summary_check("SERVICE_DOCUMENTATION", status="NOT_EVALUABLE", reason_code="OBSERVABLE_DOCUMENTATION_UNAVAILABLE", message="Observable Track C service documentation is not available for this source.", denominator=len(lines))
            return
        line_frame, cutoff_coverage = self._lines_available_at_cutoff(lines)
        if line_frame.empty:
            self._summary_check("SERVICE_DOCUMENTATION", status="NOT_EVALUABLE", reason_code="NO_DOCUMENTABLE_LINES_AT_CUTOFF", message="No eligible service lines were known at the audit cutoff.", denominator=0, details={"cutoff_coverage": cutoff_coverage})
            return
        scoped = [column for column in ("source", "claim_id", "line_id") if column in line_frame.columns and column in docs.columns]
        doc_frame = docs.copy()
        if self._cutoff is not None:
            observed_at = pd.to_datetime(doc_frame.get("observed_at"), errors="coerce")
            doc_frame = doc_frame.loc[observed_at.notna() & observed_at.le(self._cutoff)]
        if doc_frame.duplicated(scoped).any():
            self._summary_check("SERVICE_DOCUMENTATION", status="INVALID", reason_code="DOCUMENTATION_KEY_DUPLICATE", message="Observable documentation keys are not unique at the line grain.", numerator=int(doc_frame.duplicated(scoped, keep=False).sum()), denominator=len(doc_frame))
            doc_frame = doc_frame.drop_duplicates(scoped, keep="last")
        docs_index = doc_frame.set_index(scoped, drop=False)
        review_count = 0
        observed_count = 0
        for row in line_frame.itertuples(index=False):
            key = tuple(getattr(row, key) for key in scoped)
            try:
                doc = docs_index.loc[key]
            except KeyError:
                review_count += 1
                self._add(rule_id="SERVICE_DOCUMENTATION", status="REVIEW", reason_code="DOCUMENTATION_NOT_OBSERVED_AT_CUTOFF", message="No compatible observable service documentation was available at the audit cutoff; absence is not proof that service was not delivered.", claim_id=getattr(row, "claim_id"), line_id=getattr(row, "line_id"), provider_id=getattr(row, "provider_id"), evidence={"observation_window": "point-in-time cutoff" if self._cutoff is not None else "retrospective available documentation", "service_date": _date_string(getattr(row, "service_date", None))})
                continue
            if isinstance(doc, pd.DataFrame):
                doc = doc.iloc[0]
            status = str(doc.get("documentation_status", "missing"))
            observed_at = pd.to_datetime(doc.get("observed_at"), errors="coerce")
            if status == "missing" or pd.isna(observed_at) or (self._cutoff is not None and observed_at > self._cutoff):
                review_count += 1
                self._add(rule_id="SERVICE_DOCUMENTATION", status="REVIEW", reason_code="DOCUMENTATION_NOT_OBSERVED_AT_CUTOFF", message="Documentation is missing or was not observable by the cutoff; this is a review signal, not proof of phantom billing.", claim_id=getattr(row, "claim_id"), line_id=getattr(row, "line_id"), provider_id=getattr(row, "provider_id"), evidence={"documentation_status": status, "observed_at": _date_string(doc.get("observed_at")), "audit_cutoff": self._cutoff.date().isoformat() if self._cutoff is not None else None})
                continue
            expected_code = getattr(row, "cpt_code", None)
            documented_code = doc.get("documented_code")
            expected_units = getattr(row, "units", None)
            documented_units = doc.get("documented_units")
            code_mismatch = pd.notna(expected_code) and pd.notna(documented_code) and str(expected_code) != str(documented_code)
            units_mismatch = pd.notna(expected_units) and pd.notna(documented_units) and float(expected_units) != float(documented_units)
            if code_mismatch or units_mismatch:
                review_count += 1
                self._add(rule_id="SERVICE_DOCUMENTATION", status="REVIEW", reason_code="DOCUMENTED_SERVICE_MISMATCH", message="Observable documentation differs from a billed line; human review is required.", claim_id=getattr(row, "claim_id"), line_id=getattr(row, "line_id"), provider_id=getattr(row, "provider_id"), evidence={"billed_code": _jsonable(expected_code), "documented_code": _jsonable(documented_code), "billed_units": _jsonable(expected_units), "documented_units": _jsonable(documented_units), "observed_at": _date_string(doc.get("observed_at"))}, reference_origin="Observable Track C synthetic documentation; no hidden occurrence truth accessed")
            else:
                observed_count += 1
        self._summary_check("SERVICE_DOCUMENTATION", status="REVIEW" if review_count else "PASS", reason_code="DOCUMENTATION_REVIEW_SIGNALS" if review_count else "DOCUMENTATION_MATCHED", message="Observable documentation was compared with billed fields at the line grain. A match does not prove delivery, and missing evidence does not prove phantom billing.", numerator=review_count, denominator=len(line_frame), reference_origin="Track C service_documentation_demo only", details={"observable_matching_rows": observed_count, "review_signal_rows": review_count, "hidden_truth_loaded": False, "audit_cutoff": self._cutoff.date().isoformat() if self._cutoff is not None else None, "cutoff_coverage": cutoff_coverage})

    def _procedure_reference(self, batch: NormalizedBatch) -> None:
        lines = batch.lines
        if lines.empty:
            self._summary_check("PROCEDURE_REFERENCE", status="NOT_EVALUABLE", reason_code="NO_CLAIM_LINES", message="No genuine claim lines are available for procedure validation.")
            return
        if batch.source == "SYNTH" and not batch.procedure_catalog.empty:
            valid_codes = set(batch.procedure_catalog["procedure_code"].astype(str))
            code_system = lines.get("code_system", pd.Series(index=lines.index, dtype="object")).astype("string")
            relevant = code_system.eq("DEMO")
            missing = relevant & (lines["cpt_code"].isna() | ~lines["cpt_code"].astype(str).isin(valid_codes))
            for index in lines.index[missing][:1000]:
                row = lines.loc[index]
                self._add(rule_id="PROCEDURE_REFERENCE", status="INVALID", reason_code="UNKNOWN_DEMO_PROCEDURE_CODE", message="A fictional DEMO procedure code was not present in the compatible Track C catalog.", claim_id=row.get("claim_id"), line_id=row.get("line_id"), provider_id=row.get("provider_id"), evidence={"code_system": row.get("code_system"), "code": row.get("cpt_code")}, reference_origin="Track C fictional procedure_catalog")
            self._summary_check("PROCEDURE_REFERENCE", status="INVALID" if missing.any() else "PASS", reason_code="UNKNOWN_DEMO_PROCEDURE_CODE" if missing.any() else "DEMO_CODE_VALID", message="Fictional DEMO codes were checked only against the matching fictional catalog.", numerator=int(missing.sum()), denominator=int(relevant.sum()), reference_origin="Track C fictional procedure_catalog")
            return
        self._summary_check("PROCEDURE_REFERENCE", status="NOT_EVALUABLE", reason_code="COMPATIBLE_PROCEDURE_REFERENCE_UNAVAILABLE", message="No authorized version-compatible CPT/HCPCS or ICD procedure reference is available for this source; codes were not treated as DEMO.", denominator=len(lines))

    def _peer_reference(self, batch: NormalizedBatch) -> None:
        peer_rows, report = peer_reference_lookup(batch)
        if report.get("status") == "SUPPORTED_RETROSPECTIVE_LOOKUP":
            self._peer_reference_rows = peer_rows.copy()
            matched = int(report.get("matched_rows", 0))
            total = int(report.get("rows_before", 0))
            self._summary_check("PEER_REFERENCE_LOOKUP", status="PASS" if matched else "NOT_EVALUABLE", reason_code="PEER_REFERENCE_FOUND" if matched else "PEER_REFERENCE_UNMATCHED", message="Compatible source-local peer support was attached without calculating anomaly scores.", numerator=total - matched, denominator=total, reference_origin=report.get("reference_origin"), details={**report, "historical_feature_use": "retrospective only"})
        else:
            self._peer_reference_rows = pd.DataFrame()
            self._summary_check("PEER_REFERENCE_LOOKUP", status="NOT_EVALUABLE", reason_code="PEER_REFERENCE_UNAVAILABLE", message=report.get("reason", "Peer reference is unavailable."), denominator=int(report.get("rows_before", 0)), reference_origin=report.get("reference_origin"), details=report)

    def _ncci_checks(self, batch: NormalizedBatch) -> None:
        lines, cutoff_coverage = self._lines_available_at_cutoff(batch.lines)
        if lines.empty:
            self._summary_check("NCCI_PROCEDURE_PAIR", status="NOT_EVALUABLE", reason_code="NO_CLAIM_LINES_AT_CUTOFF" if self._cutoff is not None else "NO_CLAIM_LINES", message="No eligible genuine procedure lines are available for a procedure-pair check.", denominator=int(cutoff_coverage["rows_before"]), details={"cutoff_coverage": cutoff_coverage})
            return
        rule_rows = evaluate_procedure_pairs(lines, batch.coding_rules_demo, strict=False, official_ncci_available=False)
        if not rule_rows:
            if batch.source == "SYNTH":
                self._summary_check("NCCI_PROCEDURE_PAIR", status="PASS", reason_code="NO_APPLICABLE_DEMO_EDIT", message="No active fictional incompatible pair was observed among evaluated DEMO line pairs.", denominator=len(lines), reference_origin="Fictional Track C coding_rules_demo; unofficial, not CMS NCCI", details={"cutoff_coverage": cutoff_coverage})
            else:
                self._summary_check("NCCI_PROCEDURE_PAIR", status="NOT_EVALUABLE", reason_code="OFFICIAL_NCCI_UNAVAILABLE", message="Official NCCI is license-gated; no fictional rules were applied to this source.", denominator=len(lines), reference_origin="Official NCCI reference unavailable", details={"cutoff_coverage": cutoff_coverage})
            return
        for edit in rule_rows:
            if edit.status not in ALLOWED_STATUSES:
                continue
            if edit.status in {"REVIEW", "INVALID"}:
                self._add(rule_id="NCCI_PROCEDURE_PAIR", status=edit.status, reason_code=edit.reason_code, message=edit.message, claim_id=edit.claim_id, line_id=",".join(edit.line_ids) if edit.line_ids else None, evidence=edit.to_dict(), reference_origin=edit.reference_origin)
        counts: dict[str, int] = {}
        for edit in rule_rows:
            counts[edit.status] = counts.get(edit.status, 0) + 1
        status = "REVIEW" if counts.get("REVIEW", 0) or counts.get("INVALID", 0) else ("PASS" if counts.get("PASS", 0) else "NOT_EVALUABLE")
        self._summary_check("NCCI_PROCEDURE_PAIR", status=status, reason_code="NCCI_DEMO_REVIEW_SIGNALS" if status == "REVIEW" else "NCCI_REFERENCE_UNAVAILABLE" if status == "NOT_EVALUABLE" else "NCCI_DEMO_CHECK_COMPLETE", message="Procedure-pair results are synthetic demonstrations only; official NCCI status remains unavailable.", numerator=counts.get("REVIEW", 0) + counts.get("INVALID", 0), denominator=len(rule_rows), reference_origin="Fictional Track C coding_rules_demo; unofficial, not CMS NCCI", details={"outcomes_by_status": counts, "result_rows": len(rule_rows), "official_reference_status": "UNAVAILABLE"})

    def _source_summary(self, batch: NormalizedBatch) -> dict[str, Any]:
        frame = pd.DataFrame([finding.to_dict() for finding in self._findings])
        status_counts = {status: int(frame["status"].eq(status).sum()) if not frame.empty else 0 for status in sorted(ALLOWED_STATUSES)}
        denominator_claims = int(batch.claims["claim_id"].nunique()) if "claim_id" in batch.claims else 0
        affected: dict[str, set[str]] = {status: set() for status in ALLOWED_STATUSES}
        for finding in self._findings:
            if finding.claim_id:
                affected[finding.status].update(part for part in finding.claim_id.split(",") if part)
            for claim_id in finding.evidence.get("affected_claim_ids", []) if isinstance(finding.evidence, dict) else []:
                affected[finding.status].add(str(claim_id))
        return {
            "source": batch.source,
            "cohort_or_profile": batch.cohort or batch.profile,
            "claims_processed": int(len(batch.claims)),
            "claim_lines_processed": int(len(batch.lines)),
            "unique_providers": int(batch.providers.get("provider_id", pd.Series(dtype="object")).nunique()),
            "unique_claim_denominator": denominator_claims,
            "finding_level_counts": status_counts,
            "unique_claims_with_findings_by_status": {status: len(ids) for status, ids in affected.items()},
            "unique_claims_with_any_finding": len(set().union(*affected.values())) if affected else 0,
            "audit_coverage": {
                "supported_check_findings": int(sum(status_counts.values())),
                "claim_denominator": denominator_claims,
                "claim_row_coverage": (len(set().union(*affected.values())) / denominator_claims) if denominator_claims else 0.0,
                "line_denominator": int(len(batch.lines)),
                "rule_checks": sorted({finding.rule_id for finding in self._findings}),
            },
            "execution_errors": list(self._execution_errors),
            "labels_loaded": False,
            "hidden_service_truth_loaded": False,
            "official_ncci_status": "UNAVAILABLE; no official NCCI edits evaluated",
        }

    def audit(
        self,
        source: ClaimSource | NormalizedBatch,
        *,
        audit_cutoff: str | datetime | pd.Timestamp | None = None,
    ) -> AuditResult:
        started = time.perf_counter()
        self._findings = []
        self._execution_errors = []
        self._peer_reference_rows = pd.DataFrame()
        self._audit_timestamp = datetime.now(timezone.utc).isoformat()
        self._cutoff = pd.Timestamp(audit_cutoff).normalize() if audit_cutoff is not None else None
        if isinstance(source, ClaimSource):
            source.load()
            batch = source.normalize()
            adapter_validation = source.validate(batch)
        elif isinstance(source, NormalizedBatch):
            batch = source
            adapter_validation = {"source": batch.source, "provided_as_normalized_batch": True}
        else:
            raise TypeError("audit expects a ClaimSource adapter or a NormalizedBatch.")
        batch.assert_operationally_safe()
        self._batch = batch
        self._object_validation_demo(batch)
        self._schema_and_date_checks(batch)
        self._foreign_key_checks(batch)
        self._amount_checks(batch)
        self._line_reconciliation(batch)
        self._duplicates(batch)
        self._documentation(batch)
        self._procedure_reference(batch)
        self._peer_reference(batch)
        self._ncci_checks(batch)
        try:
            join_report = validate_batch_joins(batch)
        except (PayerAuditError, pd.errors.MergeError) as exc:
            join_report = {"source": batch.source, "status": "INVALID", "reason_code": getattr(exc, "reason_code", "JOIN_CARDINALITY_INVALID"), "message": str(exc)}
            self._add(rule_id="SOURCE_LOCAL_JOINS", status="INVALID", reason_code=join_report["reason_code"], message="A required source-local join failed its key or cardinality validation.", evidence={"details": getattr(exc, "context", {})})
        if join_report.get("source_local"):
            self._summary_check("SOURCE_LOCAL_JOINS", status="PASS", reason_code="SOURCE_LOCAL_JOINS_VALIDATED", message="Applicable source-local joins preserve the expected row counts and cardinalities.", denominator=len(batch.claims), details={"joins": join_report.get("joins", {})})
        elif join_report.get("status"):
            self._summary_check("SOURCE_LOCAL_JOINS", status="INVALID", reason_code=join_report.get("reason_code", "SOURCE_LOCAL_JOIN_INVALID"), message=join_report.get("message", "Source-local joins could not be validated."), denominator=len(batch.claims))
        self._summary_check("ADAPTER_VALIDATION", status="PASS", reason_code="SOURCE_ADAPTER_VALIDATED", message="The selected source adapter loaded one source/cohort without importing fraud labels or hidden truth.", denominator=len(batch.claims), details=adapter_validation)
        runtime = time.perf_counter() - started
        summary = self._source_summary(batch)
        summary["runtime_seconds"] = runtime
        return AuditResult(batch.source, batch.cohort or batch.profile, list(self._findings), summary, join_report, runtime, self._peer_reference_rows)


def summarize_findings(result: AuditResult) -> pd.DataFrame:
    """Finding counts and distinct affected claims with an explicit claim denominator."""
    denominator = int(result.summary["unique_claim_denominator"])
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[AuditFinding]] = {}
    for finding in result.findings:
        grouped.setdefault((finding.rule_id, finding.status), []).append(finding)
    for (rule_id, status), findings in sorted(grouped.items()):
        claim_ids: set[str] = set()
        for finding in findings:
            if finding.claim_id:
                claim_ids.update(part for part in finding.claim_id.split(",") if part)
            affected = finding.evidence.get("affected_claim_ids", []) if isinstance(finding.evidence, dict) else []
            claim_ids.update(map(str, affected))
        rows.append({
            "source": result.source,
            "cohort_or_profile": result.cohort_or_profile,
            "rule_id": rule_id,
            "status": status,
            "finding_count": len(findings),
            "unique_claims_affected": len(claim_ids),
            "unique_claim_denominator": denominator,
            "claim_coverage": len(claim_ids) / denominator if denominator else 0.0,
        })
    return pd.DataFrame(rows, columns=["source", "cohort_or_profile", "rule_id", "status", "finding_count", "unique_claims_affected", "unique_claim_denominator", "claim_coverage"])


def strict_demo_exception(rules: pd.DataFrame) -> dict[str, Any]:
    """Trigger and capture one known active fictional edit, separate from batch mode."""
    if rules.empty:
        return {"status": "NOT_RUN", "reason": "No fictional coding_rules_demo table is available."}
    candidates = rules.loc[pd.to_numeric(rules["modifier_indicator"], errors="coerce").eq(0)]
    if candidates.empty:
        return {"status": "NOT_RUN", "reason": "No modifier-free fictional pair exists for a direct exception fixture."}
    rule = candidates.iloc[0]
    service_day = pd.Timestamp(rule["effective_date"]).normalize() + pd.Timedelta(days=1)
    if pd.notna(rule.get("deletion_date")) and service_day >= pd.Timestamp(rule["deletion_date"]).normalize():
        return {"status": "NOT_RUN", "reason": "The selected fictional rule has no valid demonstration service date."}
    lines = pd.DataFrame([
        {"source": "SYNTH", "claim_id": "STRICT-DEMO-CLAIM", "line_id": "1", "provider_id": "STRICT-DEMO-PROVIDER", "patient_id": "STRICT-DEMO-PATIENT", "service_date": service_day, "setting": rule["setting"], "code_system": "DEMO", "cpt_code": rule["code1"], "modifier": ""},
        {"source": "SYNTH", "claim_id": "STRICT-DEMO-CLAIM", "line_id": "2", "provider_id": "STRICT-DEMO-PROVIDER", "patient_id": "STRICT-DEMO-PATIENT", "service_date": service_day, "setting": rule["setting"], "code_system": "DEMO", "cpt_code": rule["code2"], "modifier": ""},
    ])
    try:
        evaluate_procedure_pairs(lines, rules, strict=True)
    except NCCIProcedureEditError as exc:
        return {
            "status": "EXPECTED_EXCEPTION_CAPTURED",
            "exception_type": type(exc).__name__,
            "reason_code": exc.reason_code,
            "message": str(exc),
            "context": exc.context,
            "reference_origin": str(rule["rule_origin"]),
            "official_ncci_claim": False,
        }
    return {"status": "NO_EXCEPTION", "rule_id": str(rule["rule_id"]), "official_ncci_claim": False}

