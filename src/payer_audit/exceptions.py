"""Typed, context-rich exceptions used by the claim audit engine."""

from __future__ import annotations

from typing import Any


class PayerAuditError(Exception):
    """Base exception with a stable reason code and safe diagnostic context."""

    default_reason_code = "PAYER_AUDIT_ERROR"

    def __init__(
        self,
        message: str,
        *,
        reason_code: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code or self.default_reason_code
        self.context = dict(context or {})


class SchemaValidationError(PayerAuditError):
    default_reason_code = "SCHEMA_INVALID"


class InvalidClaimDateError(PayerAuditError):
    default_reason_code = "CLAIM_DATE_INVALID"


class InvalidAmountError(PayerAuditError):
    default_reason_code = "AMOUNT_INVALID"


class InvalidProcedureCodeError(PayerAuditError):
    default_reason_code = "PROCEDURE_CODE_INVALID"


class UnknownProviderError(PayerAuditError):
    default_reason_code = "PROVIDER_UNKNOWN"


class UnknownPatientError(PayerAuditError):
    default_reason_code = "PATIENT_UNKNOWN"


class UnsupportedSourceError(PayerAuditError):
    default_reason_code = "SOURCE_UNSUPPORTED"


class NCCIProcedureEditError(PayerAuditError):
    """Raised only for an active fictional edit in strict demonstration mode."""

    default_reason_code = "NCCI_DEMO_EDIT_REVIEW"

