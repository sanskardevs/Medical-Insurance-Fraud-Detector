"""Small source-aware domain objects for object-level validation and viva demos."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from payer_audit.exceptions import (
    InvalidAmountError,
    InvalidClaimDateError,
    InvalidProcedureCodeError,
    SchemaValidationError,
)


def _missing(value: Any) -> bool:
    if value is None:
        return True
    if value.__class__.__name__ in {"NAType", "NaTType"}:
        return True
    return isinstance(value, float) and math.isnan(value)


def _required(value: Any, field_name: str) -> None:
    if _missing(value) or not str(value).strip():
        raise SchemaValidationError(
            f"Required field {field_name!r} is missing.",
            reason_code="REQUIRED_IDENTIFIER_MISSING",
            context={"field": field_name},
        )


def _timestamp(value: Any, field_name: str) -> datetime | date | None:
    if _missing(value):
        return None
    if isinstance(value, (datetime, date)):
        return value
    try:
        # pandas.Timestamp and numpy datetime values expose isoformat().
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise InvalidClaimDateError(
            f"{field_name} is not a supported date value.",
            reason_code="DATE_PARSE_FAILED",
            context={"field": field_name},
        ) from exc


def _amount(value: Any, field_name: str) -> Decimal | None:
    if _missing(value):
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise InvalidAmountError(
            f"{field_name} must be a finite numeric amount.",
            reason_code="AMOUNT_NOT_NUMERIC",
            context={"field": field_name},
        ) from exc
    if not amount.is_finite():
        raise InvalidAmountError(
            f"{field_name} must be finite.",
            reason_code="AMOUNT_NOT_FINITE",
            context={"field": field_name},
        )
    if amount < 0:
        raise InvalidAmountError(
            f"{field_name} cannot be negative.",
            reason_code="AMOUNT_NEGATIVE",
            context={"field": field_name},
        )
    return amount


def _safe(value: Any) -> Any:
    if _missing(value):
        return None
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "isoformat") and value.__class__.__name__ == "Timestamp":
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):
        try:
            scalar = value.item()
        except (ValueError, TypeError):
            scalar = value
        if scalar is not value:
            return _safe(scalar)
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return value


def _to_dict(instance: Any) -> dict[str, Any]:
    return {item.name: _safe(getattr(instance, item.name)) for item in fields(instance)}


def _validate_currency(currency: Any, amounts: tuple[Decimal | None, ...]) -> None:
    if not any(amount is not None for amount in amounts):
        return
    if _missing(currency) or len(str(currency).strip()) != 3:
        raise InvalidAmountError(
            "A three-letter currency is required when a monetary value is supplied.",
            reason_code="CURRENCY_MISSING_OR_INVALID",
            context={"field": "currency"},
        )


@dataclass(repr=True)
class Provider:
    source: str
    provider_id: str
    specialty: Any = None
    facility_type: Any = None
    region: Any = None
    network_status: Any = None
    effective_from: Any = None
    effective_to: Any = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _required(self.source, "source")
        _required(self.provider_id, "provider_id")
        start = _timestamp(self.effective_from, "effective_from")
        end = _timestamp(self.effective_to, "effective_to")
        if start is not None and end is not None and start > end:
            raise InvalidClaimDateError(
                "Provider effective_from must not be after effective_to.",
                reason_code="PROVIDER_EFFECTIVE_RANGE_INVALID",
                context={"provider_id": str(self.provider_id)},
            )

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)


@dataclass(repr=True)
class ProcedureLine:
    source: str
    claim_id: str
    line_id: str
    provider_id: str
    patient_id: str
    service_date: Any = None
    specialty: Any = None
    code_system: Any = None
    cpt_code: Any = None
    procedure_category: Any = None
    units: Any = None
    billed_amt: Any = None
    currency: Any = None
    modifier: Any = None
    place_of_service: Any = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for field_name in ("source", "claim_id", "line_id", "provider_id", "patient_id"):
            _required(getattr(self, field_name), field_name)
        _timestamp(self.service_date, "service_date")
        amount = _amount(self.billed_amt, "billed_amt")
        _validate_currency(self.currency, (amount,))
        if not _missing(self.units):
            try:
                numeric_units = Decimal(str(self.units))
            except (InvalidOperation, ValueError, TypeError) as exc:
                raise InvalidProcedureCodeError(
                    "Procedure units must be a positive integer.",
                    reason_code="UNITS_NOT_INTEGER",
                    context={"claim_id": str(self.claim_id), "line_id": str(self.line_id)},
                ) from exc
            if not numeric_units.is_finite() or numeric_units <= 0 or numeric_units != numeric_units.to_integral_value():
                raise InvalidProcedureCodeError(
                    "Procedure units must be a positive integer.",
                    reason_code="UNITS_NOT_POSITIVE_INTEGER",
                    context={"claim_id": str(self.claim_id), "line_id": str(self.line_id)},
                )

    def validate_parent_claim(self, parent: ClaimHeader) -> None:
        if self.source != parent.source or self.claim_id != parent.claim_id:
            raise SchemaValidationError(
                "Procedure line does not belong to the supplied parent claim.",
                reason_code="PARENT_CLAIM_MISMATCH",
                context={"claim_id": str(self.claim_id), "line_id": str(self.line_id)},
            )
        for field_name in ("provider_id", "patient_id"):
            child_value = getattr(self, field_name)
            parent_value = getattr(parent, field_name)
            if not _missing(parent_value) and child_value != parent_value:
                raise SchemaValidationError(
                    f"Procedure line {field_name} does not match its parent claim.",
                    reason_code="PARENT_PARTY_MISMATCH",
                    context={"field": field_name, "claim_id": str(self.claim_id), "line_id": str(self.line_id)},
                )

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)


@dataclass(repr=True)
class ClaimHeader:
    source: str
    claim_id: str
    provider_id: str
    patient_id: str
    claim_start_date: Any = None
    claim_end_date: Any = None
    submission_date: Any = None
    setting: Any = None
    currency: Any = None
    reimbursed_amt: Any = None
    billed_amt: Any = None
    procedure_lines: list[ProcedureLine] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.validate()
        for line in self.procedure_lines:
            line.validate_parent_claim(self)

    def validate(self) -> None:
        for field_name in ("source", "claim_id", "provider_id", "patient_id"):
            _required(getattr(self, field_name), field_name)
        start = _timestamp(self.claim_start_date, "claim_start_date")
        end = _timestamp(self.claim_end_date, "claim_end_date")
        submitted = _timestamp(self.submission_date, "submission_date")
        if start is not None and end is not None and start > end:
            raise InvalidClaimDateError(
                "Claim start date must not be after its end date.",
                reason_code="CLAIM_DATE_RANGE_INVALID",
                context={"claim_id": str(self.claim_id)},
            )
        if end is not None and submitted is not None and submitted < end:
            raise InvalidClaimDateError(
                "Claim submission date must not precede the service period end.",
                reason_code="SUBMISSION_BEFORE_SERVICE_END",
                context={"claim_id": str(self.claim_id)},
            )
        reimbursed = _amount(self.reimbursed_amt, "reimbursed_amt")
        billed = _amount(self.billed_amt, "billed_amt")
        _validate_currency(self.currency, (reimbursed, billed))

    def add_procedure_line(self, line: ProcedureLine) -> None:
        line.validate_parent_claim(self)
        self.procedure_lines.append(line)

    def to_dict(self) -> dict[str, Any]:
        result = _to_dict(self)
        result["procedure_lines"] = [line.to_dict() for line in self.procedure_lines]
        return result

