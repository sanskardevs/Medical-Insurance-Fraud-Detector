"""Source adapters over the normalized Phase 2 files.

The adapters intentionally omit label and latent-truth tables from the operational
batch.  Each source remains in its own namespace and retains its observation grain.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from payer_audit.data.contracts import FORBIDDEN_FEATURE_COLUMNS
from payer_audit.exceptions import SchemaValidationError, UnsupportedSourceError


def _empty() -> pd.DataFrame:
    return pd.DataFrame()


@dataclass
class NormalizedBatch:
    """Tables and capabilities for one source/cohort, with labels kept elsewhere."""

    source: str
    cohort: str | None = None
    profile: str | None = None
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    reference_origin: str | None = None

    def table(self, name: str) -> pd.DataFrame:
        return self.tables.get(name, _empty())

    @property
    def claims(self) -> pd.DataFrame:
        return self.table("claims")

    @property
    def providers(self) -> pd.DataFrame:
        return self.table("providers")

    @property
    def beneficiaries(self) -> pd.DataFrame:
        return self.table("beneficiaries")

    @property
    def lines(self) -> pd.DataFrame:
        return self.table("claim_lines")

    @property
    def diagnoses(self) -> pd.DataFrame:
        return self.table("diagnoses")

    @property
    def procedure_slots(self) -> pd.DataFrame:
        return self.table("procedure_slots")

    @property
    def procedure_catalog(self) -> pd.DataFrame:
        return self.table("procedure_catalog")

    @property
    def peer_reference(self) -> pd.DataFrame:
        return self.table("peer_reference")

    @property
    def coding_rules_demo(self) -> pd.DataFrame:
        return self.table("coding_rules_demo")

    @property
    def service_documentation(self) -> pd.DataFrame:
        return self.table("service_documentation")

    @property
    def service_events(self) -> pd.DataFrame:
        return self.table("service_events")

    def capabilities(self) -> dict[str, bool]:
        lines = self.lines
        return {
            "claim_headers": not self.claims.empty,
            "providers": not self.providers.empty,
            "beneficiaries": not self.beneficiaries.empty,
            "genuine_procedure_lines": not lines.empty and {"claim_id", "line_id"}.issubset(lines.columns),
            "submitted_line_charges": "billed_amt" in lines and bool(lines["billed_amt"].notna().any()),
            "provider_specialty": "specialty" in lines and bool(lines["specialty"].notna().any()),
            "procedure_catalog": not self.procedure_catalog.empty,
            "peer_reference": not self.peer_reference.empty,
            "fictional_procedure_rules": not self.coding_rules_demo.empty,
            "observable_service_documentation": not self.service_documentation.empty,
            "official_ncci_reference": False,
        }

    def assert_operationally_safe(self) -> None:
        for name, frame in self.tables.items():
            if frame.empty:
                continue
            leaked = sorted({str(column).casefold() for column in frame.columns} & FORBIDDEN_FEATURE_COLUMNS)
            if leaked:
                raise SchemaValidationError(
                    f"Operational source table {name!r} contains label or latent-truth fields.",
                    reason_code="TRUTH_TABLE_IN_AUDIT_INPUT",
                    context={"table": name, "forbidden_columns": leaked},
                )
            if "source" in frame and not frame["source"].dropna().astype(str).eq(self.source).all():
                raise SchemaValidationError(
                    f"Operational source table {name!r} crosses source namespaces.",
                    reason_code="SOURCE_NAMESPACE_MISMATCH",
                    context={"table": name, "expected_source": self.source},
                )


class ClaimSource(ABC):
    """Abstract lifecycle shared by the project's local source adapters."""

    source_id: str

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
        self._loaded: dict[str, pd.DataFrame] | None = None
        self._batch: NormalizedBatch | None = None

    @abstractmethod
    def load(self) -> dict[str, pd.DataFrame]:
        """Load this source's local Phase 2 normalized tables."""

    @abstractmethod
    def normalize(self, tables: dict[str, pd.DataFrame] | None = None) -> NormalizedBatch:
        """Return the source's canonical normalized batch without changing its grain."""

    @abstractmethod
    def validate(self, batch: NormalizedBatch | None = None) -> dict[str, Any]:
        """Validate required columns, identifiers and local foreign keys."""

    def _read_parquet(self, relative_path: str) -> pd.DataFrame:
        path = self.root / relative_path
        if not path.exists():
            raise FileNotFoundError(f"Normalized table is not available: {relative_path}")
        return pd.read_parquet(path)

    def _read_parts(self, relative_folder: str) -> pd.DataFrame:
        folder = self.root / relative_folder
        parts = sorted(folder.glob("*.parquet")) if folder.exists() else []
        if not parts:
            return pd.DataFrame()
        return pd.concat([pd.read_parquet(path) for path in parts], ignore_index=True)

    def _batch_from(self, tables: dict[str, pd.DataFrame]) -> NormalizedBatch:
        batch = NormalizedBatch(self.source_id, tables=tables)
        batch.assert_operationally_safe()
        self._batch = batch
        return batch

    def _validate_common(self, batch: NormalizedBatch, *, require_claims: bool = True) -> dict[str, Any]:
        batch.assert_operationally_safe()
        if require_claims and not {"source", "claim_id", "provider_id", "patient_id"}.issubset(batch.claims.columns):
            raise SchemaValidationError(
                "Claim table lacks a required source-scoped identifier column.",
                reason_code="CLAIM_COLUMNS_MISSING",
                context={"source": self.source_id},
            )
        claim_keys = ["source", "claim_id"]
        if "cohort" in batch.claims:
            claim_keys.append("cohort")
        claims_unique = bool(batch.claims.empty or not batch.claims.duplicated(claim_keys).any())
        if not claims_unique:
            raise SchemaValidationError(
                "Claim primary key is not unique within the selected source/cohort.",
                reason_code="CLAIM_PRIMARY_KEY_DUPLICATE",
                context={"source": self.source_id, "key": claim_keys},
            )
        line_key = [column for column in ("source", "claim_id", "line_id") if column in batch.lines]
        lines_unique = bool(batch.lines.empty or not batch.lines.duplicated(line_key).any())
        if not lines_unique:
            raise SchemaValidationError(
                "Procedure-line primary key is not unique within the selected source.",
                reason_code="LINE_PRIMARY_KEY_DUPLICATE",
                context={"source": self.source_id, "key": line_key},
            )
        return {
            "source": self.source_id,
            "claims": int(len(batch.claims)),
            "providers": int(len(batch.providers)),
            "beneficiaries": int(len(batch.beneficiaries)),
            "procedure_lines": int(len(batch.lines)),
            "diagnoses": int(len(batch.diagnoses)),
            "claim_primary_key_unique": claims_unique,
            "line_primary_key_unique": lines_unique,
            "capabilities": batch.capabilities(),
            "labels_loaded": False,
            "latent_truth_loaded": False,
        }


class KaggleAdapter(ClaimSource):
    """D01 Kaggle headers, beneficiaries and code slots; no billed procedure lines."""

    source_id = "D01"

    def __init__(self, root: Path | str | None = None, cohort: str = "train") -> None:
        super().__init__(root)
        if cohort not in {"train", "test"}:
            raise ValueError("D01 cohort must be 'train' or 'test'.")
        self.cohort = cohort

    def load(self) -> dict[str, pd.DataFrame]:
        base = f"data/interim/D01/{self.cohort}"
        tables = {
            "claims": self._read_parts(f"{base}/claims"),
            "providers": self._read_parquet(f"{base}/providers.parquet"),
            "beneficiaries": self._read_parquet(f"{base}/beneficiaries.parquet"),
            "diagnoses": self._read_parts(f"{base}/diagnoses"),
            # Kept separate: these are historical ICD-9-CM slots, not claim lines.
            "procedure_slots": self._read_parts(f"{base}/procedure_slots"),
            "claim_lines": pd.DataFrame(),
        }
        self._loaded = tables
        return tables

    def normalize(self, tables: dict[str, pd.DataFrame] | None = None) -> NormalizedBatch:
        selected = tables or self._loaded or self.load()
        batch = self._batch_from(selected)
        batch.cohort = self.cohort
        self._batch = batch
        return batch

    def validate(self, batch: NormalizedBatch | None = None) -> dict[str, Any]:
        selected = batch or self._batch or self.normalize()
        report = self._validate_common(selected)
        provider_ids = set(selected.providers.get("provider_id", pd.Series(dtype="string")).dropna().astype(str))
        patient_ids = set(selected.beneficiaries.get("patient_id", pd.Series(dtype="string")).dropna().astype(str))
        report["unmatched_provider_claims"] = int((~selected.claims["provider_id"].astype(str).isin(provider_ids)).sum())
        report["unmatched_beneficiary_claims"] = int((~selected.claims["patient_id"].astype(str).isin(patient_ids)).sum())
        report["provider_label_grain"] = "provider; labels intentionally not loaded or propagated"
        report["procedure_slots_are_claim_lines"] = False
        return report


class HealthClaimsAdapter(ClaimSource):
    """D07 synthetic claim/category sample, kept separate from other sources."""

    source_id = "D07"

    def load(self) -> dict[str, pd.DataFrame]:
        tables = {
            "claims": self._read_parquet("data/interim/D07/claims.parquet"),
            "claim_lines": self._read_parquet("data/interim/D07/claim_lines.parquet"),
            "providers": self._read_parquet("data/interim/D07/providers.parquet"),
            "beneficiaries": pd.DataFrame(),
            "diagnoses": pd.DataFrame(),
        }
        self._loaded = tables
        return tables

    def normalize(self, tables: dict[str, pd.DataFrame] | None = None) -> NormalizedBatch:
        return self._batch_from(tables or self._loaded or self.load())

    def validate(self, batch: NormalizedBatch | None = None) -> dict[str, Any]:
        selected = batch or self._batch or self.normalize()
        report = self._validate_common(selected)
        provider_ids = set(selected.providers.get("provider_id", pd.Series(dtype="string")).dropna().astype(str))
        report["unmatched_provider_claims"] = int((~selected.claims["provider_id"].astype(str).isin(provider_ids)).sum())
        report["beneficiary_join"] = "NOT_EVALUABLE: D07 sample contains no separate beneficiary table"
        report["claim_label_grain"] = "claim; labels intentionally not loaded into operational batch"
        report["procedure_categories_are_cpt"] = False
        return report


class HLT008Adapter(ClaimSource):
    """D08 line-level sample with its source-reported identifiers and code fields."""

    source_id = "D08"

    def load(self) -> dict[str, pd.DataFrame]:
        tables = {
            "claims": self._read_parquet("data/interim/D08/claims.parquet"),
            "claim_lines": self._read_parquet("data/interim/D08/claim_lines.parquet"),
            "providers": self._read_parquet("data/interim/D08/providers.parquet"),
            "beneficiaries": self._read_parquet("data/interim/D08/beneficiaries.parquet"),
            "diagnoses": self._read_parquet("data/interim/D08/diagnoses.parquet"),
        }
        self._loaded = tables
        return tables

    def normalize(self, tables: dict[str, pd.DataFrame] | None = None) -> NormalizedBatch:
        return self._batch_from(tables or self._loaded or self.load())

    def validate(self, batch: NormalizedBatch | None = None) -> dict[str, Any]:
        selected = batch or self._batch or self.normalize()
        report = self._validate_common(selected)
        provider_ids = set(selected.providers.get("provider_id", pd.Series(dtype="string")).dropna().astype(str))
        patient_ids = set(selected.beneficiaries.get("patient_id", pd.Series(dtype="string")).dropna().astype(str))
        report["unmatched_provider_claims"] = int((~selected.claims["provider_id"].astype(str).isin(provider_ids)).sum())
        report["unmatched_beneficiary_claims"] = int((~selected.claims["patient_id"].astype(str).isin(patient_ids)).sum())
        report["complexity_asof_available"] = bool(selected.lines.get("complexity_feature_asof", pd.Series(dtype="object")).notna().any())
        report["claim_label_grain"] = "synthetic claim/line; labels intentionally not loaded into operational batch"
        return report


class SyntheticClaimsAdapter(ClaimSource):
    """Track C fixture adapter; hidden labels, truth and ring tables are never loaded."""

    source_id = "SYNTH"

    def __init__(self, root: Path | str | None = None, profile: str = "pilot") -> None:
        super().__init__(root)
        if profile not in {"pilot", "main", "external_validation"}:
            raise ValueError("Synthetic profile must be pilot, main or external_validation.")
        self.profile = profile

    def load(self) -> dict[str, pd.DataFrame]:
        base = f"data/synthetic/{self.profile}"
        observed_events = self._read_parquet(f"{base}/service_events_demo.parquet").rename(
            columns={"event_id": "observable_event_id", "performed_code": "documented_code", "performed_units": "documented_units"}
        )
        if "source" not in observed_events:
            observed_events.insert(0, "source", self.source_id)
        tables = {
            "claims": self._read_parquet(f"{base}/claims.parquet"),
            "claim_lines": self._read_parquet(f"{base}/claim_lines.parquet"),
            "providers": self._read_parquet(f"{base}/providers.parquet"),
            "beneficiaries": self._read_parquet(f"{base}/beneficiaries.parquet"),
            "patient_complexity_history": self._read_parquet(f"{base}/patient_complexity_history.parquet"),
            "procedure_catalog": self._read_parquet(f"{base}/procedure_catalog.parquet"),
            "peer_reference": self._read_parquet(f"{base}/peer_reference.parquet"),
            "coding_rules_demo": self._read_parquet(f"{base}/coding_rules_demo.parquet"),
            "service_documentation": self._read_parquet(f"{base}/service_documentation_demo.parquet"),
            # This Phase 2 table contains only observable documented events. Rename
            # the original fields so the operational batch cannot be mistaken for
            # hidden performed-service truth.
            "service_events": observed_events,
            "diagnoses": pd.DataFrame(),
        }
        self._loaded = tables
        return tables

    def normalize(self, tables: dict[str, pd.DataFrame] | None = None) -> NormalizedBatch:
        batch = self._batch_from(tables or self._loaded or self.load())
        batch.profile = self.profile
        batch.reference_origin = "Fictional Track C demo reference; not CMS or market data."
        self._batch = batch
        return batch

    def validate(self, batch: NormalizedBatch | None = None) -> dict[str, Any]:
        selected = batch or self._batch or self.normalize()
        report = self._validate_common(selected)
        provider_ids = set(selected.providers.get("provider_id", pd.Series(dtype="string")).dropna().astype(str))
        patient_ids = set(selected.beneficiaries.get("patient_id", pd.Series(dtype="string")).dropna().astype(str))
        report["unmatched_provider_claims"] = int((~selected.claims["provider_id"].astype(str).isin(provider_ids)).sum())
        report["unmatched_beneficiary_claims"] = int((~selected.claims["patient_id"].astype(str).isin(patient_ids)).sum())
        report["hidden_truth_loaded"] = False
        report["rule_origin"] = "fictional academic fixture; unofficial and not CMS NCCI"
        return report


class ClaimSourceFactory:
    """Construct a supported adapter from a source identifier."""

    @staticmethod
    def create(
        source: str,
        *,
        root: Path | str | None = None,
        cohort: str = "train",
        profile: str = "pilot",
    ) -> ClaimSource:
        key = source.strip().casefold()
        adapters: dict[str, type[ClaimSource]] = {
            "d01": KaggleAdapter,
            "kaggle": KaggleAdapter,
            "d07": HealthClaimsAdapter,
            "health_claims": HealthClaimsAdapter,
            "d08": HLT008Adapter,
            "hlt008": HLT008Adapter,
            "synthetic": SyntheticClaimsAdapter,
            "synth": SyntheticClaimsAdapter,
        }
        adapter_type = adapters.get(key)
        if adapter_type is None:
            raise UnsupportedSourceError(
                f"Source {source!r} is not supported by the local Unit I adapters.",
                reason_code="SOURCE_ADAPTER_NOT_REGISTERED",
                context={"source": source},
            )
        if adapter_type is KaggleAdapter:
            return adapter_type(root=root, cohort=cohort)
        if adapter_type is SyntheticClaimsAdapter:
            return adapter_type(root=root, profile=profile)
        return adapter_type(root=root)

