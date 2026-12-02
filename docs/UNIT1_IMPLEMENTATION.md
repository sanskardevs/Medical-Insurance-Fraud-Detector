# Unit I implementation

This implementation covers the professor's original Assignment 36 Unit I requirements (course compendium page 25; six marks under the page 1 rubric). The implementation blueprint supplied supporting detail, while the original assignment is the primary authority. The original source tables, Phase 1 reports and Phase 2 outputs remain unchanged.

## Class diagram

```mermaid
classDiagram
    class ClaimSource {
        <<abstract>>
        +load()
        +normalize(tables)
        +validate(batch)
    }
    class KaggleAdapter
    class HealthClaimsAdapter
    class HLT008Adapter
    class SyntheticClaimsAdapter
    class ClaimSourceFactory {
        +create(source, cohort, profile)
    }
    class NormalizedBatch {
        +claims
        +providers
        +beneficiaries
        +lines
        +capabilities()
    }
    class ClaimAuditEngine {
        +audit(source, audit_cutoff)
    }
    class Provider
    class ClaimHeader
    class ProcedureLine
    class AuditFinding
    class ProcedureEditResult

    ClaimSource <|-- KaggleAdapter
    ClaimSource <|-- HealthClaimsAdapter
    ClaimSource <|-- HLT008Adapter
    ClaimSource <|-- SyntheticClaimsAdapter
    ClaimSourceFactory ..> ClaimSource : creates
    ClaimSource ..> NormalizedBatch : normalizes
    ClaimAuditEngine o-- ClaimSource : accepts
    ClaimAuditEngine o-- NormalizedBatch : audits
    ClaimAuditEngine ..> Provider : validates samples
    ClaimAuditEngine ..> ClaimHeader : validates samples
    ClaimAuditEngine ..> ProcedureLine : validates samples
    ClaimAuditEngine ..> AuditFinding : emits
    ClaimAuditEngine ..> ProcedureEditResult : maps
    ClaimHeader *-- ProcedureLine : composes
```

## Implemented components

- `Provider`, `ClaimHeader` and `ProcedureLine` are typed dataclasses with required identifier, date, amount, units and parent-claim checks. Optional source fields remain nullable. A claim may compose validated procedure lines.
- `ClaimSource` is an ABC. Kaggle, Health Claims, HLT008 and Track C adapters load the existing normalized Parquet tables and implement `load()`, `normalize()` and `validate()`. The factory rejects unsupported source IDs. No CMS adapter is fabricated.
- The adapters keep provider labels, claim labels and hidden service-occurrence truth out of the operational batch. D01 procedure slots remain a separate ICD-9-CM table, never billed lines. Track C event evidence is copied in memory with documentation-oriented field names.
- `claims_processing.py` demonstrates typed CSV/Parquet reads, key/cardinality-checked merges, source/cohort namespace checks, code-slot `melt`, provider/procedure `pivot_table`, groupby/agg, assign/pipe chains, missing-value coverage, peer lookup and all-period provider summaries.
- `ClaimAuditEngine` uses vectorized Pandas checks for whole tables and constructs domain objects for representative rows. It emits `PASS`, `REVIEW`, `INVALID` and `NOT_EVALUABLE` findings with source, provenance, cutoff and evidence. `PASS` only describes a supported check.
- Detailed results are written as JSONL and Parquet, with a CSV summary, JSON execution metadata, provider summaries, procedure frequencies and (when available) source-specific retrospective peer lookup rows. The CLI writes to a source/cohort-specific folder under `data/processed/audit_track/`.

## Source limits kept in the engine

- D01 has provider-level `PotentialFraud` only, reimbursement rather than submitted charges, and no independently billed claim lines or specialty. Its labels are not loaded or copied to claims.
- D07 claim labels and D08 statistical labels are preserved in their existing separate label files and never used as audit inputs. D07 categories are not CPT codes. D08 source-reported CPT/ICD codes are not validated against a licensed code list, and its member complexity remains retrospective-only.
- D01 ICD-9-CM release information is unspecified. D05 FY2023 ICD-10-CM/PCS is not joined to D01 historical codes. D08's source-reported ICD-10-CM fields lack an exact release, so that join is also not evaluable.
- Track C DEMO procedure, peer and coding-rule references are fictional. Peer lookups are descriptive and retrospective; no z-score or anomaly score is computed here.
- Official CMS NCCI PTP files remain license-gated. The rule engine evaluates only `coding_rules_demo` and identifies that origin in every result. No official NCCI compliance claim is made.

## Reproduction

```bash
source .venv-phase2/bin/activate
python scripts/run_unit1_audit.py --source synthetic --profile pilot --strict-demo
python scripts/run_unit1_audit.py --source synthetic --profile main
python scripts/run_unit1_audit.py --source D01 --cohort train
python scripts/run_unit1_audit.py --source D07
python scripts/run_unit1_audit.py --source D08
python scripts/reconcile_documentation_counts.py
PYTHONPATH=src python -m unittest discover -s tests -v
```

The external-validation profile is not used for rule tuning. No Unit II–V algorithms, models, 40-million-line data, FastAPI or frontend are included in Unit I.
