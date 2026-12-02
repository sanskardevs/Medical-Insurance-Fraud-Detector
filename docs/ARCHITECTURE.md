# Architecture and data boundaries

The design follows the professor’s original Assignment 36 requirements (course compendium page 1 rubric and page 25 project specification). Project choices such as source-specific normalization, synthetic DEMO codes, cutoff-safe partitions, and local-only generated datasets are implementation decisions documented separately.

```mermaid
flowchart TD
  S[Sources D01–D08] --> I[Immutable source-specific files]
  I --> N[Normalization and schema validation]
  G[Controlled synthetic generator] --> N
  N --> L[Labels and split manifests kept separate]
  N --> U1[Unit I: domain objects, factories, joins, audit rules]
  N --> U2[Unit II: submitted-charge OLS and provider models]
  N --> U3[Unit III: provider-procedure peer matrices]
  N --> U4[Unit IV: storage, graph and summaries]
  U2 --> U5[Unit V: Spark, Keras and PyTorch demonstrations]
  U3 --> U5
  U4 --> U5
  U1 --> E[Evidence reports and figures]
  U2 --> E
  U3 --> E
  U4 --> E
  U5 --> E
  E -. optional future interface .-> F[FastAPI and React/Tailwind]
```

## Data and label boundaries

- Raw sources remain under their D01–D08 folders and are not overwritten by normalization.
- Identifiers, currency, code system/version, source, observation grain, and provenance travel with normalized rows. Kaggle provider IDs are never joined to CMS NPIs without a verified crosswalk.
- D01 `PotentialFraud` is attached to provider aggregates only. Unknown labels remain unknown; provider labels are not claim or line truth.
- Synthetic label tables and hidden service-event truth stay outside operational features. A fictional phantom provider and a synthetic phantom-service scenario are distinct concepts.
- Submitted charges (`billed_amt`) remain separate from reimbursement, allowed amounts, and payments. INR D06 values are not mixed with USD.
- Unit II/III/IV/V historical or chronological feature paths record cutoffs and split manifests. Unit V’s ring experiment is explicitly transductive.

## Execution boundary

`run_pipeline.py` dispatches existing per-unit scripts. A reusable unit requires its local outputs plus source/model data and validation metadata. It records executed, reused, missing, blocked, and failed steps. It never downloads or regenerates inputs and never starts the isolated 40M workload. FastAPI and React/Tailwind have no runtime role in the current project.
