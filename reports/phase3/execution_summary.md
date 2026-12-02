# Phase 3 execution summary — Unit I

## Scope and source authority

Unit I was implemented against the supplied Project 36 implementation blueprint and the Phase 2 data contracts. The blueprint says the professor's original Assignment 36 document is the authority, but that document is not present in `references/`; the blueprint therefore remains provisional. No Phase II–V model, 40-million-line benchmark, API or frontend work was started.

The local environment reused the Phase 2 Python 3.12.16 virtual environment on macOS 27.2 / Apple M5 / ARM64. No dependencies were installed or upgraded for Phase 3. The existing Phase 1 Python 3.14 environment remains separate. This checkout has no `.git` directory; Git initialization/configuration was not changed. The existing `.gitignore` excludes raw and generated data products.

## Implementation

- `Provider`, `ClaimHeader` and `ProcedureLine` are dataclasses with typed fields, validation, safe serialization, useful representations, parent/line association checks and claim composition.
- `ClaimSource` defines the abstract `load()`, `normalize()` and `validate()` lifecycle. `KaggleAdapter`, `HealthClaimsAdapter`, `HLT008Adapter` and `SyntheticClaimsAdapter` implement the same interface over Phase 2 normalized Parquet. `ClaimSourceFactory` selects them and raises `UnsupportedSourceError` for unsupported IDs. No CMS adapter was created.
- `claims_processing.py` demonstrates typed CSV and Parquet reads; source/cohort-aware `merge` and `join` cardinality checks; `melt`; `pivot_table`; `groupby`/`agg`; `assign`/`pipe`; missing-value coverage; procedure frequency; and source-specific provider summaries.
- `rules.py` evaluates only the fictional Track C `coding_rules_demo`. Effective dates include their start and exclude their deletion date. Modifier evidence triggers review; it is never presumed to establish an exception. `NCCIProcedureEditError` is raised only in the separate strict fixture and was captured by the CLI demonstration.
- `ClaimAuditEngine` runs vectorized source-local checks, validates representative domain objects, attaches standardized `PASS`, `REVIEW`, `INVALID` and `NOT_EVALUABLE` findings, and writes source-specific summaries. It accepts either an adapter or normalized batch.
- Review signals include repeated observable billing fingerprints, missing or mismatched observable documentation, fictional procedure-pair matches, and code/reference limitations. Missing documentation is not treated as proof of phantom billing. Point-in-time cutoffs include equal timestamps and exclude future services, submissions and documentation.
- Synthetic peer-reference rows are saved for description only and marked retrospective. No peer z-score, residual or anomaly score is calculated in Unit I.
- Package metadata is version 0.3.0 and retains the setuptools `src/` layout for future wheel packaging. No wheel was built; packaging is a later Unit V requirement.

Provider-level labels and claim labels remain outside the operational audit input. The separate source tables contain 506 positive D01 provider labels among 5,410, 1,513 positive D07 synthetic claim labels among 65,190, and 647 positive D08 statistically assigned claim labels among 12,845; none is loaded by the engine. Track C labels and hidden occurrence truth are not loaded by the engine.

## Source runs and findings

Counts below are actual processed rows. Finding counts include aggregate check summaries as well as record-level findings; they are not fraud or claim counts. Unique claims with a `REVIEW` finding are reported separately.

| Source/cohort | Claims | Genuine lines | Provider summary rows | PASS findings | REVIEW findings | INVALID findings | NOT_EVALUABLE findings | Unique claims with REVIEW | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Track C pilot | 10,000 | 12,175 | 500 | 14 | 1,582 | 0 | 1 | 1,611 | 3.922 |
| Track C main | 100,000 | 122,007 | 500 | 14 | 16,273 | 0 | 1 | 16,530 | 36.268 |
| D01 train | 558,211 | 0 | 5,410 | 9 | 0 | 0 | 9 | 0 | 2.787 |
| D07 sample | 65,190 | 65,190 | 1,500 | 11 | 0 | 0 | 7 | 0 | 2.641 |
| D08 sample | 12,845 | 12,845 | 150 | 12 | 0 | 0 | 6 | 0 | 0.743 |

The synthetic runs produced no `INVALID` findings. Their review counts are non-adjudicative signals; a reviewed claim is not confirmed fraud. D01 has no independently billed lines, and D07/D08 lack compatible service-event or licensed procedure-reference evidence for several checks. Those checks remain `NOT_EVALUABLE` rather than being inferred from labels.

Applicable source-local provider, beneficiary and line-to-claim joins had zero unmatched rows and preserved their input row counts. D01's 558,211 claims joined to its 5,410 providers and 138,556 beneficiaries without row multiplication; its 1,826,615 diagnoses were not joined to D05 because their ICD-9-CM release is unspecified. D07's 65,190 line-to-claim and provider joins preserved all rows; a separate beneficiary table is absent. D08's provider, beneficiary and line-to-claim joins preserved all 12,845 rows; its ICD-10-CM release is not verified. Both synthetic profiles joined all lines to their fictional code catalog and retrospective peer table.

For Track C, the engine emitted 75 pilot and 751 main duplicate-fingerprint findings (including each rule's aggregate summary) and documentation review signals. All signals use observable fields only. The strict demonstration captured `NCCIProcedureEditError` for fictional rule `SYNTH_PILOT-DEMO-EDIT-001`; the exception explicitly says the rule is not CMS NCCI.

Source outputs contain six files for D01, D07 and D08, and seven files per synthetic profile including the peer lookup Parquet. Across the five run directories that is 32 files totaling 18,893,594 bytes. Each detailed JSONL finding count matched its Parquet audit-result row count. The synthetic peer Parquet contains 12,175 pilot rows and 122,007 main rows.

## Documentation-count reconciliation

The Phase 2 reports use different populations, not conflicting source data. The reconciliation re-read the three profile tables at `(source, claim_id, line_id)` grain and left the Phase 2 reports untouched.

For main, `generation_summary.json` counts 12,070 lines where occurrence truth is positive and documentation is missing, regardless of claim-level fraud label. `data_quality_report.json` counts 11,631 missing-documentation rows only on claims with `is_fraud == 0`. The generator's 103 false-positive documentation rows are documented lines whose hidden occurrence truth is non-occurrence. The quality report's broader 442 `phantom_documented_rows` counts every documented line in a claim marked phantom; 103 are non-occurring and 339 are occurring lines in those same claim-labeled groups. The report definitions and pilot/external-validation counts are recorded in [documentation_count_reconciliation.md](documentation_count_reconciliation.md). External-validation labels were used only for this requested count reconciliation, not for rule tuning or an audit run.

## Tests, preservation and checks

- Phase 2 regression baseline before implementation: 25 tests passed.
- Final full suite: **69 tests passed** in 43.414 seconds using the existing `unittest` convention. The saved test log is `reports/phase3/test_results.txt`.
- `compileall` passed for the package and Phase 3 scripts.
- All 63 raw-file checksums and 54 archived-member checksums match the Phase 1 values.
- The 287-file pre-implementation snapshot matches after Unit I: all Phase 1/Phase 2 reports, raw data, normalized inputs, synthetic profiles, labels, splits and existing processed outputs are unchanged.
- All five source runs completed with zero execution errors. Source-level join reports and output manifests are in `reports/phase3/`; each run's CSV, JSON, JSONL, Parquet and provider summary files are under `data/processed/audit_track/`.

## Remaining limits and Unit I coverage

- Official CMS NCCI PTP edits remain license-gated. Fictional DEMO rules are educational fixtures only; instructor approval or appropriate rights are still required.
- CMS D02 and D03 files remain unavailable from Phase 1 acquisition because their endpoints returned HTTP 403. No synthetic stand-in was presented as CMS data.
- D01 lacks submitted charges, specialty and genuine billed procedure lines. Its provider label is not copied to claims.
- D01 uses historical ICD-9-CM with unspecified release; D05 is FY2023 ICD-10-CM/PCS and is not a compatible replacement. D08's source-reported ICD-10-CM release is also unspecified.
- D07 procedure categories are not CPT/HCPCS codes. D08 source-reported CPT fields are kept as strings but are not checked against a licensed code list; its complexity data have no verified feature-as-of timestamp.
- No unknown labels were converted to negative labels, no CMS NPI was joined to a Kaggle provider, and INR/USD tracks were not combined.

Every Unit I requirement is classified in `unit1_syllabus_coverage.csv` as `implemented`, `demonstrated with synthetic fixtures`, `blocked` or `pending`. The original assignment document remains pending; the fictional NCCI and strict-exception examples are explicitly synthetic.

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

Unit I is complete. Stop here before implementing Unit II–V or the dashboard.
