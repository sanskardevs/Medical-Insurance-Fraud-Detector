# Phase 2 data dictionary

All Phase 2 Parquet products are derived from immutable inputs or generated with a recorded configuration. Original source identifiers, cohort, currency, observation grain, code-system provenance and label scope remain explicit.

## Directory map

- `data/interim/D01/{train,test}/`: separate cohort-scoped providers, beneficiaries, claim headers, long diagnosis rows and source procedure-code slots. Each `claims/` directory has Parquet chunk files.
- `data/interim/D07/`: independent claim-header and one-row-per-claim synthetic line normalization.
- `data/interim/D08/`: independent medical claim-line, provider and member normalization, plus a retrospective-only formula field mapping.
- `data/interim/D05/`: separate FY2023 ICD-10-CM and ICD-10-PCS code-description/order/addenda records. The version and code system are columns.
- `data/synthetic/{pilot,main,external_validation}/`: independent Track C observable tables and numerical/storage preparation tables.
- `data/labels/{D01,D07,D08,SYNTH_*}/`: source targets, generated fraud labels, ring membership, duplicate truth and latent service truth. Keep outside model inputs.
- `data/processed/{provider_track,claim_track,statistical_track,graph_track}/`: task-oriented copies of feature tables and graph edges; no fraud targets are placed in these feature paths.

## Canonical contracts

`configs/schema.yaml` defines shared column expectations and feature exclusions. Source-only fields are retained alongside normalized aliases where needed.

### Providers

`source`, `provider_id`, `specialty`, `facility_type`, `region`, `network_status`, `effective_from`, `effective_to`. Unknown values remain null. D01 does not supply specialty; the normalized field is null. D08 preserves its source-reported billing and rendering provider IDs.

### Beneficiaries and complexity

Beneficiary fields include `source`, `patient_id`, `birth_year`, `enrollment_start`, `enrollment_end`. D01 DOB is retained as source date and birth year; its coverage months are not converted into fabricated enrollment dates. D08 age and risk fields are preserved, but its feature-as-of date is null. The only leakage-safe `patient_complexity_history` is generated for Track C: one monthly snapshot per member with `feature_asof` set to the previous month end.

### Claims and claim lines

Claims use `source`, `claim_id`, `provider_id`, `patient_id`, `claim_start_date`, `claim_end_date`, `submission_date`, `setting`, `currency`, `reimbursed_amt`, and `billed_amt`. Additional source fields such as adjudication date or paid amount stay separate. D01 `billed_amt` is null because only reimbursement is available.

Claim lines use `source`, `claim_id`, `line_id`, `provider_id`, `patient_id`, `service_date`, `submission_date`, `specialty`, `code_system`, `cpt_code`, `procedure_category`, `units`, `billed_amt`, `currency`, `modifier`, `place_of_service`, `patient_complexity`, and `complexity_feature_asof`. A missing source field stays null. D01 procedure-code slots are not turned into billed lines.

### Diagnoses and procedure references

- D01 diagnosis codes are stored as strings with source-reported ICD-9-CM diagnosis provenance and unspecified exact release. Inpatient procedure slots are stored separately with ICD-9-CM procedure provenance; they are not CPT/HCPCS lines.
- D05 rows carry `code_system` (`ICD-10-CM` or `ICD-10-PCS`), `code_version` (`FY2023`), and original code strings, including leading zeros.
- D07 procedure categories are synthetic categories; `cpt_code` remains null.
- D08 source-reported `cpt_code` is preserved as a string with its sample provenance. It is not copied into Track C.
- Track C uses only fictional `DEMO-###` identifiers and `code_system=DEMO`.

### Peer and rule tables

`peer_reference` includes source, year, specialty, code, setting, service count, charge and origin. Track C reference charges are synthetic and must not be cited as CMS or market prices. `coding_rules_demo` contains fictional pairs, setting, effective/deletion dates, modifier indicator and an explicit unofficial rule origin. These fixtures are not CMS NCCI rules.

### Labels and event records

- D01 `provider_labels_train.parquet` has provider-level `potential_fraud`; it is never joined onto claims as a claim label.
- D07/D08 `claim_labels.parquet` hold each source's labels separately.
- Track C `claim_labels` and `line_labels` are under `data/labels/SYNTH_*`.
- Track C `service_occurrence_truth.parquet` contains hidden performed code/units, occurrence and event linkage for audit and scenario validation only.
- `service_events_demo.parquet` and `service_documentation_demo.parquet` hold noisy observable documentation. Missing documentation can occur for legitimate services; false-positive documentation can occur for simulated phantom claims.
- Provider ring membership, duplicate-group truth, service occurrence and all fraud labels are excluded from `model_features.parquet`.

## Amounts and units

D01 reimbursement and deductible amounts are USD but are not submitted billed charges. D07, D08 and Track C line charges are USD. Track C amounts are stored in integer `billed_cents` and the display alias `billed_amt` in dollars; claim totals are reconciled by integer cents. D06 uses INR and was not generated or joined to U.S. tracks.
