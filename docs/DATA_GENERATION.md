# Track C synthetic data generation

Track C is independently generated with NumPy and Pandas. No source row is copied from D01, D05, D07 or D08. All Track C identifiers are namespaced by profile, all procedure codes are fictional `DEMO-###` values, and all monetary values are USD cents.

## Profiles

`configs/generation.yaml` defines:

- `pilot`: seed 42, 10,000 claims, 10,000 patients, 500 providers, 10 specialties, 10 rings, 60 fictional procedure codes, 24 months.
- `main`: seed 42, 100,000 claims with the same population and time configuration.
- `external_validation`: seed 2027, 20,000 claims, changed population sizes, 7% fraud prevalence and changed scenario mix.
- `performance`: 1 million claim lines, configuration-only.
- `full_scale`: 40 million claim lines, configuration-only and requires explicit benchmark approval.

The default main and pilot fraud prevalence is 5%. Among fraud-labeled claims, the configured primary-scenario distribution is upcoding 40%, phantom billing 35%, duplicate billing 15%, and billing-ring-related 10%. The external profile uses 35%/30%/20%/15%. These settings are simulation choices, not estimated industry prevalence. Rounding uses deterministic largest-remainder allocation.

## Generated tables

`providers`, `beneficiaries`, monthly `patient_complexity_history`, claim headers, `claim_lines`, `model_features`, fictional `procedure_catalog`, synthetic `peer_reference`, fictional `coding_rules_demo`, provider-by-procedure aggregates, sorted peer-group IDs, monthly historical peer summaries and provider-patient edge lists are observable or descriptive inputs. Provider and patient identifiers remain in join/graph tables and are removed from Track C's formula feature table; claim and line IDs there are row/split keys, not formula terms.

Separate tables under `data/labels/SYNTH_*` hold claim and line labels, provider ring membership, duplicate-group truth, service occurrence truth, scenario counts and provider generator factors. Do not merge these into a model feature table.

## Scenario truth construction

- **Upcoding:** the latent performed code is level 1 and the submitted code is its same-family fictional level 2 pair. The label is based on that code mismatch. Legitimate complex codes and broad charge variation are also present, so a high billed amount alone does not assign the label.
- **Phantom billing:** the line is marked phantom only when its latent service occurrence is false. A separate documentation process creates missing, delayed and observed records, including legitimate missing documentation and rare false-positive documentation for a phantom line.
- **Duplicate billing:** a target line clones a legitimate line's provider, patient, service date, code, units and billed cents. It points to the same hidden service event and has separate duplicate-group truth. Legitimate recurring services also occur across different dates.
- **Billing rings:** 10 explicit provider groups have separate time-bounded membership labels. Ring claim scenarios are assigned within the corresponding time window. The graph edge list has only provider/patient/date/count information; ring IDs are not graph features. Normal shared patients and referrals also appear.

The primary scenario and flags are separate fields. `is_ring_related` can overlap another primary scenario when the provider is an active ring member; it is not a synonym for primary fraud type.

## Temporal features and splits

Track C complexity snapshots are monthly. `complexity_feature_asof` is the prior month end and must precede the line's service date. Provider specialties are available at service time. Each exact-formula observation is at claim-line grain and has `billed_amt`, `specialty`, fictional `cpt_code` and `patient_complexity`.

The chronological manifest assigns claims through 2025-05-31 to train, 2025-06-01 through 2025-09-30 to validation, and later service dates to test. All lines in a claim stay together. Ring activation windows align to these periods, and duplicate source/target claims share service dates. A separate provider-group holdout keeps providers and all providers of each ring in one partition. The external-validation profile uses a different seed and scenario parameters and has disjoint provider, patient and claim identifiers.

The main Track C claim-line table also has a Spark-compatible Parquet dataset partitioned by `service_year` and `service_month` under `data/processed/claim_track/SYNTH/main_partitioned/`.

## Reproduction

```bash
source .venv-phase2/bin/activate
python scripts/prepare_data.py
python scripts/generate_data.py
python scripts/validate_data.py
python scripts/profile_data.py
```

Changing the seed changes generated values and identifiers; retaining a seed and config reproduces a profile. The generator refuses to execute the performance and full-scale profiles in Phase 2. It does not fit Patsy, Statsmodels or any other model, run Spark, run graph algorithms, or create the 40-million-line workload.
