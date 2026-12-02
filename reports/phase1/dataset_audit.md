# Phase 1 dataset audit

**Project 36 · Medical Insurance Claims Fraud, Upcoding & Phantom Billing Detector**  
**Audit date:** 2026-12-02 (Asia/Kolkata)  
**Status:** Phase 1 source research, permitted acquisition and local inspection complete; D02/D03 access and D04 licensing are recorded blockers.

## Authority and scope

The user-attached `Project_36_Medical_Insurance_Fraud_Implementation_Blueprint.pdf` was read and copied without modification to `references/`. It is a design blueprint and says its datasets had not yet been downloaded or inspected. The professor's original Assignment 36 document is not present in the initial workspace or the provided references, so the blueprint is provisional; the original assignment remains authoritative if supplied later. Where scope differs, this Phase 1 follows the user's finalized project scope and stops before training, unit implementation, 40-million-row generation or frontend work.

## Environment and repository

- macOS 27.2, Apple M5 / ARM64, 10 logical processors, 16 GiB RAM.
- Python 3.14.8 and pip 26.2.1. There was no active virtual environment or project dependency set at the start. A project `.venv` now contains Pandas 3.1.2, PyYAML 6.0.4 and KaggleHub 1.0.3 (with NumPy transitively installed). TensorFlow, PyTorch and PySpark were not installed.
- The 460 GiB volume had 146 GiB free at initial inspection and about 145 GiB after acquisition.
- Git global identity and `init.defaultBranch=main` are configured. The workspace was not a Git worktree. `git init -b main` was attempted, but the managed permission profile exposes `.git` as read-only; no repository metadata or commit was created.
- Required directories and project metadata were created. `backend/`, `frontend/` and `notebooks/` remain empty for later phases. Raw/source files are ignored by `.gitignore`; generated and interim data are ignored too, while `data/metadata/` remains tracked.
- Phase 1 dependencies are limited to Pandas, PyYAML and KaggleHub. The D06 generator dependencies were inspected but not installed.

## Acquisition totals

Five source directories contain local files: D01, D05, D06 source code, D07 and D08. Across these folders there are 63 local files totaling 140,259,918 bytes. D06's 47 files are source code/docs plus its ZIP and revision record; it is not generated claim data. D02 and D03 returned HTTP 403 from CMS, and D04 was not downloaded due the AMA CPT terms. Original downloaded filenames and raw bytes are preserved. See `data/metadata/file_manifest.json` for per-file SHA-256 checksums and dimensions.

### D01 — Kaggle Healthcare Provider Fraud Detection Analysis

Acquired eight original CSVs (123,664,082 bytes total) using KaggleHub. Kaggle's dataset card states CC0 1.0. The KaggleHub result exposed the timestamped file names but not a separate immutable revision ID.

- `Train-1542865627584.csv`: 5,410 × 2 provider records/labels; `PotentialFraud` is `No` for 4,904 and `Yes` for 506.
- `Test-1542969243754.csv`: 1,353 × 1 provider IDs and no fraud label.
- Train/test beneficiary files: 138,556 × 25 and 63,968 × 25.
- Train/test inpatient files: 40,474 × 30 and 9,551 × 30.
- Train/test outpatient files: 517,737 × 27 and 125,841 × 27.

The inpatient/outpatient data carry claim, beneficiary and provider identifiers, diagnosis/procedure fields and `InscClaimAmtReimbursed`; that reimbursement is not submitted billed charge. The tables do not provide a verified same-grain specialty/CPT claim-line record or independent service event. `PotentialFraud` is provider-level only. No NPI crosswalk exists. Exact columns, types, null counts, file sizes and SHA-256 values are in the manifest. All eight CSVs had zero duplicate full rows. Several optional physician, procedure, diagnosis and death fields are sparse; e.g. test inpatient `ClmDiagnosisCode_10` is null for 8,664 of 9,551 rows.

### D02 — CMS Medicare Provider and Service, 2024

No local CSV or dictionary was acquired. Direct requests for both the 2024 CSV and dictionary/API returned HTTP 403 Access Denied from `data.cms.gov`. The [Data.gov catalog](https://catalog.data.gov/dataset/medicare-physician-other-practitioners-by-provider-and-service-2024-12-01) is readable and reports 1,296,739 × 81 for the 2024 resource; it describes NPI, HCPCS, place of service, service counts, submitted charges, allowed amounts and payments. These are published catalog metadata, not local row/column inspection. The catalog marks the resource U.S. Government Works.

This is the appropriate source for peer charge benchmarks after acquisition, but its rows are provider/code/place aggregates rather than individual claims. The dictionary and source columns remain unverified locally. Reproducible local import instructions are in `README.md` and `docs/DATA_SOURCES.md`.

### D03 — CMS Synthetic Medicare Claims PUF

No ZIP or claim table was acquired because CMS collection requests returned HTTP 403 Access Denied. The [May 2023 guide](https://data.cms.gov/sites/default/files/2023-05/d51e1218-68c3-4c7c-9598-0b81f22fe903/User%20Guide%20-%20CMS%20Synthetic%20RIF%20Files%20May%202023_AM508_v2.pdf) documents 8,671 synthetic beneficiaries, RIF-style tables, pipe-delimited text and beneficiary releases through 2023. CMS says these files have very limited inferential research value. The guide is not a substitute for local inspection: actual charge, specialty, code, modifier and row-count evidence is unavailable until the source archive is retrieved.

### D04 — CMS NCCI practitioner PTP edits

CMS identifies 2027 Q1 practitioner v330r0, posted 2026-12-01 and effective 2027-01-01, split across four files. NCCI is a setting- and date-sensitive rule reference; an edit is not fraud ground truth. The [CMS AMA CPT license terms](https://www.cms.gov/license/ama) limit use to authorized CMS materials inside an organization within the United States for CMS-administered programs. The project is based in India and has no separate license. The files were not downloaded and the agreement was not accepted. Unit I therefore has a material licensed-reference gap until appropriate permission or a permitted source is available.

### D05 — CMS FY2023 ICD-10 references

Both official CMS ZIPs were downloaded unchanged (3,041,300 bytes total): FY2023 ICD-10-CM `2023.zip` (2,387,419 bytes) and FY2023 ICD-10-PCS `2023.zip` (653,881 bytes). The inspector reads fixed-width text according to each CMS record layout and computes the SHA-256 of every outer file and archive member without extracting or changing the original ZIPs.

- ICD-10-CM code descriptions: 73,674 × 2; code addenda: 51 × 3.
- ICD-10-CM order file: 96,795 × 5; order addenda records: 66 × 5.
- ICD-10-PCS code descriptions: 78,530 × 2; code addenda: 34 × 3.

Addenda counts include only code-change records, not headings or embedded summary text. The inspected code tables have zero duplicate full records. Code strings are retained as strings, including leading zeroes. ICD-10-CM diagnoses and ICD-10-PCS procedures are not CPT/HCPCS; D01's older ICD-9-era code values need a separate version-correct reference if mapped.

### D06 — IndiaClaimGuard / claimcourt-dataset

The repository archive was acquired at pinned commit `3384e59b15893140def6c20860b66ba12ebdc303`: 45 extracted source files, the original ZIP and revision record (47 local files, 277,649 bytes). No generator command was run, and the repository's generated data directory is empty. The README claims CC BY 4.0; there is no separate root `LICENSE` file. The local requirements file lists Faker, Pandas, NumPy, scikit-learn, Kaggle, Jupyter, requests, adaption and python-dotenv, but these were not installed for this phase.

The repository documents 500-claim sample and 100,000-claim full generation commands and 12 synthetic fraud categories: bill inflation, phantom provider, identity fraud, staged accident, coordinated ring, duplicate claim, unnecessary procedure, ICD upcoding, fake policy, hidden pre-existing condition, readmission fraud and pharmacy fraud. Its INR claim/hospital/patient rows lack CPT/HCPCS service lines and a delivered-service table. `icd_code_matches_procedure` is a boolean signal, not a pair of billed and performed procedure codes. The `phantom_provider` pattern flags phantom hospitals, not services. The generator's coordinated ring joins claims through shared hospital/agent/date construction; this is not independently observed ring membership or fraud ground truth.

### D07 — Health Claims V1 sample

Acquired `claims_sample.csv` at Hugging Face revision `935f3392578d3abf9d1af6b061254029fc9ef149`: 65,190 × 10, 4,804,638 bytes. The card marks it synthetic and CC BY-NC-SA 4.0. The file's `billed_amount` is USD. Locally counted claim labels: `is_fraud=0`: 63,677, `is_fraud=1`: 1,513. Positive `fraud_scheme` counts are excessive services 751, unbundling 471, referral ring 145, upcoding 108 and duplicate billing 38. No `phantom_billing` positive occurs in the downloaded sample. `fraud_scheme` is null on all 63,677 negative examples. `procedure_category` and `diagnosis_group` are synthetic categories, not CPT/ICD; provider labels are absent. No independent service events are supplied. Full-row duplicates: 0.

### D08 — HLT008 Healthcare Claims sample

Acquired five CSVs at Hugging Face revision `7309ddb30e67468748b7aa9182d8517fe28c2f9c`, 8,472,249 bytes total:

- `members.csv`: 500 × 44; 2 null `age_band` values.
- `providers.csv`: 150 × 7.
- `medical_claims.csv`: 12,845 × 54; USD `billed_amount`, `allowed_amount`, `paid_amount`, specialty, synthetic CPT/HCPCS field, service units, ICD-10-CM fields, member/provider links and claim fraud columns.
- `pharmacy_claims.csv`: 18,310 × 35.
- `adherence.csv`: 10,627 × 7.

The card marks the data synthetic and CC BY-NC 4.0. Medical labels: 12,198 negative and 647 positive. Positive pattern counts: Upcoding 193, Phantom 138, Unbundling 134, Duplicate 126 and Identity_Theft 56. The card says labels are statistically assigned, not adjudicated; no separate performed-service events or independent provider labels are documented. The exact formula fields appear after a source-local member join and explicit mapping: `billed_amount` → `billed_amt`, `provider_specialty` → `specialty`, retain `cpt_code`, and derive `patient_complexity` from member HCC/chronic features. The raw table has no `patient_complexity` field or feature as-of dates; a leakage-safe cutoff remains to be defined. The card calls the medical records claim lines. All five local CSVs have zero duplicate full rows. Nullable secondary diagnosis, inpatient-only, modifier, authorization and denial fields are documented in the quality report.

## Cross-source quality and integrity

- `scripts/inspect_data.py` reads delimited tables in 100,000-row chunks, forces configured identifier/code fields to strings, streams source/archive-member SHA-256 checksums, and distinguishes likely keys from validated primary/foreign keys. It does not change raw files.
- The currently acquired and parsed CSVs and D05 text code tables have zero duplicate full rows. The D08 member table has two null `age_band` values. D07 has null scheme values for all negative rows; D08's fraud pattern is null for the 12,198 negative rows. These nulls do not convert unknown fraud labels into legitimate labels.
- No unsupported join has been made. Kaggle provider IDs and CMS NPIs remain source-specific. INR and USD remain separate. `PotentialFraud` remains provider-level and is never assigned to claims.
- A missing performed-service record is not evidence that service did not happen. Synthetic phantom/upcoding tags do not count as observed event truth. NCCI edits do not establish fraud.
- D02/D03 have no local dimensions or checksums; D04 has no local files. Reports preserve that uncertainty instead of substituting published catalog figures.

## Generated deliverables

`configs/datasets.yaml`, `data/metadata/dataset_registry.csv`, `data/metadata/file_manifest.json`, `reports/phase1/data_quality_report.json`, `reports/phase1/dataset_comparison.csv`, `reports/phase1/syllabus_coverage.csv`, `reports/phase1/missing_fields.csv`, `reports/phase1/execution_summary.md`, `docs/DATA_SOURCES.md`, and the reproducible acquisition/inspection scripts are populated from the evidence described above.
