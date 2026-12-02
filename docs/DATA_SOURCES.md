# Phase 1 data sources

Reviewed on 2026-12-02 (Asia/Kolkata). Source files remain source-specific under `data/raw/`; the manifest records locally measured rows, columns, missing values, duplicate full rows, file sizes, potential key fields, code/money fields and SHA-256 checksums. A public catalog count is never represented as a local measurement.

## D01 — Kaggle Healthcare Provider Fraud Detection Analysis

- [Dataset page](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis)
- Acquired with KaggleHub 1.0.3. License shown on the Kaggle card: CC0 1.0. Eight files, original names retained, 123,664,082 bytes total.
- The train label file contains 5,410 providers (4,904 `No`, 506 `Yes`). `PotentialFraud` is provider-level; it is not a claim fraud label. The test file contains provider IDs only.
- Inpatient, outpatient and beneficiary CSVs contain claim/provider/member concepts, ICD-9-era diagnosis/procedure fields and reimbursement amounts. The files do not provide submitted line charges, same-grain specialty/CPT, or proof that a billed service occurred. `Provider` is not CMS NPI; no crosswalk is available.

## D02 — CMS Medicare Physician & Other Practitioners by Provider and Service, 2024

- [Data.gov catalog](https://catalog.data.gov/dataset/medicare-physician-other-practitioners-by-provider-and-service-2024-12-01)
- The official resource is licensed as U.S. Government Works. The catalog describes NPI × HCPCS × place-of-service rows and submitted charges, allowed amounts, payments and service counts. Catalog metadata reports 1,296,739 rows × 81 columns; this is not a local measurement.
- The CSV and dictionary/API requests both returned HTTP 403 Access Denied from `data.cms.gov`; no D02 raw file was acquired. If another connection can retrieve them, copy the original CSV and dictionary to `data/raw/D02_cms_provider_service/` and run `scripts/inspect_data.py`.
- This is an aggregate peer-price reference, not a claim-line training table. Average submitted charges must not be substituted for a line-level `billed_amt`.

## D03 — CMS Synthetic Medicare Claims PUF

- [CMS collection](https://data.cms.gov/collection/synthetic-medicare-enrollment-fee-for-service-claims-and-prescription-drug-event) · [May 2023 user guide](https://data.cms.gov/sites/default/files/2023-05/d51e1218-68c3-4c7c-9598-0b81f22fe903/User%20Guide%20-%20CMS%20Synthetic%20RIF%20Files%20May%202023_AM508_v2.pdf)
- The guide describes 8,671 synthetic beneficiaries, RIF-style beneficiary and claim files, pipe-delimited text, and very limited inferential research value. It lists releases through beneficiary_2023.csv. Real-world or fraud labels are not supplied.
- CMS collection requests returned HTTP 403 Access Denied during this phase; no source ZIP or claim table was locally inspected. If retrieved elsewhere, pass the original ZIP to `scripts/download_data.py --dataset D03 --local-file ...`; it retains the ZIP and extracts configured representative tables.
- Actual charge, provider specialty, code and modifier columns remain unverified until that release is acquired.

## D04 — CMS Medicare NCCI Procedure-to-Procedure edits

- [CMS practitioner PTP page](https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits) · [CMS AMA CPT license terms](https://www.cms.gov/license/ama)
- The current practitioner reference identified for this audit is 2027 Q1 v330r0, posted 2026-12-01 and effective 2027-01-01; it is split across four files. PTP edits are date- and setting-sensitive coding rules, not fraud findings.
- CMS routes files containing CPT through AMA terms limited to authorized CMS-program use within an organization in the United States. The project is being developed in India and has no separate AMA license, so these files were not downloaded or accepted. This is a Unit I access/licensing gap; do not redistribute or use these CPT edit files without appropriate rights.

## D05 — CMS ICD-10-CM and ICD-10-PCS FY2023 references

- [CMS ICD-10 page](https://www.cms.gov/medicare/coding-billing/icd-10-codes)
- Two official source ZIPs were acquired (3,041,300 bytes total). The archives are untouched. The read-only fixed-width inspection found:
  - ICD-10-CM code descriptions: 73,674 × 2; addenda records: 51 × 3.
  - ICD-10-CM order file: 96,795 × 5; order addenda records: 66 × 5.
  - ICD-10-PCS code descriptions: 78,530 × 2; addenda records: 34 × 3.
- The addenda parser counts code-change records and excludes embedded headings and summary lines. Codes stay strings with leading zeros preserved. ICD-10-CM/PCS do not replace CPT/HCPCS. D01's older ICD-9-era fields need a separately sourced, version-correct reference if mapped.

## D06 — IndiaClaimGuard / claimcourt-dataset

- [GitHub repository](https://github.com/AniketAslaliya/claimcourt-dataset)
- Source code was archived at commit `3384e59b15893140def6c20860b66ba12ebdc303`: 45 repository files plus the downloaded ZIP and revision record (47 local files, 277,649 bytes total). No generator ran and no claim data were generated.
- The README claims CC BY 4.0; no separate root LICENSE file was present in the archived tree. Requirements list Faker, Pandas, NumPy, scikit-learn, Kaggle, Jupyter, requests, adaption and python-dotenv; those generator dependencies were not installed for Phase 1.
- Reproducible commands for later review: `python generate_dataset.py` (500-claim sample) and `python generate_dataset.py --full` (100,000 claims). The README/data dictionary lists 12 synthetic categories: bill inflation, phantom provider, identity fraud, staged accident, coordinated ring, duplicate claim, unnecessary procedure, ICD upcoding, fake policy, hidden pre-existing condition, readmission fraud and pharmacy fraud.
- Claims are INR claim/hospital/patient rows, not CPT/HCPCS service lines. `icd_code_matches_procedure` is a boolean signal plus amount inflation, not a billed-vs-performed code pair. The `phantom_provider` generator marks phantom hospitals; it does not establish phantom service billing. `coordinated_ring` creates a generator-defined scenario using shared hospital/agent and dates, not independently observed provider-ring ground truth.

## D07 — Health Claims V1 free sample

- [Dataset card and files](https://huggingface.co/datasets/quailrobot/health-claims-v1-sample)
- Acquired `claims_sample.csv` at revision `935f3392578d3abf9d1af6b061254029fc9ef149`: 65,190 × 10, 4,804,638 bytes. The sample is 100% synthetic and licensed CC BY-NC-SA 4.0.
- `is_fraud` is a claim-level label (63,677 negative, 1,513 positive). Locally observed positive `fraud_scheme` counts: excessive services 751, unbundling 471, referral ring 145, upcoding 108 and duplicate billing 38. There are zero `phantom_billing` positives in this file, despite the broader card taxonomy. Null scheme values occur on the negative rows. Provider-level fraud labels are omitted from this sample.
- `billed_amount` is USD, but procedure and diagnosis fields are synthetic categories rather than CPT/ICD codes. No separate performed-service evidence is supplied.

## D08 — HLT008 Healthcare Claims sample

- [Pinned dataset card](https://huggingface.co/datasets/xpertsystems/hlt008-sample/tree/7309ddb30e67468748b7aa9182d8517fe28c2f9c)
- Five files acquired at revision `7309ddb30e67468748b7aa9182d8517fe28c2f9c`, 8,472,249 bytes total: members 500 × 44, providers 150 × 7, medical claims 12,845 × 54, pharmacy claims 18,310 × 35, adherence 10,627 × 7. The sample is synthetic and CC BY-NC 4.0.
- `medical_claims.csv` provides same-row `billed_amount` (USD), `provider_specialty`, `cpt_code`, `service_units`, provider/member IDs and synthetic claim labels. Joining `members.csv` by `member_id` exposes HCC risk and chronic-condition fields from which complexity could be derived. The raw file has no exact `patient_complexity` column or feature as-of dates; define a leakage-safe pre-service cutoff before using the derived value. Formula aliases also need mapping.
- Claim fraud labels: 12,198 negative, 647 positive. Positive patterns: upcoding 193, phantom 138, unbundling 134, duplicate 126, identity theft 56. The card says these labels are statistically assigned, not adjudicated. There is no separate performed-service event table, so phantom/upcoding labels are not independently verified event truth. Provider NPIs are synthetic strings.
- Local per-file parsing succeeded; the unified HF viewer's schema-cast problem is avoided by inspecting each CSV separately.

## Acquisition and inspection commands

```bash
python scripts/download_data.py --list
python scripts/download_data.py --dataset D01
python scripts/inspect_data.py
```

Raw inputs are ignored by Git. Do not copy D01 provider labels onto claims, infer that unknown means legitimate, infer service delivery from a provider identity, join Kaggle provider IDs to CMS NPIs without a verified crosswalk, or mix D06 INR with U.S. USD fields.
