# Phase 1 execution summary

**Date:** 2026-12-02 (Asia/Kolkata)  
**Status:** Complete within the authorized Phase 1 scope.  
**Scope stop:** No 40-million-row generation, model training, Unit I–V implementation or frontend work was performed.

## Environment and initialization

- macOS 27.2, Apple M5 ARM64, 10 logical processors, 16 GiB RAM; Python 3.14.8, pip 26.2.1.
- No active virtual environment or project dependencies at start. Created `.venv` and installed only phase-specific Pandas 3.1.2, PyYAML 6.0.4 and KaggleHub 1.0.3 (plus transitive NumPy). TensorFlow, PyTorch and PySpark were not installed.
- Disk had 146 GiB free of 460 GiB at start and about 145 GiB after downloads.
- Global Git identity and main as default branch are configured. The folder was not a worktree. `git init -b main` was attempted but the managed permission profile makes `.git` read-only, so no Git metadata was created.
- The workspace was initially empty. Required Phase 1 folders, configuration, scripts, six offline validation tests, reports, source documentation and `.gitignore` are in place. `backend/`, `frontend/` and `notebooks/` remain empty for future phases.

## Blueprint and assignment authority

The attached 19-page implementation blueprint was read and copied to `references/Project_36_Medical_Insurance_Fraud_Implementation_Blueprint.pdf`. It is a design-only document and states that data had not yet been downloaded or inspected. The professor's original Assignment 36 document was absent from the initially empty workspace and was not among the supplied references. The blueprint is therefore provisional, and the original assignment takes precedence if supplied later. User-specified scope overrides any inconsistent blueprint suggestion.

## Acquisition and inspection results

Five source folders have local content: D01, D05, D06 source code, D07 and D08. They contain 63 files totaling 140,259,918 bytes. D06 accounts for 47 files (45 repository source files, the ZIP and revision note) and contains no generated claim data. `data/metadata/file_manifest.json` holds file names, actual byte sizes, SHA-256 checksums, table dimensions, data types, missing counts, duplicate full-row counts, code/money/key candidates and source limitations.

- **D01 Kaggle:** acquired 8 original CSVs, 123,664,082 bytes. Local rows: 5,410 train provider labels (4,904 No / 506 Yes); 1,353 unlabeled test providers; train/test beneficiary 138,556 / 63,968; inpatient 40,474 / 9,551; outpatient 517,737 / 125,841. Kaggle card declares CC0 1.0. `PotentialFraud` is provider-level only, and claim reimbursement is not submitted charge. All 8 CSVs have zero duplicate full rows.
- **D02 CMS Provider and Service:** no local CSV/dictionary. Both CSV and dictionary/API requests returned HTTP 403 Access Denied from `data.cms.gov`. Data.gov publishes 1,296,739 × 81 for the 2024 aggregate resource; these are not locally measured values. It is the priority submitted-charge peer benchmark once obtainable.
- **D03 CMS Synthetic Claims:** no local ZIP/claims. Collection access returned HTTP 403. The May 2023 CMS guide describes 8,671 synthetic beneficiaries, pipe-delimited RIF files and limited inferential value. Local charge/code/modifier fields remain unverified.
- **D04 NCCI:** no local files. CMS identifies practitioner v330r0 for 2027 Q1. The CMS AMA CPT terms limit usage to authorized CMS programs inside the U.S.; the project has no separate license and the terms were not accepted. This leaves the required NCCI reference unavailable for current use.
- **D05 ICD-10:** acquired two FY2023 CMS ZIPs unchanged, 3,041,300 bytes total. Fixed-width member inspection counted ICD-10-CM code table 73,674 × 2; CM order 96,795 × 5; CM/PCS addenda 51 × 3, 66 × 5 and 34 × 3; ICD-10-PCS code table 78,530 × 2. Code tables have zero duplicate full records. Every archive member has a checksum in the manifest.
- **D06 IndiaClaimGuard:** acquired 45 source files at commit `3384e59b15893140def6c20860b66ba12ebdc303`, plus source ZIP and revision metadata. Generator not run. README lists 12 synthetic fraud categories and commands for 500 and 100,000 claims. It is INR claim/hospital data, has no CPT/HCPCS service line or performed-service table, and `phantom_provider` is distinct from phantom service billing.
- **D07 Health Claims V1:** acquired one CC BY-NC-SA 4.0 sample, 65,190 × 10, 4,804,638 bytes. Claim labels: 63,677 negative / 1,513 positive. Local positive schemes: excessive services 751, unbundling 471, referral ring 145, upcoding 108, duplicate billing 38; no phantom billing positive is present. `fraud_scheme` is null on negative rows. Zero duplicate full rows.
- **D08 HLT008:** acquired five CC BY-NC 4.0 synthetic tables, 8,472,249 bytes. Members 500 × 44; providers 150 × 7; medical claim lines 12,845 × 54; pharmacy 18,310 × 35; adherence 10,627 × 7. Medical labels: 12,198 negative / 647 positive, with upcoding 193, phantom 138, unbundling 134, duplicate 126 and identity theft 56. The card says labels are statistically assigned, not adjudicated; there is no independent performed-service table or provider-ring ground truth. Zero duplicate full rows across all five files.

## Syllabus coverage and mandatory gaps

- **Unit I:** D01/D08 support source-scoped provider, claim and beneficiary/line records; Pandas joins require local key validation. FY2023 ICD references are acquired. NCCI is identified but blocked by CPT licensing; CMS peer HCPCS is not downloaded. D01 codes need a version-correct ICD-9 reference if mapped.
- **Unit II:** No acquired observed dataset contains the exact four formula fields at a compatible claim-line grain. D08 is a synthetic demonstration candidate after aliases (`billed_amount` → `billed_amt`, `provider_specialty` → `specialty`), a member join and documented `patient_complexity` derivation with an as-of cutoff. Do not use D01 reimbursement or D02 aggregate mean charges in place of `billed_amt`. D01 supports provider-level labels only; D08 labels are synthetic and not adjudicated.
- **Unit III:** D02 is the intended source for peer submitted-charge aggregates but is inaccessible locally. D08 supports synthetic provider/procedure matrices, aggregation and divergence exercises. Divergence is a review signal, not independent upcoding evidence.
- **Unit IV:** D08 has 12,845 synthetic medical claim lines and provider/member links; D03 would be a candidate once acquired. No source in this phase supplies 40 million local claim lines. No 40M records were created. Claim links can produce source-scoped graph edges, but shared billing does not prove collusion.
- **Unit V:** CSV sources are Spark-compatible. D01 supplies provider labels; D08 supplies synthetic line features. None provides independent billing-ring membership. TensorFlow/Keras, PyTorch and PySpark are intentionally deferred.

For Phase 2, synthetic generation is needed for a separate delivered-service event table, billed/performed code-unit pairs with upcoding truth, independent provider-ring membership and (later) a clearly marked 40-million-line load benchmark. D08 can demonstrate the formula without synthetic expansion if its feature timestamps can be made leakage-safe. Detailed field requirements are in `reports/phase1/missing_fields.csv`.

## Validation

- `python -m compileall -q scripts src tests`: passed.
- `.venv/bin/python -m unittest discover -s tests -v`: 6 offline tests passed, covering source config, string/code handling, null and duplicate counting, fixed-width ICD parsing, SHA-256 and CMS link extraction.
- `python scripts/inspect_data.py`: completed with no inspection warnings after fixed-width ICD support was added; all acquired table files parsed and manifests/reports were regenerated.
- YAML config parsed, all three CSV reports have consistent column counts, required deliverables are present, and D05 archive-member checksums are populated.

## Remaining blockers

1. Original professor Assignment 36 file is unavailable; blueprint remains provisional.
2. D02 CSV/dictionary and D03 archive are blocked by CMS HTTP 403 from this environment; scripts provide source-preserving local-file import instructions.
3. D04 NCCI data needs a license or otherwise permitted reference; no terms were accepted.
4. Workspace `.git` is read-only in the managed permission profile, preventing Git initialization.
5. The independent service, upcoding and ring truth requirements and 40M benchmark remain Phase 2 synthetic-data work.

The project stops here after dataset foundation and coverage analysis, as requested.
