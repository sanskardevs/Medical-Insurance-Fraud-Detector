# Phase 2 data limitations and use restrictions

## Project authority

The professor's original Assignment 36 document is now available locally and is the primary requirement source (course compendium pages 1 and 25). The implementation blueprint is supporting context only; the university document is not redistributed.

## Acquired source boundaries

- **D01:** provider-level `PotentialFraud` only. It is not claim ground truth. `InscClaimAmtReimbursed` is reimbursement, not submitted charge. D01 has no specialty/CPT claim-line data or independent service evidence. Its historical code fields need a matching ICD-9-CM release if mapped.
- **D02:** CMS provider-and-service CSV and data dictionary were blocked by HTTP 403. No local record was fabricated and the endpoint was not retried during Phase 2. Manual acquisition/import instructions remain in `docs/DATA_SOURCES.md`.
- **D03:** CMS synthetic claims archive was blocked by HTTP 403. No rows or fields were inferred from a public catalog. Manual import guidance remains available.
- **D04:** official NCCI PTP edits were not downloaded because the CPT terms do not authorize this project use without separate rights. Track C contains fictional procedure-pair fixtures only, explicitly marked unofficial. Instructor approval or suitable licensing remains unresolved.
- **D05:** FY2023 ICD-10-CM and ICD-10-PCS are distinct systems and do not replace D01's older code fields or provide CPT/HCPCS edits. Raw ZIPs remain untouched; normalized code strings preserve the release and leading zeros.
- **D06:** the pinned repository source is present, but its README's CC BY 4.0 statement is not accompanied by a root `LICENSE` file. Its generator makes Indian INR claim/hospital/patient scenarios and provider-level phantom hospital flags; it has no independent performed-service table or CPT/HCPCS billed-line pairing. It does not fill a unique gap beyond Track C. Its sample was therefore not run and its dependencies were not installed. Do not equate phantom provider with phantom service billing, and do not join its INR values to USD data.
- **D07:** CC BY-NC-SA 4.0 synthetic sample. Preserve attribution and share-alike/noncommercial terms. Its acquired sample has 0 phantom positives; do not alter labels or represent missing categories as present. Do not combine it into a redistributed dataset without appropriate permission.
- **D08:** CC BY-NC 4.0 synthetic sample. Preserve attribution and noncommercial terms. Its fraud labels are statistically assigned, not independently adjudicated. Member complexity fields have no verified as-of timestamp, so the formula mapping is retrospective-only. The data remain separate from D07 and Track C.

## Synthetic data limits

Track C provides simulation truth for software and academic demonstrations, not proof of real fraud, clinical coding validity, market prices, real prevalence, or performance on actual claims. Procedure codes, NCCI-like pairs, peer charges, provider/patient relationships, service events, labels and rings are generated fictional values. External validation means an independent random/configuration draw within the same simulator, not independent real-world validation.

No unknown label is converted into a negative. No provider-level label is copied to claim level. No unsupported Kaggle provider-to-CMS NPI join is made. The `.gitignore` excludes raw and generated data, credentials and local environments; verify access rights before sharing derived outputs.

## Work intentionally deferred

CMS import, licensed official NCCI logic, ICD-9 reference acquisition, the 40-million-line benchmark, PySpark jobs, Unit I–V algorithms, model training, FastAPI and the React/Tailwind dashboard are not part of Phase 2 completion.
