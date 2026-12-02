# Unit III implementation — NumPy, Numba and peer benchmarking

## Scope and authority

Unit III covers the professor's original Assignment 36 requirements (course compendium page 25; six marks under the page 1 rubric). Phase 5 recorded NumPy/Numba work on Track C synthetic data; Units IV–V and the separate 40-million-line Memmap run were completed later. Historical Phase 5 measurements remain unchanged.

The numerical input is the source-specific Track C `claim_lines.parquet` with fictional `DEMO-###` procedures and USD submitted amounts. D01 has no genuine billed claim lines, and D02/D03 CMS reference files were unavailable. No Kaggle reimbursement, unrelated source, external currency, or full-period precomputed matrix is substituted into the peer-reference experiment.

## Aggregation and matrix semantics

For a provider (p), procedure (c), specialty (s), service year (y), and setting (g), the matrix cell is:

```text
charge_per_service = sum(billed_cents) / (100 * sum(valid positive service units))
```

Amounts and unit counts are summed as integers before conversion. This is a ratio of totals, not an unweighted mean of individual line ratios. Matrices are split by specialty/year/setting; providers are rows and procedure codes are columns. Observations are `float64`; missing cells remain NaN and are also marked false in a Boolean support mask. Provider and procedure index arrays are saved with each matrix so the mappings can be reversed. Dense storage is small at the observed stratum sizes, so chunking is not needed here.

Provider/procedure groups are assigned stable IDs, stably sorted, and aggregated with `np.add.reduceat`. Empty inputs are handled before reduceat. Non-finite/missing amounts, non-integral/negative amounts, invalid units, wrong currency/code-system values and unusable grouping keys are excluded; the data-quality record counts exclusions. A conservative group bound selects exact Python-integer overflow checking if an int64 sum might overflow. Pandas GroupBy independently matches billed-cent totals, service-unit totals and line counts exactly, and charge-per-service rates within (10^{-12}) USD.

## Peer references and scores

The peer observation is one provider-level charge-per-service value per specialty/year/setting/procedure group. Every eligible provider has equal weight. Peer mean, population variance and standard deviation are computed with centered sums of squared deviations. The default minimum is five *other* providers, and the standard-deviation epsilon is (10^{-9}). Each retrospective comparison uses leave-one-provider-out reference moments. A cell without a supported reference returns NaN with `NOT_EVALUABLE` status and a specific reason code; it is not assigned zero risk.

Two experiments are written to separate locations:

- **Retrospective descriptive:** uses the full observation period and is labeled same-period descriptive. It is not a predictive feature.
- **Chronological predictive:** builds references from the supplied `train` line manifest only, requires the same specialty/service-year/setting/procedure, excludes the audited provider when present, and does not use a future-year fallback. Validation and test scores are separate. The observed training end is 31 May 2025; validation starts later and test starts after 30 September 2025. Strict reference-before-observation checks passed for all matched strata.

Provider/procedure aggregate scores remain separate from the claim-line evaluation. The line signal compares each submitted line's billed amount per service unit against historical provider-level peer statistics. Labels are loaded only after score outputs have been written. The line labels are controlled simulator targets, not independently adjudicated fraud truth.

The required `@guvectorize` implementation runs the same standardized divergence function as NumPy and the scalar Python reference. Unsupported cells are masked before kernel execution. Tests cover broadcasting, multiple rows, compatible `float64`, NaN preservation, zero variance, output dimensions, C/F layouts and numerical parity.

## Actual profile results

| Profile | Claim lines | Provider/procedure/year/setting groups | Retrospective strata | Retrospective matrix density | Historical test lines supported |
|---|---:|---:|---:|---:|---:|
| Pilot | 12,175 | 11,429 | 60 | 0.046–0.135 | 207 / 1,646 (12.58%) |
| Main | 122,007 | 75,958 | 60 | 0.162–0.717 | 14,598 / 15,775 (92.54%) |

The largest per-stratum retrospective matrix was 50 × 60 cells. Main retrospective matrices held 75,958 observed and 103,992 missing cells. Main training-reference matrices held 58,590 observed and 119,874 missing cells. In both profiles all input lines were valid USD/DEMO rows and no original claim-line values were changed.

### Main chronological test

The main line-level Unit III signal was supported on 14,598 of 15,775 test lines. On supported lines, synthetic upcoding prevalence was 1.452%, Average Precision was 0.0155, precision was 0.0154, recall was 0.3915, F1 was 0.0296, and review rate was 36.90%. Its threshold 0.1436 was selected on validation only.

On the same 14,598 common supported test lines, the frozen Phase 4 positive charge-residual signal had Average Precision 0.0168, precision 0.0149, recall 0.3396, F1 0.0286 and review rate 33.02%. Its validation threshold (1.9678) was reused without refitting or retuning. On all model-supported test lines, Phase 4 Average Precision was 0.0179. These are controlled synthetic ranking results; they do not establish real-world fraud-detection performance.

The pilot has lower support because its provider/procedure matrices are sparse under the five-peer rule. Among 207 supported pilot test lines, Average Precision was 0.0192. The validation-only threshold produced no positive review at test, which is retained in the report rather than adjusted on test labels.

## Numerical and performance results

The compiled environment is Python 3.12.16, NumPy 2.2.6, Pandas 2.3.3, Numba 0.68.1 and llvmlite 0.50.0 on macOS ARM64 / Apple M5. The existing NumPy/Pandas stack was unchanged; `pip check` passed and the generalized ufunc compiled and executed.

| Equivalent operation | Profile / workload | Median time | Comparison |
|---|---|---:|---|
| Stable integer-cent segmented aggregation | Pilot, 12,175 lines / 11,429 groups | 1.416 ms NumPy; 3.061 ms Pandas | 2.16× NumPy vs GroupBy |
| Stable integer-cent segmented aggregation | Main, 122,007 lines / 75,958 groups | 17.734 ms NumPy; 17.990 ms Pandas | 1.01× NumPy vs GroupBy |
| Divergence kernel | Repeated 12,000-cell numerical fixture, not claims | 18.04 ms scalar; 0.124 ms NumPy; 0.179 ms Numba warm | Numba was about 1.44× slower than NumPy at this size |

The Numba first-call compilation/initialization measurement was 0.243 ms for the benchmark signature. On the pilot repeated fixture it was 0.213 ms. Timings are bounded local measurements, not claimed asymptotic results. C-order and Fortran-order row/column sums were equivalent within `rtol=1e-12, atol=1e-12`; neither layout won every operation. The past-only rolling view shares memory with its source, is read-only, fills absent months explicitly as zero observed claims, and excludes the target month from its reference window.

## Files and reproduction

- Core numerical module: `src/payer_audit/vectorized.py`
- Runner: `scripts/run_unit3_vectorized.py`
- Settings/dependencies: `configs/unit3.yaml`, `requirements-unit3.txt`
- Processed matrices, peer references, separate provider/procedure scores and line scores: `data/processed/unit3/{pilot,main}/`
- Audit reports, parity, support, benchmark and layout tables, figures and preservation evidence: `reports/phase5/`

```bash
source .venv-phase2/bin/activate
python -m pip install -r requirements-unit3.txt
python run_pipeline.py --unit 3 --profile pilot
python run_pipeline.py --unit 3 --profile main
PYTHONPATH=src python -m unittest discover -s tests -v
python -m pip check
```

No 40-million-line data was generated; no Phase 4 model was retrained; no labels were copied to operational scores. Unit IV/V, Memmap/HDF5 scaling, graph traversal, Spark, wheel packaging, Keras/PyTorch, API and React/Tailwind remain pending.
