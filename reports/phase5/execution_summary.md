# Phase 5 execution summary — Unit III

**Generated (UTC):** 2026-12-02T15:52:47+00:00  
**Assignment authority:** the professor's original Assignment 36 remains unavailable; the supplied implementation blueprint is provisional.

## Environment and dependencies

- Python 3.12.16; NumPy 2.2.6; Pandas 2.3.3; Numba 0.68.1; llvmlite 0.50.0; Matplotlib 3.10.8; Seaborn 0.13.2; scikit-learn 1.9.1.
- Python 3.12.16, macOS ARM64 / Apple M5, 16 GiB RAM; the existing NumPy 2.2.6 stack was preserved. `pip check` and compiled generalized-ufunc smoke tests passed.
- CMS D02/D03 remain unavailable. Synthetic reference charges are fictional DEMO peer benchmarks, not CMS prices or market rates.

## Data, matrix and aggregation results

- **pilot**: 12,175 source-specific Track C claim lines; 11,429 provider/procedure/year/setting groups; 60 retrospective strata; charge-per-service matrix density 0.046–0.135; 207/1,646 test lines had at least five eligible peers and nonzero variance.
- **main**: 122,007 source-specific Track C claim lines; 75,958 provider/procedure/year/setting groups; 60 retrospective strata; charge-per-service matrix density 0.162–0.717; 14,598/15,775 test lines had at least five eligible peers and nonzero variance.
- Each profile produced 60 retrospective and 60 train-only historical matrices. Retrospective matrix shapes were 20–50 × 25–60 for pilot and 50 × 59–60 for main; the float64 charge matrices range from 5.5 KB to 99 KB per stratum.
- Submitted charges stayed in integer cents through each group sum; unit totals and line counts matched Pandas GroupBy exactly. Charge-per-service is `total billed cents / (100 × total positive units)`.
- Missing provider/procedure cells are NaN and have a separate Boolean support mask. Provider rows are compared to equal-weight provider-level peers; population SD is used with epsilon 1e-9 and a minimum of five other providers.
- Leave-one-provider-out references exclude the audited provider where it is represented. Unsupported groups retain NaN scores with a reason code.

## Leakage-safe experiments and evaluation

- Retrospective results are descriptive same-period comparisons and are stored separately from predictive results.
- Chronological references use only the supplied training-line manifest, same service year/setting/specialty/procedure strata, and a strictly earlier observation period. No validation/test values enter reference means, SDs or support counts; no future fallback is used.
- Test signal metrics use synthetic line labels only after Unit III scores are written. Provider/procedure aggregate scores are kept separate from claim-line evaluation. Unit II predictions were read from frozen Phase 4 artifacts and not refit.
- A paired Unit II / Unit III comparison is restricted to the same supported chronological test claim lines. These are controlled simulator results, not adjudicated fraud findings.

| Profile | Signal | Test AP | Prevalence | Precision | Recall | F1 | Review rate | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pilot | unit3_peer_positive_z | 0.0192 | 0.0048 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1258 |
| pilot | unit2_positive_charge_residual | 0.0181 | 0.0146 | 0.0146 | 1.0000 | 0.0287 | 1.0000 | 1.0000 |
| main | unit3_peer_positive_z | 0.0155 | 0.0145 | 0.0154 | 0.3915 | 0.0296 | 0.3690 | 0.9254 |
| main | unit2_positive_charge_residual | 0.0179 | 0.0157 | 0.0165 | 0.3482 | 0.0314 | 0.3312 | 1.0000 |

## Numerical demonstrations and performance

- NumPy broadcasting, boolean masks, advanced indexing, stable sorting, `np.add.reduceat`, `reduce`, `accumulate`, `outer`, and `maximum.accumulate` are exercised in the claim-line workflow and recorded in `numerical_parity.json`.
- Scalar Python, NumPy broadcasting, and the Numba generalized ufunc were compared on the same repeated numerical fixture. Replicated cells are labeled as kernel-only benchmark data and are not additional claims.
- On the 12,000-cell kernel fixture, NumPy broadcasting took 0.123 ms and Numba warm execution 0.182 ms on main (0.68× NumPy speed); Numba compilation took 0.237 ms. Scalar Python took 18.6 ms. For grouped aggregation, `reduceat` took 1.36 ms vs Pandas 3.00 ms on pilot (2.20×) and 16.92 ms vs 17.47 ms on main (1.03×). Timings are local bounded-run measurements, not universal performance claims.
- C-order and Fortran-order row/column reductions agreed within `rtol=1e-12, atol=1e-12`; measured timings are in `memory_layout.csv`. The rolling view shares memory, is read-only, fills absent calendar months explicitly, and uses only prior months.
- Benchmarks are bounded to pilot/main line groups plus a 12,000-cell repeated numerical fixture; no 40-million-line workload was created.

## Preservation, validation and scope

- Pre-Phase 5 snapshot covered 609 pre-existing files (542 protected data/model/reference/Phase 1–4 report files); all protected SHA-256 checks match.
- Baseline regression suite: 82 tests passed. Final suite passed: 101 tests in 43.332s; see `test_results.txt`.
- Unit IV/V, 40-million-line Memmap/HDF5 work, graph traversal, PySpark, wheel build, Keras/PyTorch, backend and React/Tailwind remain outside Phase 5.

## Reproduction

```bash
source .venv-phase2/bin/activate
python -m pip install -r requirements-unit3.txt
python run_pipeline.py --unit 3 --profile pilot
python run_pipeline.py --unit 3 --profile main
PYTHONPATH=src python -m unittest discover -s tests -v
python -m pip check
```
