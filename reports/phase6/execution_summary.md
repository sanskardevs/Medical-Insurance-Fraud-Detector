# Phase 6 execution summary — Unit IV

**Generated (UTC):** 2026-12-02T16:54:10.104557+00:00  
**Assignment authority:** the professor's original Assignment 36 document is unavailable; the supplied blueprint is provisional.

## Environment

- macOS 27.2 ARM64, Apple M5 MacBook Air, 16 GiB RAM; Python 3.12.16 in `.venv-phase2`.
- Installed versions: numpy 2.2.6, pandas 2.3.3, numba 0.68.1, llvmlite 0.50.0, h5py 3.16.0, pyarrow 26.0.1, matplotlib 3.10.8, seaborn 0.13.2, scipy 1.18.1.
- `pip check` passed. No Unit IV dependencies were installed. PySpark, TensorFlow/Keras and PyTorch were not installed for this phase.
- At the 1M benchmark start, the host reported about 5,032.7 MiB available memory and 143.05 GiB free disk.

## Storage results

The claim-line structured dtype is exactly 40 bytes, little-endian. Academic Memmaps store submitted USD charges as integer cents and preserve reversible source/profile-local identifier maps. Each academic HDF5 archive also contains claim headers, provider features, graph arrays, mappings and metadata, so it is larger than its line-only raw Memmap and is not a line-only compression ratio.

| Academic profile | Claim lines | Memmap bytes | HDF5 bytes | Memmap write s | Memmap read s | Chunked aggregate s | HDF5 write s | HDF5 read s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot | 12,175 | 487,000 | 1,221,081 | 0.017154 | 0.000039 | 0.000134 | 0.018391 | 0.008759 |
| main | 122,007 | 4,880,280 | 6,793,320 | 0.171300 | 0.000419 | 0.002008 | 0.192352 | 0.095621 |
| external_validation | 24,485 | 979,400 | 1,994,268 | 0.037480 | 0.000117 | 0.000450 | 0.045556 | 0.023716 |

All academic Memmap sizes equal `claim_lines × 40`; first/middle/last samples and HDF5 line, header, provider feature, graph, identifier and metadata round trips matched.

| Synthetic benchmark | Memmap bytes | Allocated bytes | HDF5 bytes | Memmap write s | Read s | Aggregation s | HDF5 write s | HDF5 read s | Raw/HDF5 ratio | Peak process RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 400,000 | 401,408 | 18,339 | 0.008648 | 0.000039 | 0.000284 | 0.003921 | 0.001547 | 21.81× | 230.4 MiB |
| 1,000,000 | 40,000,000 | 40,001,536 | 680,443 | 0.088587 | 0.003139 | 0.012961 | 0.181563 | 0.092095 | 58.79× | 301.2 MiB |

The 10K and 1M outputs are deterministic synthetic performance records only. The measured HDF5/line-Memmap size ratio is 21.81× at 10K and 58.79× at 1M for these highly structured synthetic values; it is workload-specific.

## Graph results

All graphs use source-local provider and patient namespaces, reciprocal CSR adjacency, and encounter counts as edge weights. Historical graph features use chronological training claims only; the as-of date is 2025-05-31 and the recorded held-out-claim and future-edge counts are both zero.

| Profile | Nodes (providers + patients) | Full edges | Full components | Full largest component | Train-only edges | Train-only components | Train-only largest component | Shared-patient provider pairs (full / train) | Graph peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot | 10,500 (500 + 10,000) | 8,095 | 4,307 | 6,180 (498 providers, 5,682 patients) | 6,075 | 5,338 | 5,136 (495 providers, 4,641 patients) | 3,097 / 1,736 | 349.4 MiB |
| main | 10,500 (500 + 10,000) | 49,460 | 90 | 10,411 (500 providers, 9,911 patients) | 37,615 | 203 | 10,298 (500 providers, 9,798 patients) | 79,861 / 55,687 | 513.8 MiB |
| external_validation | 5,300 (300 + 5,000) | 11,902 | 399 | 4,902 (300 providers, 4,602 patients) | 9,200 | 718 | 4,583 (300 providers, 4,283 patients) | 12,519 / 7,852 | 378.3 MiB |

Largest components arise from observed shared-patient connectivity. They are not classified as fraud rings. Python and Numba BFS component labels/sizes matched on every profile and fixture. Python, Numba serial and Numba parallel provider summaries matched numerically. The parallel loop diagnostic confirmed `prange` parallelization with 10 Numba threads (`workqueue`).

| Main graph operation | First fresh-dispatcher initialization s | Warm median s |
|---|---:|---:|
| connected_components_python | 0.000000 | 0.010368 |
| connected_components_numba_njit | 0.054153 | 0.000112 |
| provider_summaries_python | 0.000000 | 0.040053 |
| provider_summaries_numba_serial | 0.173786 | 0.000849 |
| provider_summaries_numba_parallel | 0.581314 | 0.000283 |

Parallel provider summaries were faster than serial Numba on the measured main graph, but slower on the smaller pilot and external-validation graphs. No general parallel speedup is claimed. Timings are local measurements and depend on workload size and machine state.

## Validation, preservation and figures

- Baseline: 101 existing tests passed before the Phase 6 changes. Final regression suite: 123 tests passed; see `test_results.txt`.
- `pip check` and source compilation passed. The coverage matrix and machine-readable parity report are `unit4_syllabus_coverage.csv` and `numerical_parity.json`.
- The SHA-256 snapshot covers 935 pre-Phase-6 files (358,429,820 bytes). Missing files: 0; changed protected Phase 1–5 files: 0. All Phase 1–5 datasets, reports, models and references remained unchanged. Five source/integration files were intentionally edited for Phase 6: README, `.gitignore`, `run_pipeline.py`, and the Unit II/III dispatch tests.
- `run_pipeline.py --unit all --profile pilot` completed, reused Units I–III and Phase II artifacts, ran Unit IV and left Unit V pending. No datasets were downloaded or regenerated and no model fit was repeated.
- Figures include peer z-score histograms for pilot/main, provider claim-volume scatter plots, specialty/setting heatmaps, component-size rank plots, bipartite samples, graph timing and Memmap/HDF5 timing and size comparisons. External-validation peer z-score output is unavailable because no matching Unit III line-score file exists.
- `memory_usage.json` records benchmark disk and available-memory snapshots. RSS uses `resource.getrusage(RUSAGE_SELF).ru_maxrss`; on macOS this is the process peak resident set size, not the Memmap's array size.

## 40M status and remaining blocker

The 40M Memmap workload is implemented but not executed. The blueprint requires instructor acceptance of the synthetic benchmark, and no acceptance record was found in the supplied project files. The expected raw file is 1,600,000,000 bytes. The normal runner requires both a nonempty approval record and the explicit local `--confirm-large-workload` flag; the flag alone does not represent instructor approval. The 40M run will not create an extra full-size HDF5 copy.

After instructor acceptance and explicit local authorization, use:

```bash
PYTHONPATH=src python scripts/run_unit4_storage.py --benchmark-lines 40000000 \
  --confirm-large-workload --approval-record PATH_TO_INSTRUCTOR_ACCEPTANCE
```

No Phase 5 models were trained, and Unit V, backend and frontend work remain out of scope.
