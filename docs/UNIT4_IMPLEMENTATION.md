# Unit IV implementation — storage, parallel summaries and graph traversal

## Authority and scope

Unit IV implements the professor's original Assignment 36 requirements (course compendium page 25; six marks under the page 1 rubric). The implementation blueprint is supporting context; the original assignment is primary. Units I–V are now integrated. API and frontend work are not part of the current implementation.

Academic inputs are the existing Track C `SYNTH` profiles. They contain fictional `DEMO` procedure codes and USD submitted charges. The separate 10K and 1M benchmark records are deterministic engineering workloads; they are not real claims, adjudicated fraud examples, or model inputs. No existing profile was regenerated, no Phase II models were refit, and no Phase 1–5 output was modified.

## Structured out-of-core storage

`src/payer_audit/storage.py` defines an explicitly little-endian 40-byte structured dtype: `claim <i8`, `provider <i4`, `patient <i4`, `code <i4`, `day <i4`, `billed_cents <i8`, `units <i4`, and `flags <u4`. Monetary values remain integer cents. Academic identifiers use source/profile-local sorted integer maps, with the reversible string dictionaries persisted to JSON and HDF5. Dates are day offsets from 1970-01-01. Missing identifiers use `-1`, missing dates use the minimum int32 value, and the corresponding per-field flag records missing monetary or unit values; zero is never used without that flag.

The profile runner streams Parquet row groups into `np.memmap`, validates exact byte length, reopens read-only, checks deterministic samples, and calculates provider/procedure totals in chunks with int64 accumulators. The full-scale generator uses bounded chunks and deterministic numeric namespaces, so it does not build a 40M-row Python list or DataFrame.

Each academic profile has a separate `data/storage/unit4/academic/<profile>/payer_audit.h5` archive. It stores claim headers, claim lines, provider features, graph arrays, identifier maps and provenance under `/claims`, `/lines`, `/provider_features`, `/graph` and `/metadata`. Datasets are chunked and gzip-compressed at level 4 with shuffle. Round-trip validation covers lines, headers, features, graph arrays, identifier maps and metadata. The HDF5 archive includes more than the claim-line array, so its total file size is not a like-for-like compression ratio against the raw line Memmap.

The 10K and 1M benchmark profiles write both Memmap and HDF5 representations for comparable line records. The 40M profile is designed to benchmark the Memmap and bounded aggregation only; an additional full-size HDF5 copy is intentionally skipped.

## Graph model and leakage boundary

`src/payer_audit/graph.py` builds undirected provider–patient bipartite CSR graphs from source-local edges. Provider and patient IDs occupy separate namespaces; the mapping to contiguous indices is reversible. Duplicate provider–patient pairs are collapsed, with encounter counts retained as reciprocal int64 edge weights. Isolated source-listed providers and patients remain represented. The main graph uses int64 `indptr`, int32 neighbor indices, typed nodes, and no dense adjacency matrix.

Python BFS is the reference implementation. Numba `@njit` BFS returns component labels and sizes. Independent provider summaries use a serial Numba kernel and `@njit(parallel=True)` with `prange`; each worker writes only its provider's output positions. The report records fresh-dispatcher compilation/initialization separately from warm medians, thread count, Numba threading layer, compiler parallel diagnostics, and parity against the Python reference.

Full-period graphs are retrospective descriptions. Separate historical features are built from claim IDs in the chronological training partition only, with a recorded as-of date and checks for held-out claims and future edges. Ring IDs, fraud labels and hidden simulation fields are not graph inputs or feature columns. Components and shared patients describe observed connectivity; they are not billing-ring labels. Provider-pair expansion is bounded by maximum patient degree and a global expansion cap.

Feature Parquet files for Unit V are in `data/processed/unit4/provider_features/`. They include graph degree, encounters, shared-patient counts and ratios, peer-provider counts, patient-degree summaries, and provider/patient counts within the component, alongside claim-line counts and submitted-charge totals. Source, snapshot, observation window and no-label-input metadata are included.

## Execution and evidence

Use the existing `.venv-phase2` environment:

```bash
MPLCONFIGDIR=/tmp/project36-mpl-cache PYTHONPATH=src python run_pipeline.py --unit 4 --profile pilot
MPLCONFIGDIR=/tmp/project36-mpl-cache PYTHONPATH=src python run_pipeline.py --unit 4 --profile main
PYTHONPATH=src python scripts/run_unit4_graph.py --profile external_validation
PYTHONPATH=src python scripts/run_unit4_storage.py --profile external_validation
PYTHONPATH=src python scripts/run_unit4_storage.py --benchmark-lines 10000
PYTHONPATH=src python scripts/run_unit4_storage.py --benchmark-lines 1000000
PYTHONPATH=src python run_pipeline.py --unit all --profile pilot
```

The current `run_pipeline.py --unit all --profile pilot` validates and reuses local artifacts only when required files and metadata pass checks. It does not automatically start the separate 40M workload. The `reports/phase6/` directory contains graph/storage timings, byte counts, Numba parity, parallel diagnostics, figures, tests and preservation evidence.

## Separate 40M benchmark execution

The isolated runner at `reports/unit4_40m_benchmark/run_isolated_benchmark.py` completed the assignment's deterministic synthetic storage workload in a separate local execution. The original assignment has no instructor-acceptance gate for local execution. The benchmark wrote 40,000,000 rows with a 40-byte dtype (1,600,000,000-byte Memmap) in 400 chunks of 100,000. It verified full chunk regeneration, reopened and scanned the map read-only, and passed deterministic integer-cent aggregation. The benchmark-body time was 4.548391 seconds; peak RSS was 3,320,889,344 bytes; billed cents totaled 4,099,987,732,020 and service units totaled 180,000,000. Startup and report/ZIP creation are outside that timing. These are synthetic benchmark records, not medical claims or model inputs. Instructor acceptance as academic evidence remains unconfirmed.

The saved evidence is in `reports/unit4_40m_benchmark/execution_summary.md`, `benchmark_results.csv`, `storage_verification.json`, `aggregation_results.json`, `memory_usage.json` and `authorization_status.json`. The preserved BLOCKED directory/archive remains local historical evidence and is excluded from Git.

```bash
PYTHONPATH=src .venv-phase2/bin/python reports/unit4_40m_benchmark/run_isolated_benchmark.py \
  --confirm-large-workload --chunk-size 100000
```

The reproduction writes a 1.6GB Memmap under `data/storage/unit4/benchmark_40m_isolated/`. It does not create a second full-size HDF5 copy. Do not repeat this workload as part of ordinary tests or pipeline verification.

## Limitations

- Peer z-score histograms use the existing Unit III pilot and main line scores. No comparable external-validation Unit III line-score file exists, so no external peer-z histogram is claimed.
- Track C graph findings remain synthetic and exploratory. A connected component or shared-patient link does not establish fraud, a ring, or an improper referral.
- Unit V model design must preserve the distinction between retrospective full-period features and cutoff-safe historical features.
- Synthetic benchmark acceptance by the instructor remains unconfirmed.
