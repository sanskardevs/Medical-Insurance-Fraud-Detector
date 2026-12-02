# Assignment 36 syllabus mapping

The primary authority is the professor’s *Advanced Python for Machine Learning: 60 Integrated Cross-Unit Project Assignments*: page 1 supplies the standardized 30-mark rubric (six marks per unit); page 25 supplies Assignment 36. The university document is local and is not included in this repository. This table records implementation and evidence status; it does not award marks.

| Unit / requirement | Implementation | Evidence and status | Limitations |
|---|---|---|---|
| I — Provider, ClaimHeader, ProcedureLine | `src/payer_audit/schemas.py`, `claims_processing.py` | Implemented; Phase 3 audit summaries and tests | Representative row object construction supplements vectorized table checks |
| I — ABC, source factory, file I/O, exceptions | `src/payer_audit/ingest.py`, `exceptions.py`, `audit.py` | Implemented; Phase 3 factory and NCCI demo evidence | Official NCCI is license-gated; DEMO coding edits are fictional |
| I — Pandas joins, reshaping, method chaining, peer references | `src/payer_audit/claims_processing.py` | Implemented; Phase 3 join validation | Source-scoped joins only; no unsupported Kaggle-to-CMS NPI join |
| II — Exact Patsy formula, OLS, standardized residuals | `src/payer_audit/statistics.py`; `configs/unit2.yaml` | Implemented and executed; Phase 4 `design_matrix_summary.json`, OLS, residual diagnostics | Track C uses claim-line charges and synthetic DEMO codes |
| II — Diagnostics and leak-free preprocessing | `statistics.py`, `preprocessing.py` | Implemented and executed; Phase 4 residual and split reports | D01 provider classification is retrospective |
| II — Scikit-learn anomaly ensemble and provider classification | `anomaly.py`, `classifier.py`, `evaluation.py` | Implemented and evaluated; Phase 4 and Phase 7 metrics | D01 target is provider-level `PotentialFraud`, not claim truth |
| III — Provider-by-procedure peer z-score matrices and broadcasting | `vectorized.py` | Implemented and executed; Phase 5 matrix/parity reports | DEMO peer prices are synthetic, not market benchmarks |
| III — `np.add.reduceat`, Numba `@guvectorize`, strided rolling views | `vectorized.py`, `scripts/run_unit3_vectorized.py` | Implemented; Phase 5 numerical parity and benchmarks | Timings are local bounded-run measurements |
| III — C/F memory layout and numerical parity | `vectorized.py` | Implemented; Phase 5 `memory_layout.csv` and parity | Kernel and claim-line measures are reported separately |
| IV — Structured NumPy arrays, HDF5, chunked storage | `storage.py`, `scripts/run_unit4_storage.py` | Implemented; Phase 6 round-trip; 40M Memmap report | No second 40M HDF5 copy was created |
| IV — 40M structured `np.memmap` claim lines | `reports/unit4_40m_benchmark/run_isolated_benchmark.py` | Completed locally: 40M records, 1.6GB, 400 chunks; deterministic verification passed | Synthetic benchmark only; instructor acceptance unconfirmed |
| IV — `@njit` BFS/connected components and parallel summaries | `graph.py` | Implemented; Phase 6 parity, graph summary and Numba diagnostics | Synthetic graph connectivity is not a fraud label |
| IV — Peer-outlier visualizations | `visualization.py` | Implemented; Phase 6 Seaborn/Matplotlib figures | Plots describe synthetic/model-derived review signals |
| V — PySpark RDD, DataFrame, SQL and peer benchmarking | `spark_job.py`, `scripts/run_unit5_spark.py` | Executed in local Spark 4.3.0; Phase 7 summaries/parity | Single-machine `local[2]`, not a distributed cluster |
| V — Catalyst plans and Pandas parity | `spark_job.py` | Executed; Phase 7 formatted/extended plans and parity | Input files are not physically partitioned; Spark output is partitioned |
| V — Installable `payer_audit` wheel | `pyproject.toml`, `scripts/build_verify_unit5_wheel.py` | Built/installed/tested outside repo and on local workers; wheel SHA in Phase 7 | Executors need compatible wheel and dependencies in a real cluster |
| V — Keras Autoencoder and PyTorch classifier | `autoencoder.py`, `deep_classifier.py` | Trained and evaluated; Phase 7 metrics and saved local model artifacts | D01 labels remain provider-level; synthetic signals are weak |
| V — Synthetic billing-ring scenario | `deep_classifier.py`, generator and split files | Separate evaluation in Phase 7 | Membership is generator-defined; graph model is transductive |

## Project-wide status

All five units have implementation and local execution evidence. The pipeline’s bounded full-profile smoke check reuses verified local artifacts; it does not claim a clean clone can run without locally acquired/generated data and model artifacts. See `reports/final/pipeline_verification.json` and `reports/final/final_syllabus_coverage.csv` for the recorded final checks. No marks or guaranteed 30/30 outcome are claimed.
