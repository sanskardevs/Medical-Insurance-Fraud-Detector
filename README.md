# Medical Insurance Claims Fraud, Upcoding & Phantom Billing Detector

Academic project 36 for Ramdeobaba University’s Advanced Python for Machine Learning course (25CS03HT0301). The professor’s original assignment, *Advanced Python for Machine Learning: 60 Integrated Cross-Unit Project Assignments*, is the primary requirement source: the standardized 30-mark rubric is on page 1 and Assignment 36 is on page 25. The university document stays local and is not included here.

## Problem and objectives

Build a reproducible, review-first claims auditing study that combines source-aware Python objects, submitted-charge peer comparisons, numerical kernels, out-of-core storage, provider-patient graph analysis, distributed processing, and two neural model demonstrations. The project reports suspicious patterns for human review; it does not determine that a provider or claim committed fraud.

## Architecture

```mermaid
flowchart LR
  A[Public and synthetic source datasets] --> B[Immutable source-specific inputs]
  B --> C[Normalization, schemas, splits and provenance]
  C --> U1[Unit I: OOP audit and Pandas joins]
  C --> U2[Unit II: Patsy, OLS and anomaly/classification]
  C --> U3[Unit III: NumPy/Numba provider peer benchmarks]
  C --> U4[Unit IV: Memmap/HDF5 and provider-patient graph]
  U2 --> U5[Unit V: Spark peer processing and neural models]
  U3 --> U5
  U4 --> U5
  U1 --> R[Reports, figures and reproducibility evidence]
  U2 --> R
  U3 --> R
  U4 --> R
  U5 --> R
  R -. future interface only .-> F[FastAPI + React/Tailwind]
```

## Units I–V

| Unit | Implementation and measured evidence |
|---|---|
| I | `src/payer_audit/{schemas,ingest,claims_processing,audit,rules,exceptions}.py`: typed Provider/ClaimHeader/ProcedureLine objects, ABC/factory adapters, Pandas relational joins and fictional DEMO coding edits. The NCCI exception demonstration does not use official CMS NCCI edits. |
| II | `src/payer_audit/{statistics,preprocessing,anomaly,classifier,evaluation}.py`: exact Patsy formula `billed_amt ~ C(specialty) * C(cpt_code) + patient_complexity`, Statsmodels OLS and residual diagnostics, leak-free scikit-learn pipelines, and provider model evaluation. |
| III | `src/payer_audit/vectorized.py` and `scripts/run_unit3_vectorized.py`: provider-by-procedure peer matrices, broadcasting, `np.add.reduceat`, Numba `@guvectorize`, strided rolling windows and C/F layout parity. |
| IV | `src/payer_audit/{storage,graph,visualization}.py`: structured arrays, chunked HDF5 and Memmap, `@njit` graph traversal/connected components, parallel provider summaries and peer-outlier plots. A separate deterministic synthetic benchmark completed at 40 million lines. |
| V | `src/payer_audit/spark_job.py`, `autoencoder.py`, `deep_classifier.py`: PySpark RDD/DataFrame/SQL peer processing, Catalyst plan capture, Pandas parity, a built `payer_audit` wheel, Keras Autoencoder, PyTorch provider classifier and a separate synthetic billing-ring experiment. |

The final requirement-to-code and evidence map is in [docs/SYLLABUS_MAPPING.md](docs/SYLLABUS_MAPPING.md) and [reports/final/final_syllabus_coverage.csv](reports/final/final_syllabus_coverage.csv).

## Data sources and limits

The project preserves D01–D08 in source-specific local folders; raw files and generated claim tables are excluded from Git. D01’s `PotentialFraud` label is provider-level and is never copied to claim rows. The Kaggle source lacks submitted billed charges, same-grain specialty/CPT and independently observed service events. D02 and D03 CMS downloads returned HTTP 403; D04 NCCI files are not used because the applicable CPT terms do not authorize this project’s use; D05 versioned ICD-10 references were acquired. D07 and D08 are synthetic, and their license terms restrict redistribution. D06 generator outputs are INR and were not generated as part of the dataset research phase.

Track C’s DEMO codes, provider labels, upcoding/phantom signals and billing-ring memberships are synthetic. A synthetic phantom provider is not proof of phantom service billing. Sources, licenses, file counts, field schemas, data quality, labels and limitations are documented in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md), [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) and [configs/datasets.yaml](configs/datasets.yaml).

## Environment and installation

Verified environment: Python 3.12.16 on macOS 27.2 ARM64 / Apple M5 with 16 GiB RAM; Java 25.0.4; PySpark 4.3.0 local CPU mode (`local[2]`). The existing `.venv-phase7` passed `pip check` and the full five-unit test suite. `.venv-phase2` is preserved locally because its HDF5/plotting pins differ; the integrated environment below uses the tested Phase 7 versions and runs Units I–V.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
export JAVA_HOME="$(/usr/libexec/java_home -v 25)"  # required for Spark
python -m pip check
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for dataset acquisition, synthetic generation, Python/Java setup and artifact-reuse behavior.

## Run commands

The project pipeline does not download data, generate synthetic data, launch servers, retrain models when validated artifacts exist, or start the 40M benchmark automatically.

```bash
python scripts/download_data.py --list
python scripts/download_data.py --dataset D01
python scripts/prepare_data.py
python scripts/generate_data.py --config configs/generation.yaml  # use for a fresh/missing synthetic build
python scripts/inspect_data.py

python run_pipeline.py --help
python run_pipeline.py --unit 1 --profile pilot
python run_pipeline.py --unit 2 --profile pilot
python run_pipeline.py --unit 3 --profile pilot
python run_pipeline.py --unit 4 --profile pilot
python run_pipeline.py --unit 5 --profile pilot
python run_pipeline.py --unit all --profile pilot

python -m unittest discover -s tests -v
python -m build --wheel
```

Reuse is accepted only when local data/model outputs exist and their recorded metadata, parity fields, sizes and checksums validate. If a fresh clone lacks ignored local data or checkpoints, the pipeline reports missing or blocked prerequisites; historical reports alone do not count as successful execution. Unit-by-unit dataset and model commands are in the reproducibility guide.

## D01 provider classification results

Average Precision (AP) is the reported ranking metric; it is not accuracy. This evaluation predicts the D01 **provider-level** `PotentialFraud` label on a provider-disjoint test set (811 providers; 76 positive). It is not claim-level ground truth.

| Model | Test AP |
|---|---:|
| HistGradientBoosting | 0.7030 |
| PyTorch MLP | 0.6655 |
| Logistic Regression | 0.6542 |
| Isolation Forest | 0.5034 |
| Keras Autoencoder | 0.4935 |
| Anomaly Ensemble | 0.3335 |
| Local Outlier Factor | 0.1405 |

Track C synthetic charge/upcoding and phantom-documentation signals have weak predictive performance. The synthetic ring experiment is also weak; its graph-augmented model is transductive on a historical graph containing held-out providers’ historical edges. These results do not establish real-world fraud detection or insurance reliability. Details and score semantics are in [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md).

## Unit IV graph and storage results

The main provider-patient graph has 10,500 nodes and 49,460 unique bipartite edges; Python/Numba BFS and parallel summaries passed numerical parity. The separate 40M run generated deterministic synthetic records, not medical claims:

| Measure | Recorded result |
|---|---:|
| Claim-line records / structured dtype | 40,000,000 / 40 bytes |
| Memmap size | 1,600,000,000 bytes |
| Chunk size / chunks | 100,000 / 400 |
| Benchmark-body runtime | 4.548391 seconds |
| Peak process RSS | 3,320,889,344 bytes |
| Total billed cents / service units | 4,099,987,732,020 / 180,000,000 |
| Deterministic numerical verification | Passed |

The 4.548-second figure covers the benchmark body through verification, excluding Python startup and report/ZIP creation. The historical BLOCKED package and Memmap remain local. Instructor acceptance of synthetic evidence remains **unconfirmed**. The isolated runner and reproduction command are documented in [docs/UNIT4_IMPLEMENTATION.md](docs/UNIT4_IMPLEMENTATION.md) and [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Spark, wheel and figures

Spark processed 122,007 main lines (86,667 chronological training lines) into 58,590 provider/procedure cells and 500 provider rows; the pilot processed 12,175 lines into 8,136 cells. Integer aggregates matched exactly and floating peer statistics matched within `1e-10`. This ran on one host in `local[2]`, not a multi-machine cluster. The `payer_audit-0.5.0` wheel was installed and imported outside the repository, and local Spark workers imported it successfully.

Selected figures: [provider model comparison](reports/phase4/figures/provider_model_comparison_test.png), [main peer z-score histogram](reports/phase6/figures/peer_z_score_histogram_main.png), [main graph components](reports/phase6/figures/graph_component_sizes_main.png), [Unit V main loss curves](reports/phase7/figures/unit5_training_loss_main.png). Sanitized [Spark evidence](reports/final/spark_evidence.json), [Catalyst plan](reports/final/catalyst_execution_plan.txt) and [wheel verification](reports/final/wheel_verification.json) are in the final reports.

## Repository map

```text
configs/                  dataset and unit configurations
data/README.md             local-data policy and fixture notes
data/metadata/             source registry and local file manifest
data/synthetic/numerical_fixtures/  small permitted numerical fixtures
docs/                      data, architecture, model and unit guides
scripts/                   acquisition, inspection, generation and unit runners
src/payer_audit/           installable Python package
tests/                     existing unittest suite
reports/phase1–phase7/     historical phase evidence
reports/unit4_40m_benchmark/  separate completed local 40M evidence
reports/final/              consolidated final verification
dist/                       verified wheel artifact
```

## Known limitations and future work

Official NCCI CPT edits were unavailable under the relevant license terms; Unit I demonstrates fictional DEMO coding rules. D02/D03 could not be acquired over the observed CMS endpoints. Submitted billed charge, patient complexity at a compatible claim-line grain, independently observed service events, and adjudicated claim-level fraud labels are not available together in the public sources. `PotentialFraud` remains provider-level. Synthetic benchmark acceptance is unconfirmed. The frontend and API are not implemented; FastAPI and React/Tailwind are future interface options only.

No marks are self-awarded, and this README makes no claim of a guaranteed 30/30 result.
