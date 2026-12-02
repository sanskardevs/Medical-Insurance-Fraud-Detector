# Unit V implementation — PySpark, packaging and neural models

## Assignment status

Unit V covers the professor's original Assignment 36 requirements (course compendium page 25; six marks under the page 1 rubric): Spark peer benchmarking, a `payer_audit` wheel, Keras and PyTorch models, and a separate synthetic ring experiment. The original assignment is primary; the implementation blueprint is supporting context.

## Environment

Phase 7 originally ran in `.venv-phase7` on Python 3.12.16, macOS ARM64 / Apple M5, with 16 GiB RAM. Final integration verified that same environment for all five units; `.venv-phase2` remains preserved locally because its HDF5 and Matplotlib versions differ. `requirements.txt` selects the tested integrated pins. The selected Java runtime is JDK 25.0.4; Spark runs in bounded `local[2]` mode with four shuffle partitions. Framework execution is CPU-only.

```bash
python3.12 -m venv .venv-phase7
source .venv-phase7/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export JAVA_HOME="$(/usr/libexec/java_home -v 25)"
```

## Spark processing

`payer_audit.spark_job` supplies a defined schema for the existing source-local claim-line Parquet files and a defined schema for the chronological split manifest. In the original files, `service_date` is an Arrow timestamp stored as INT64 nanoseconds; the schema reads that physical integer and converts it to a Spark timestamp in UTC before deriving the service year. The runner joins on `(claim_id, line_id)`, accepts only synthetic USD/DEMO rows with positive service units, then derives claim-line and provider/cell aggregates from the chronological `train` partition only.

The peer observation is each provider's charge per service within specialty, procedure code, service year and setting. Providers receive equal weight. The reference uses population variance and standard deviation, excludes the audited provider, requires five other providers and retains unsupported/zero-variance cells as null scores with reason statuses. Billed amounts remain integer cents through sums.

The source claim tables are single Parquet paths rather than physically partitioned datasets. Spark writes the derived provider/procedure cell output as Parquet partitioned by `service_year` and `setting`, reads it back, filters a partition, and captures both formatted and extended Catalyst plans. The RDD example uses `filter`, `map`, `reduceByKey`, `count` and `collect` only on 500 provider aggregates. DataFrame and SQL examples run on the same filtered training rows. The local Spark execution is not represented as a cluster run.

The Pandas reference independently reads the same source files and manifests. Integer totals, units, counts and keys are compared exactly; provider charge and peer moments are checked at `rtol=1e-10`, `atol=1e-10`. The machine-readable evidence is in `reports/phase7/spark_parity.json` and `spark_summary.json`.

## Provider and billing-ring models

### D01 provider classification

The classifier and autoencoder reuse the frozen 5,410-row, 30-feature D01 provider table and provider-disjoint Phase 4 train/validation/test manifest. `PotentialFraud` remains a provider-level, retrospective label. The original unlabeled Kaggle test cohort is not joined into this experiment. Logistic Regression and HistGradientBoosting results are read from Phase 4 as frozen baselines; neither is refit.

The Keras autoencoder has a `64 → 32 → 8 → 32 → 64` bottleneck and a linear reconstruction layer. It trains on D01 negative-label training providers as a proxy-normal cohort, uses negative validation rows for early stopping, then selects a review threshold on all validation labels by F1. Mean squared reconstruction errors are uncalibrated anomaly scores, not fraud probabilities. The `.keras` model and train-fit imputer/scaler are saved and reload-score parity is checked.

The PyTorch MLP uses `input → 64 → 32 → 1`, ReLU, dropout, `BCEWithLogitsLoss`, a positive-class weight calculated from training labels only, Adam, a seeded `DataLoader`, validation-based early stopping and best-state restoration. Its validation-selected threshold is frozen before test evaluation.

### Track C synthetic billing-ring demonstration

The amount and utilization model uses Spark's chronological-training provider features. The second model adds Spark peer features following the Unit III equal-provider definition and historical Unit IV graph relationship features. Both use the pre-existing provider-group split and identical seed, validation threshold rule and test partition.

The generator's membership table explicitly lists synthetic ring members; the finite provider roster complement is the generator-defined synthetic non-member class. It is not evidence that any real provider is legitimate. Every ring ID matches one `group_key` and stays within one split. Patient, claim, provider, ring and group IDs, `component_id`, target labels and post-cutoff fields are not predictors. Numeric component sizes are also excluded.

The graph experiment is explicitly **transductive**: it uses the shared Unit IV historical graph, which contains held-out providers' historical edges up to 31 May 2025. It contains no future edges or held-out labels. The evaluation therefore does not claim provider-disjoint graph independence. A connected component is not treated as a confirmed billing ring.

Operational prediction Parquet files contain provider IDs and scores only. Separate evaluation files contain held-out labels and review flags. Metrics include class support, prevalence, AP, ROC-AUC, precision, recall, F1, confusion counts and review rate.

## Packaging

The `payer-audit` wheel is built from the existing `src/payer_audit` package at project version 0.5.0. `scripts/build_verify_unit5_wheel.py` runs `python -m build --wheel`, installs the resulting wheel into the active Unit V environment, changes to a temporary directory outside the repository, imports the installed audit and numerical functions, and runs a local Spark worker import probe. The wheel is installed into driver/worker environments for this local test; it is not passed to `--py-files` as if that installed native dependencies.

For a real cluster, install the wheel and every compatible runtime dependency in both the driver and executor Python environments, then verify matching Python, Java and Spark versions before submitting the job. This phase demonstrates local mode only.

## Reproduction

```bash
source .venv-phase7/bin/activate
export JAVA_HOME="$(/usr/libexec/java_home -v 25)"
python run_pipeline.py --unit 5 --profile pilot
python run_pipeline.py --unit 5 --profile main
python scripts/build_verify_unit5_wheel.py
PYTHONPATH=src python -m unittest discover -s tests -v
python -m pip check
```

The pipeline reuses complete Phase 7 outputs when their markers are present. Use `--force` on `run_unit5_neural.py` only when an intentional retraining run is needed. No dataset is regenerated, no Phase II model is retrained, no 40-million-line workload is executed, and no API or frontend is started in this phase.
