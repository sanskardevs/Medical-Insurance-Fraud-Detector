# Phase 7 execution summary — Unit V

**Generated (UTC):** 2026-12-02T17:53:32.661581+00:00  
**Assignment authority:** the professor's original Assignment 36 is unavailable; the implementation blueprint remains provisional.

## Environment

- Python 3.12.16 on Darwin arm64; platform: macOS-27.2-arm64-arm-64bit.
- Processor count: 10; detected physical RAM: 17179869184 bytes.
- Java runtime: java version "25.0.4" 2026-07-21 LTS Java(TM) SE Runtime Environment (build 25.0.4+7-LTS-189) Java HotSpot(TM) 64-Bit Server VM (build 25.0.4+7-LTS-189, mixed mode, sharing).
- Framework and numerical versions: `{"PyYAML": "6.0.4", "build": "1.6.1", "h5py": "3.14.0", "kagglehub": "1.0.3", "keras": "3.15.1", "matplotlib": "3.11.2", "numba": "0.68.1", "numpy": "2.2.6", "pandas": "2.3.3", "patsy": "1.0.3", "py4j": "0.10.9.9", "pyarrow": "26.0.1", "pyspark": "4.3.0", "scikit-learn": "1.9.1", "scipy": "1.18.1", "seaborn": "0.13.2", "setuptools": "84.2.1", "statsmodels": "0.15.0", "tensorflow": "2.22.0", "torch": "2.15.0", "wheel": "0.48.0"}`.
- Phase 7 used `.venv-phase7`; `.venv-phase2` was not modified. PySpark ran in `local[2]`, CPU-only, with four shuffle partitions.

## Spark processing

| Profile | Input lines after split join | Chronological train lines | Provider/cell groups | Providers | Spark/Pandas parity | Runtime (s) |
|---|---:|---:|---:|---:|---|---:|
| main | 122007 | 86667 | 58590 | 500 | True | 13.55 |
| pilot | 12175 | 8599 | 8136 | 500 | True | 7.07 |

- RDD `filter/map/reduceByKey/count` results matched DataFrame provider integer-cent totals; only provider aggregates were collected. Spark SQL summarized the same training rows by specialty.
- Peer cells use equal provider weighting, chronological training lines only, population variance, leave-one-provider-out references and at least five other providers. Unsupported or zero-variance references remain unevaluable.
- Output Parquet is partitioned by `service_year` and `setting`; the original claim-line paths were not physically partitioned. Formatted and extended Catalyst plans are in `spark_execution_plan.txt`.
- Parity uses exact keys, counts, integer cents and service units; floating fields use `rtol=1e-10`, `atol=1e-10`.

## Neural models

| Experiment | Profile | Model | Test n | Positive | AP | ROC-AUC | Precision | Recall | F1 | Review rate | Threshold |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trackc_amount_utilization | main | pytorch_mlp | 75 | 10 | 0.1186 | 0.3646 | 0.0976 | 0.4000 | 0.1569 | 0.5467 | 0.5168 |
| trackc_peer_graph_augmented | main | pytorch_mlp | 75 | 10 | 0.1314 | 0.4062 | 0.1111 | 0.6000 | 0.1875 | 0.7200 | 0.4790 |
| d01_provider_classifier | shared | pytorch_mlp | 811 | 76 | 0.6655 | 0.9419 | 0.6184 | 0.6184 | 0.6184 | 0.0937 | 0.8374 |
| d01_provider_classifier | shared | logistic_regression | 811 | 76 | 0.6542 | 0.9400 | 0.5327 | 0.7500 | 0.6230 | 0.1319 | 0.7071 |
| d01_provider_classifier | shared | hist_gradient_boosting | 811 | 76 | 0.7030 | 0.9341 | 0.6104 | 0.6184 | 0.6144 | 0.0949 | 0.6091 |
| d01_autoencoder | shared | keras_autoencoder | 811 | 76 | 0.4935 | 0.8838 | 0.4375 | 0.4605 | 0.4487 | 0.0986 | 0.0578 |
| trackc_amount_utilization | pilot | pytorch_mlp | 75 | 10 | 0.1955 | 0.6385 | 0.1343 | 0.9000 | 0.2338 | 0.8933 | 0.4749 |
| trackc_peer_graph_augmented | pilot | pytorch_mlp | 75 | 10 | 0.1959 | 0.6246 | 0.1522 | 0.7000 | 0.2500 | 0.6133 | 0.4460 |

Training history (CPU; early stopping restored the best validation weights):
- `d01_autoencoder` / `shared`: 25 epochs; best validation loss 0.013939 at epoch 24; final recorded training loss 0.014593.
- `d01_provider_classifier` / `shared`: 8 epochs; best validation loss 0.508474 at epoch 2; final recorded training loss 0.574889.
- `trackc_amount_utilization` / `main`: 7 epochs; best validation loss 1.234091 at epoch 1; final recorded training loss 1.112351.
- `trackc_amount_utilization` / `pilot`: 13 epochs; best validation loss 1.223608 at epoch 7; final recorded training loss 1.108571.
- `trackc_peer_graph_augmented` / `main`: 7 epochs; best validation loss 1.255816 at epoch 1; final recorded training loss 1.103080.
- `trackc_peer_graph_augmented` / `pilot`: 20 epochs; best validation loss 1.179701 at epoch 14; final recorded training loss 0.980009.
Loss figures are in `reports/phase7/figures/`; complete per-epoch values are in `training_history.csv`.

D01 uses the frozen provider-level split and 30 numeric features; the unlabeled Kaggle test cohort is excluded. Its `PotentialFraud` target is a retrospective provider label. The autoencoder trains on negative training labels as a proxy-normal cohort, selects its threshold on validation, and reports reconstruction error as an uncalibrated anomaly score. Phase 4 Logistic Regression and HistGradientBoosting results are reused without refitting.

Track C uses synthetic ring membership as a separate provider-level target. The amount/utilization and peer-plus-graph models share the existing group-aware split. Provider, patient, claim, ring, group and component identifiers are excluded from predictors. The common historical graph is transductive across held-out providers' pre-cutoff edges; it uses no future edges or held-out labels. Results describe the simulator, not confirmed fraud.

## Wheel, tests and preservation

- Wheel status: `passed`; path: `dist/payer_audit-0.5.0-py3-none-any.whl`; SHA-256: `74418d3459557bafc15d92d5bc62f546ac28cf111be8a423ed29a2f76df412c4`.
- Tests: `Ran 133 tests in 25.549s; OK`. Full output is in `test_results.txt`; the pre-Phase 7 123-test baseline is in `baseline_test_results.txt`.
- `run_pipeline.py --unit 5 --profile pilot` and `--profile main` both completed by reusing validated Phase 7 artifacts; Unit II estimators were not refit. `pip check` passed after the wheel install.
- Preservation: 955 prior output files checked; missing protected files: 0; changed protected files: 0.
- Git metadata present in the workspace: `False`. No GitHub publication was attempted.
- The 40-million-line benchmark remains pending instructor acceptance and was not run. FastAPI and React/Tailwind remain out of scope.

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
