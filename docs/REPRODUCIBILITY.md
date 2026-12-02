# Reproducibility and environment

## Verified host

- macOS 27.2, ARM64 / Apple M5, 10 logical CPUs, 16 GiB RAM.
- Python 3.12.16; Java 25.0.4 for Spark.
- The integrated tested environment was `.venv-phase7`. `.venv-phase2` remains local and unchanged because its h5py and Matplotlib versions differ. `pip check` passed in both environments.
- Exact integrated dependency pins are in `requirements-unit5.txt`; the root `requirements.txt` selects that full five-unit set. TensorFlow is specified for macOS ARM64. No dependency upgrade is needed in the existing environments.

## Fresh environment setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
export JAVA_HOME="$(/usr/libexec/java_home -v 25)"
python -m pip check
```

The project was verified on macOS ARM64. Linux, Windows, other Python versions, GPU execution and multi-node Spark have not been validated.

## Data acquisition and preparation

```bash
python scripts/download_data.py --list
python scripts/download_data.py --dataset D01
python scripts/download_data.py --dataset D05
python scripts/download_data.py --dataset D07
python scripts/download_data.py --dataset D08
python scripts/inspect_data.py
python scripts/prepare_data.py
python scripts/generate_data.py --config configs/generation.yaml
```

Downloads are subject to source availability, credentials and licenses. CMS D02/D03 currently have recorded HTTP 403 outcomes. D04 practitioner PTP files remain license-gated. Do not run every configured download blindly or redistribute D07/D08 data; consult [DATA_SOURCES.md](DATA_SOURCES.md). `generate_data.py` creates Track C and related local synthetic files and should be used only when those inputs are absent or intentionally regenerated.

## Unit commands

Run from the repository root, after required sources and local datasets exist:

```bash
python scripts/run_unit1_audit.py --source synthetic --profile pilot
python scripts/run_unit2_statistics.py --profile pilot
python scripts/run_unit2_models.py --profile pilot
python scripts/run_unit3_vectorized.py --profile pilot
python scripts/run_unit4_graph.py --profile pilot
python scripts/run_unit4_storage.py --profile pilot
python scripts/run_unit5_spark.py --profile pilot
python scripts/run_unit5_neural.py --profile pilot
```

The common dispatcher supports `python run_pipeline.py --unit {1,2,3,4,5,all} --profile {pilot,main}`. It first checks local source/output files and validation metadata. Reuse requires checksums where available, valid parity/status fields, and the matching data/model artifacts. Missing inputs are reported as blocked; errors from started commands are failed. The dispatcher does not download/regenerate data or start the 40M benchmark. A fresh clone has no raw data or model checkpoints and will report that prerequisite gap rather than count historical reports as a successful run.

## Tests and package

```bash
python -m unittest discover -s tests -v
python -m pip check
python -m py_compile run_pipeline.py scripts/*.py src/payer_audit/*.py
python -m build --wheel
```

The verified wheel is `dist/payer_audit-0.5.0-py3-none-any.whl`. The local build report records SHA-256 `74418d3459557bafc15d92d5bc62f546ac28cf111be8a423ed29a2f76df412c4`; it was installed and imported from outside the repository and from local Spark workers.

## Optional 40M storage benchmark

The separate local execution completed and is not part of ordinary pipeline runs. Reproduction uses a 1.6GB Memmap and requires the explicit workload flag; ensure adequate free memory and disk before starting. It writes under `data/storage/unit4/benchmark_40m_isolated/` and does not create a second 40M HDF5 file.

```bash
PYTHONPATH=src .venv-phase2/bin/python reports/unit4_40m_benchmark/run_isolated_benchmark.py \
  --confirm-large-workload --chunk-size 100000
```

The recorded 4.548391 seconds is benchmark-body time through verification; it excludes process startup and report/ZIP creation. The data are deterministic synthetic benchmark records, not real claims. Instructor acceptance as academic evidence remains unconfirmed. Do not repeat the run as part of verification.
