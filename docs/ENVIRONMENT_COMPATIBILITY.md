# Phase 2 environment and compatibility

## Local environment

- Operating system: macOS 27.2, Apple M5, ARM64, 10 logical processors.
- Memory: 16 GiB; available disk at Phase 1 start: about 145 GiB.
- Original Phase 1 environment: `.venv`, Python 3.14.8. It was preserved.
- Phase 2 environment: `.venv-phase2`, Python 3.12.16, pip 26.2.2.
- Java found locally: 25.0.4. Spark compatibility with this Java release has not been tested.

Python 3.12.16 was installed through Homebrew. Homebrew also ran its default cleanup, which removed older cached package versions and upgraded the local CA certificate bundle. The Phase 1 Python virtual environment was not changed.

Python 3.12 is the selected project baseline because it falls inside the compatibility ranges for the current planned numerical, data, statistics, Spark and deep-learning stack. Python 3.14 remains a separate Phase 1 environment; it was not used as the common project baseline.

## Phase 2 installed versions

`requirements-phase2.txt` pins the following packages in `.venv-phase2`:

- NumPy 2.2.6
- Pandas 2.3.3
- PyYAML 6.0.4
- PyArrow 26.0.1
- h5py 3.16.0
- Matplotlib 3.10.8
- Seaborn 0.13.2

These packages cover local Parquet/HDF5 handling, numeric fixture preparation, data validation and descriptive plots. KaggleHub remains in the Phase 1 environment and full-project metadata, but is not installed into `.venv-phase2` because Phase 2 uses the already acquired files.

## Future package compatibility review

| Planned library | Compatibility finding used for the decision | Phase 2 status |
|---|---|---|
| NumPy | The pinned 2.2.6 is within Numba 0.68.1's documented NumPy `<2.6` range. | Installed |
| Pandas | 2.3.3 supports Python 3.12 and works with the selected PyArrow Parquet engine. | Installed |
| PyArrow | Version 26 publishes Python 3.12 macOS ARM64 wheels. | Installed |
| Numba | The current support table covers Python 3.12 and NumPy 2.2.6. | Deferred; no kernels compiled |
| h5py | Version 3.16 supports Python 3.12 and has a macOS ARM64 wheel. | Installed |
| Patsy | The current release supports Python 3.12. | Deferred; no formula fitted |
| Statsmodels | Current releases support Python 3.12 and Pandas 2.3. | Deferred; no OLS fitted |
| Scikit-learn | Current stable releases support Python 3.12. | Deferred; no estimator fitted |
| PySpark | Current Spark Python APIs require Python 3.11 or newer; local Java must also be validated against the selected Spark line. | Deferred; no Spark job; Java 25 not validated |
| TensorFlow/Keras | Official installation guidance lists Python 3.9–3.12 for the current pip release line. | Deferred; no install or training |
| PyTorch | Current stable guidance supports Python 3.10 or newer and macOS Apple Silicon. | Deferred; no install or training |

The compatibility review is a version-selection basis, not a claim that the deferred libraries were installed or locally tested. Install those dependencies in a later implementation phase after the assignment and hardware-specific needs are confirmed.

## Primary references

- [Numba installation and version support](https://numba.readthedocs.io/en/stable/user/installing.html)
- [Apache Spark PySpark installation](https://spark.apache.org/docs/latest/api/python/getting_started/install.html)
- [TensorFlow pip installation](https://www.tensorflow.org/install/pip)
- [PyTorch local installation selector](https://pytorch.org/get-started/locally/)
- [PyArrow installation](https://arrow.apache.org/docs/26.0/python/install.html)
- [h5py installation](https://docs.h5py.org/en/stable/build.html)
- [Statsmodels installation](https://www.statsmodels.org/stable/install.html)
- [Scikit-learn installation](https://scikit-learn.org/stable/install.html)
- [Patsy documentation](https://patsy.readthedocs.io/en/latest/)
