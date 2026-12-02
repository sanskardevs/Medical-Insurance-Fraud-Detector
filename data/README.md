# Local data and fixtures

Dataset downloads, normalized tables, generated claim lines, labels, splits, and
large storage outputs stay local and are excluded from Git. Their locations and
reproduction commands are documented in [the source guide](../docs/DATA_SOURCES.md)
and [the reproducibility guide](../docs/REPRODUCIBILITY.md).

The repository keeps only the source registry and checksummed file manifest in
`metadata/`, plus small numerical and graph fixtures used by tests. The fixture
files are not source datasets and contain no real patient records. Acquisition
and inspection use `scripts/download_data.py` and `scripts/inspect_data.py`;
synthetic project data are generated with `scripts/generate_data.py`.

Do not infer claim-level fraud from the D01 provider labels. Do not combine
source datasets, currencies, or code versions without the documented
source-specific normalization and provenance.
