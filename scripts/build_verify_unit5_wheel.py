#!/usr/bin/env python3
"""Build, install and verify the payer_audit wheel, including a Spark worker."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    subprocess.run([sys.executable, "-m", "build", "--wheel"], cwd=ROOT, check=True)
    wheels = sorted((ROOT / "dist").glob("payer_audit-*.whl"), key=lambda path: path.stat().st_mtime)
    if not wheels:
        raise FileNotFoundError("python -m build did not produce dist/payer_audit-*.whl")
    wheel = wheels[-1]
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheel)], cwd=ROOT, check=True)
    probe = r'''
import json
from pathlib import Path
import payer_audit
from payer_audit.claims_processing import validated_left_join
from payer_audit.vectorized import segmented_charge_aggregate
from payer_audit.spark_job import create_spark_session, worker_package_version
import pandas as pd
joined, join_report = validated_left_join(
    pd.DataFrame({"claim_id": ["C1"]}), pd.DataFrame({"claim_id": ["C1"], "status": ["ok"]}),
    keys=["claim_id"], validate="one_to_one",
)
aggregated = segmented_charge_aggregate([0, 0, 1], [100, 200, 500], [1, 2, 5])
spark = create_spark_session("payer-audit-wheel-worker-probe")
try:
    worker_results = spark.sparkContext.parallelize(["worker-a", "worker-b"], 2).map(worker_package_version).collect()
finally:
    spark.stop()
print("WHEEL_PROBE=" + json.dumps({
    "version": payer_audit.__version__,
    "module_path": str(Path(payer_audit.__file__).resolve()),
    "join_rows": int(len(joined)),
    "join_count_preserved": join_report["row_count_preserved"],
    "segmented_groups": int(len(aggregated)),
    "segmented_amount_cents": aggregated.total_billed_cents.astype(int).tolist(),
    "spark_master": "local[2]",
    "worker_import_results": worker_results,
}))
'''
    with tempfile.TemporaryDirectory(prefix="payer-audit-wheel-outside-") as outside:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["SPARK_LOCAL_IP"] = "127.0.0.1"
        completed = subprocess.run(
            [sys.executable, "-c", probe], cwd=outside, env=env,
            text=True, capture_output=True, check=True,
        )
    lines = [line for line in completed.stdout.splitlines() if line.startswith("WHEEL_PROBE=")]
    if not lines:
        raise RuntimeError(f"Wheel probe emitted no result. stdout={completed.stdout!r}; stderr={completed.stderr!r}")
    result = json.loads(lines[-1].split("=", 1)[1])
    module_path = Path(result["module_path"])
    if "site-packages" not in str(module_path) or result["version"] != "0.5.0":
        raise AssertionError(f"Import did not resolve from the installed wheel: {result}")
    if result["segmented_groups"] != 2 or result["segmented_amount_cents"] != [300, 500]:
        raise AssertionError(f"Installed numerical function returned an unexpected result: {result}")
    if result["worker_import_results"] != ["worker-a:0.5.0", "worker-b:0.5.0"]:
        raise AssertionError(f"Local Spark workers did not import the installed wheel: {result}")
    report = {
        "status": "passed",
        "build_command": [sys.executable, "-m", "build", "--wheel"],
        "wheel_path": str(wheel.relative_to(ROOT)),
        "wheel_size_bytes": wheel.stat().st_size,
        "wheel_sha256": sha256(wheel),
        "installation": "installed into the active Unit V virtual environment with --no-deps",
        "import_test_working_directory": "temporary directory outside the repository",
        "probe": result,
        "worker_delivery": "wheel installed in the local driver/worker environment; no --py-files wheel shortcut used",
        "cluster_note": "Install the wheel and all required native/framework dependencies in both driver and worker Python environments before submitting Spark work.",
    }
    report_path = ROOT / "reports/phase7/wheel_verification.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
