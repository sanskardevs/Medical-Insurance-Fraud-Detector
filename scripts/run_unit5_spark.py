#!/usr/bin/env python3
"""Run the bounded local Spark and Pandas parity demonstration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from payer_audit.spark_job import run_spark_profile  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "main", "external_validation"), default="pilot")
    parser.add_argument("--sample-only", action="store_true", help="Mark this output as a bounded smoke run.")
    args = parser.parse_args()
    result = run_spark_profile(args.profile, ROOT, sample_only=args.sample_only)
    report_root = ROOT / "reports" / "phase7"
    for file_name, result_key in (("spark_summary.json", "summary"), ("spark_parity.json", "parity")):
        path = report_root / file_name
        current = json.loads(path.read_text()) if path.exists() else {"profiles": {}}
        current.setdefault("profiles", {})[args.profile] = (
            result if result_key == "summary" else result["spark_pandas_parity"]
        )
        path.write_text(json.dumps(current, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "profile": args.profile,
        "spark_version": result["spark_version"],
        "training_line_count": result["training_line_count"],
        "provider_procedure_cell_count": result["provider_procedure_cell_count"],
        "provider_feature_count": result["provider_feature_count"],
        "parity_passed": result["spark_pandas_parity"]["passed"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
