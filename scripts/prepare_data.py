#!/usr/bin/env python3
"""Verify immutable Phase 1 sources and create source-specific Phase 2 tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from payer_audit.data.normalization import normalize_sources
from payer_audit.data.split import build_d01_splits
from payer_audit.data.validation import verify_raw_checksums


def main() -> int:
    report_root = ROOT / "reports" / "phase2"
    report_root.mkdir(parents=True, exist_ok=True)
    checks = verify_raw_checksums(ROOT)
    (report_root / "raw_checksum_verification.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    if not checks["raw_files_match"] or not checks["archive_members_match"]:
        raise SystemExit("Raw checksum validation failed; no normalization was started.")
    normalized = normalize_sources(ROOT)
    provider_splits = build_d01_splits(ROOT / "data" / "interim", ROOT / "data" / "splits", label_root=ROOT / "data" / "labels")
    summary = {
        "raw_files_checked": checks["raw_files_checked"],
        "archive_members_checked": checks["archive_members_checked"],
        "normalization": normalized,
        "d01_labeled_provider_splits": provider_splits["partition"].value_counts().to_dict(),
    }
    (report_root / "preparation_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"raw_files": checks["raw_files_checked"], "archive_members": checks["archive_members_checked"],
                      "normalized_sources": [item["source"] for item in normalized["sources"]],
                      "d01_provider_splits": summary["d01_labeled_provider_splits"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
