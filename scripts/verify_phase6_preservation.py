#!/usr/bin/env python3
"""Verify the pre-Phase-6 SHA-256 snapshot and protected Phase 1–5 outputs."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "reports/phase6/preservation_snapshot.json"
REPORT = ROOT / "reports/phase6/preservation_verification.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_protected(relative: str) -> bool:
    return (
        relative.startswith(("data/", "models/", "references/"))
        or any(relative.startswith(f"reports/phase{phase}/") for phase in range(1, 6))
    )


def main() -> int:
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    missing: list[str] = []
    changed: list[str] = []
    changed_protected: list[str] = []
    for entry in snapshot["files"]:
        relative = entry["path"]
        path = ROOT / relative
        if not path.is_file():
            missing.append(relative)
            continue
        if path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
            changed.append(relative)
            if is_protected(relative):
                changed_protected.append(relative)
    result = {
        "snapshot": "reports/phase6/preservation_snapshot.json",
        "snapshot_created_at_utc": snapshot["created_at_utc"],
        "snapshot_scope": snapshot["scope"],
        "snapshot_file_count": snapshot["file_count"],
        "snapshot_total_bytes": snapshot["total_bytes"],
        "missing_previous_files": sorted(missing),
        "changed_previous_files": sorted(changed),
        "changed_protected_files": sorted(changed_protected),
        "phase1_through_phase5_files_unchanged": not missing and not changed_protected,
        "expected_phase6_source_changes": [
            ".gitignore", "README.md", "run_pipeline.py", "tests/test_unit2.py",
            "tests/test_unit3_peer_benchmarking.py",
        ],
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["phase1_through_phase5_files_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
