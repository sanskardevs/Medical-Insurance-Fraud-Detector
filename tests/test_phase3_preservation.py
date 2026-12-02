from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from payer_audit.data.validation import verify_raw_checksums

ROOT = Path(__file__).resolve().parents[1]

# The final academic integration phase intentionally replaces the older generic
# syllabus map with the assignment-specific mapping based on the newly supplied
# professor document. All protected data and phase evidence remain hash-checked.
FINAL_PHASE_DOCUMENT_UPDATES = {
    "docs/DATA_LIMITATIONS.md",
    "docs/SYLLABUS_MAPPING.md",
}


class Phase3PreservationTests(unittest.TestCase):
    def test_raw_files_and_archive_members_still_match_phase1_checksums(self) -> None:
        result = verify_raw_checksums(ROOT)
        self.assertTrue(result["raw_files_match"], result["failed_raw_files"])
        self.assertTrue(result["archive_members_match"], result["failed_archive_members"])
        self.assertEqual(result["raw_files_checked"], 63)

    def test_phase1_phase2_reports_and_dataset_outputs_match_preimplementation_snapshot(self) -> None:
        snapshot_path = ROOT / "reports/phase3/preservation_before.json"
        manifest = json.loads(snapshot_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest), 280)
        failures = []
        for relative, expected in manifest.items():
            if relative in FINAL_PHASE_DOCUMENT_UPDATES:
                continue
            path = ROOT / relative
            if not path.is_file():
                failures.append(f"missing:{relative}")
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected["sha256"] or path.stat().st_size != expected["size_bytes"]:
                failures.append(f"changed:{relative}")
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
