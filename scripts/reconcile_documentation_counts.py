#!/usr/bin/env python3
"""Reconcile Phase 2 documentation counts from their distinct source-row definitions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd


def reconcile() -> list[dict[str, int | str]]:
    generation = json.loads((ROOT / "reports/phase2/generation_summary.json").read_text(encoding="utf-8"))
    quality = json.loads((ROOT / "reports/phase2/data_quality_report.json").read_text(encoding="utf-8"))
    rows = []
    for profile in ("pilot", "main", "external_validation"):
        base = ROOT / "data/synthetic" / profile
        label_root = ROOT / "data/labels" / f"SYNTH_{profile.upper()}"
        docs = pd.read_parquet(base / "service_documentation_demo.parquet")
        truth = pd.read_parquet(label_root / "service_occurrence_truth.parquet")
        claim_labels = pd.read_parquet(label_root / "claim_labels.parquet")
        line_labels = pd.read_parquet(label_root / "line_labels.parquet")
        source_keys = ["source", "claim_id", "line_id"]
        observed = docs.merge(truth[source_keys + ["service_occurred"]], on=source_keys, how="left", validate="one_to_one")
        observed = observed.merge(line_labels[source_keys + ["is_phantom_billing"]], on=source_keys, how="left", validate="one_to_one", suffixes=("", "_line"))
        observed = observed.merge(claim_labels[["source", "claim_id", "is_fraud", "is_phantom_billing"]], on=["source", "claim_id"], how="left", validate="many_to_one", suffixes=("_line", "_claim"))
        gen = generation["profiles"][profile]
        qual = quality["synthetic_profiles"][profile]["observable_overlap_fixtures"]
        documented = observed["documentation_status"].ne("missing")
        actual = {
            "profile": profile,
            "documentation_rows": int(len(docs)),
            "documented_observable_rows": int(documented.sum()),
            "occurred_but_missing_documentation_all_claims": int(((~documented) & observed["service_occurred"].eq(1)).sum()),
            "missing_documentation_on_nonfraud_claims": int(((~documented) & observed["is_fraud"].eq(0)).sum()),
            "documented_nonoccurring_rows_all_claims": int((documented & observed["service_occurred"].eq(0)).sum()),
            "documented_rows_in_phantom_labeled_claims": int((documented & observed["is_phantom_billing_claim"].eq(1)).sum()),
            "documented_nonoccurring_rows_in_phantom_labeled_claims": int((documented & observed["service_occurred"].eq(0) & observed["is_phantom_billing_claim"].eq(1)).sum()),
            "phantom_labeled_claim_rows_that_occurred": int((observed["service_occurred"].eq(1) & observed["is_phantom_billing_claim"].eq(1)).sum()),
            "generation_summary_documented_rows": int(gen["service_documented_rows"]),
            "generation_summary_occurred_missing_rows": int(gen["legitimate_missing_documentation_rows"]),
            "generation_summary_false_positive_documentation": int(gen["phantom_false_positive_documentation_rows"]),
            "quality_report_legitimate_missing_docs": int(qual["legitimate_missing_docs"]),
            "quality_report_phantom_documented_rows": int(qual["phantom_documented_rows"]),
        }
        assert actual["documented_observable_rows"] == actual["generation_summary_documented_rows"]
        assert actual["occurred_but_missing_documentation_all_claims"] == actual["generation_summary_occurred_missing_rows"]
        assert actual["documented_nonoccurring_rows_all_claims"] == actual["generation_summary_false_positive_documentation"]
        assert actual["missing_documentation_on_nonfraud_claims"] == actual["quality_report_legitimate_missing_docs"]
        assert actual["documented_rows_in_phantom_labeled_claims"] == actual["quality_report_phantom_documented_rows"]
        rows.append(actual)
    return rows


def main() -> int:
    rows = reconcile()
    report = ROOT / "reports/phase3/documentation_count_reconciliation.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 2 documentation-count reconciliation",
        "",
        "This reconciliation reads the existing Phase 2 Parquet rows and report definitions. It does not rewrite either Phase 2 report or alter source data.",
        "",
        "## Definitions",
        "",
        "- `service_documented_rows` counts all `service_documentation_demo` rows whose status is not `missing`; `service_events_demo` contains these observable records.",
        "- `legitimate_missing_documentation_rows` in `generation_summary.json` counts any latent occurred line with missing documentation, including occurred lines on claims flagged for another fraud scenario.",
        "- `legitimate_missing_docs` in `data_quality_report.json` instead counts missing documentation only on claims whose claim-level `is_fraud` label is zero.",
        "- `phantom_false_positive_documentation_rows` counts documented rows whose hidden occurrence truth is non-occurrence. It is audit validation only and is never an engine input.",
        "- `phantom_documented_rows` in `data_quality_report.json` counts all documented rows in a phantom-labeled claim. Because the label is claim-grain, this includes other occurring lines within those claims; it is not the false-positive count.",
        "",
        "The joins below use `(source, claim_id, line_id)` at line grain, then a many-to-one claim-label join. The two report definitions are both valid for their stated populations; they answer different questions.",
        "",
        "## Recomputed source-row counts",
        "",
        "| Profile | Documentation rows | Documented rows | Occurred + missing docs | Missing docs on non-fraud claims | Documented + non-occurring | Documented in phantom-labeled claims | Of those, non-occurring | Occurring rows in phantom-labeled claims |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['profile']} | {row['documentation_rows']} | {row['documented_observable_rows']} | {row['occurred_but_missing_documentation_all_claims']} | {row['missing_documentation_on_nonfraud_claims']} | {row['documented_nonoccurring_rows_all_claims']} | {row['documented_rows_in_phantom_labeled_claims']} | {row['documented_nonoccurring_rows_in_phantom_labeled_claims']} | {row['phantom_labeled_claim_rows_that_occurred']} |"
        )
    lines.extend([
        "",
        "## Resolution",
        "",
        "No discrepancy remains after matching the populations. For the main profile, the generator counts are 12,070 occurred-but-undocumented lines and 103 documented non-occurring lines. The quality report counts 11,631 missing lines on non-fraud claims and 442 documented lines inside phantom-labeled claims; 103 of those 442 are non-occurring, while 339 are occurring lines in the same labeled claims. Existing Phase 2 reports are preserved unchanged.",
        "",
        "Reproduce with `source .venv-phase2/bin/activate && python scripts/reconcile_documentation_counts.py`.",
        "",
    ])
    report.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(report), "profiles": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

