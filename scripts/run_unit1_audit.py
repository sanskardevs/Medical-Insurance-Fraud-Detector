#!/usr/bin/env python3
"""Run the Unit I audit against one source-specific local cohort/profile."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from payer_audit.audit import ClaimAuditEngine, strict_demo_exception, summarize_findings
from payer_audit.claims_processing import procedure_frequency, provider_summary
from payer_audit.data.validation import verify_raw_checksums
from payer_audit.ingest import ClaimSourceFactory, SyntheticClaimsAdapter


def _dataset_version(source: str, profile: str, cohort: str) -> str:
    if source == "synthetic":
        path = ROOT / "reports/phase2/generation_summary.json"
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
            settings = summary.get("profiles", {}).get(profile, {})
            return f"{settings.get('dataset_id', 'SYNTH')}; generator seed={settings.get('seed', 'unknown')}"
    versions = {
        "D01": "Phase 1 acquired snapshot; no upstream revision identifier was recorded.",
        "D07": "Hugging Face revision 935f3392578d3abf9d1af6b061254029fc9ef149.",
        "D08": "Hugging Face revision 7309ddb30e67468748b7aa9182d8517fe28c2f9c.",
    }
    suffix = f"; cohort={cohort}" if source == "D01" else ""
    return versions.get(source, "Phase 1/2 source-specific local snapshot") + suffix


def _run_key(result_source: str, cohort_or_profile: str | None) -> str:
    return f"{result_source}:{cohort_or_profile or 'default'}"


def _upsert_json_report(path: Path, key: str, value: dict[str, Any]) -> None:
    if path.exists():
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = {}
    else:
        current = {}
    if not isinstance(current, dict):
        current = {}
    current[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(current, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def _write_outputs(result: Any, batch: Any, output_dir: Path, *, source_arg: str, profile: str, cohort: str, strict_demo: bool, report_dir: Path | None = None) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    detailed = result.to_frame()
    summary = summarize_findings(result)
    summary_path = output_dir / "audit_summary.csv"
    summary.to_csv(summary_path, index=False)
    provider_frame = provider_summary(batch)
    provider_frame.to_csv(output_dir / "provider_summary.csv", index=False)
    procedure_frequency(batch.lines).to_csv(output_dir / "procedure_frequency.csv", index=False)
    peer_path = None
    if not result.peer_reference_rows.empty:
        peer_path = output_dir / "peer_reference_lookup.parquet"
        result.peer_reference_rows.to_parquet(peer_path, index=False, compression="zstd")
    parquet_path = output_dir / "audit_results.parquet"
    detailed.to_parquet(parquet_path, index=False, compression="zstd")
    jsonl_path = output_dir / "audit_findings.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for finding in result.findings:
            handle.write(json.dumps(finding.to_dict(), sort_keys=True, default=str) + "\n")
    raw_verification = verify_raw_checksums(ROOT)
    metadata = {
        "source": result.source,
        "source_argument": source_arg,
        "cohort_or_profile": result.cohort_or_profile,
        "input_dataset_version": _dataset_version(result.source, profile, cohort),
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "audit_cutoff": result.findings[0].audit_cutoff if result.findings else None,
        "claims_processed": result.summary["claims_processed"],
        "claim_lines_processed": result.summary["claim_lines_processed"],
        "provider_summary_rows": int(len(provider_frame)),
        "peer_reference_rows": int(len(result.peer_reference_rows)),
        "peer_reference_file": peer_path.name if peer_path else None,
        "supported_rules": sorted({finding.rule_id for finding in result.findings}),
        "findings_by_rule_and_status": summary.to_dict(orient="records"),
        "finding_level_counts": result.summary["finding_level_counts"],
        "unique_claim_denominator": result.summary["unique_claim_denominator"],
        "unique_claims_with_findings_by_status": result.summary["unique_claims_with_findings_by_status"],
        "audit_coverage": result.summary["audit_coverage"],
        "execution_errors": result.summary["execution_errors"],
        "runtime_seconds": result.runtime_seconds,
        "raw_checksum_verification": {
            "raw_files_checked": raw_verification["raw_files_checked"],
            "raw_files_match": raw_verification["raw_files_match"],
            "archive_members_checked": raw_verification["archive_members_checked"],
            "archive_members_match": raw_verification["archive_members_match"],
        },
        "labels_loaded": False,
        "hidden_service_truth_loaded": False,
        "official_ncci_reference_used": False,
    }
    with (output_dir / "execution_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")

    report_root = report_dir or ROOT / "reports/phase3"
    report_root.mkdir(parents=True, exist_ok=True)
    key = _run_key(result.source, result.cohort_or_profile)
    _upsert_json_report(report_root / "audit_coverage.json", key, result.summary)
    _upsert_json_report(report_root / "join_validation_report.json", key, result.join_report)
    global_summary_path = report_root / "audit_summary.csv"
    old = pd.read_csv(global_summary_path) if global_summary_path.exists() and global_summary_path.stat().st_size else pd.DataFrame()
    if not old.empty:
        old = old.loc[~((old["source"].astype(str) == result.source) & (old["cohort_or_profile"].fillna("").astype(str) == str(result.cohort_or_profile or "")))]
    pd.concat([old, summary], ignore_index=True).to_csv(global_summary_path, index=False)

    exception = None
    if strict_demo and source_arg == "synthetic":
        adapter = SyntheticClaimsAdapter(ROOT, profile=profile)
        adapter.load()
        batch = adapter.normalize()
        exception = strict_demo_exception(batch.coding_rules_demo)
        _upsert_json_report(report_root / "exception_demo.json", key, exception)
    return {"metadata": metadata, "output_dir": str(output_dir), "exception_demo": exception}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=("synthetic", "D01", "D07", "D08"))
    parser.add_argument("--profile", choices=("pilot", "main", "external_validation"), default="pilot")
    parser.add_argument("--cohort", choices=("train", "test"), default="train")
    parser.add_argument("--audit-cutoff", help="Optional inclusive YYYY-MM-DD point-in-time audit cutoff.")
    parser.add_argument("--output-dir", type=Path, help="Override the source-specific default output directory.")
    parser.add_argument("--report-dir", type=Path, help="Override the default Phase 3 report directory.")
    parser.add_argument("--strict-demo", action="store_true", help="Run the fictional NCCI exception fixture separately after batch processing.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    adapter = ClaimSourceFactory.create(args.source, root=ROOT, cohort=args.cohort, profile=args.profile)
    result = ClaimAuditEngine().audit(adapter, audit_cutoff=args.audit_cutoff)
    batch = adapter._batch
    subdir = args.profile if args.source == "synthetic" else args.cohort if args.source == "D01" else "default"
    output_dir = args.output_dir or ROOT / "data/processed/audit_track" / result.source / subdir
    written = _write_outputs(result, batch, output_dir, source_arg=args.source, profile=args.profile, cohort=args.cohort, strict_demo=args.strict_demo, report_dir=args.report_dir)
    print(json.dumps({
        "source": result.source,
        "cohort_or_profile": result.cohort_or_profile,
        "claims_processed": result.summary["claims_processed"],
        "claim_lines_processed": result.summary["claim_lines_processed"],
        "finding_level_counts": result.summary["finding_level_counts"],
        "unique_claim_denominator": result.summary["unique_claim_denominator"],
        "unique_claims_with_findings": result.summary["unique_claims_with_any_finding"],
        "runtime_seconds": result.runtime_seconds,
        "output_dir": written["output_dir"],
        "exception_demo": written["exception_demo"],
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

