#!/usr/bin/env python3
"""Generate only the authorized pilot, main and external validation profiles."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from payer_audit.data.generator import generate_profile
from payer_audit.data.split import build_synthetic_splits
from payer_audit.data.storage_fixtures import create_graph_fixtures, create_numerical_fixtures, create_storage_smoke


def _write_processed_tracks() -> None:
    processed = ROOT / "data" / "processed"
    # Feature-bearing outputs have their own track roots; labels stay under data/labels.
    for rel in ["provider_track", "claim_track", "statistical_track", "graph_track"]:
        (processed / rel).mkdir(parents=True, exist_ok=True)
    for source, table in [("D07", "claim_lines"), ("D08", "claim_lines")]:
        src = ROOT / "data" / "interim" / source / f"{table}.parquet"
        dest = processed / "claim_track" / source / f"{table}.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    d01_source = ROOT / "data" / "interim" / "D01"
    d01_claim_target = processed / "claim_track" / "D01"
    d01_claim_target.parent.mkdir(parents=True, exist_ok=True)
    if d01_claim_target.exists():
        shutil.rmtree(d01_claim_target)
    shutil.copytree(d01_source, d01_claim_target)
    d01_provider_target = processed / "provider_track" / "D01"
    d01_provider_target.mkdir(parents=True, exist_ok=True)
    for cohort in ("train", "test"):
        shutil.copy2(d01_source / cohort / "providers.parquet", d01_provider_target / f"providers_{cohort}.parquet")
    d08_provider = ROOT / "data" / "interim" / "D08" / "providers.parquet"
    target_provider = processed / "provider_track" / "D08" / "providers.parquet"
    target_provider.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(d08_provider, target_provider)
    d07_provider = ROOT / "data" / "interim" / "D07" / "providers.parquet"
    d07_provider_target = processed / "provider_track" / "D07" / "providers.parquet"
    d07_provider_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(d07_provider, d07_provider_target)
    synth_provider = ROOT / "data" / "synthetic" / "main" / "providers.parquet"
    synth_provider_target = processed / "provider_track" / "SYNTH" / "main_providers.parquet"
    synth_provider_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(synth_provider, synth_provider_target)
    synth_lines = ROOT / "data" / "synthetic" / "main" / "claim_lines.parquet"
    synth_lines_target = processed / "claim_track" / "SYNTH" / "main_claim_lines.parquet"
    synth_lines_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(synth_lines, synth_lines_target)
    synth_features = ROOT / "data" / "synthetic" / "main" / "model_features.parquet"
    synth_features_target = processed / "statistical_track" / "SYNTH" / "main_model_features.parquet"
    synth_features_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(synth_features, synth_features_target)
    d08_retrospective = ROOT / "data" / "interim" / "D08" / "retrospective_formula_demo.parquet"
    target_retrospective = processed / "statistical_track" / "D08" / "retrospective_formula_demo.parquet"
    target_retrospective.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(d08_retrospective, target_retrospective)


def _write_partitioned_main(lines: pd.DataFrame) -> dict[str, object]:
    destination = ROOT / "data" / "processed" / "claim_track" / "SYNTH" / "main_partitioned"
    if destination.exists():
        shutil.rmtree(destination)
    partitioned = lines.copy()
    dates = pd.to_datetime(partitioned["service_date"])
    partitioned["service_year"] = dates.dt.year.astype("string")
    partitioned["service_month"] = dates.dt.month.astype("string").str.zfill(2)
    partitioned.to_parquet(destination, index=False, compression="zstd", partition_cols=["service_year", "service_month"])
    roundtrip = pd.read_parquet(destination)
    result = {
        "path": destination.relative_to(ROOT).as_posix(), "partition_columns": ["service_year", "service_month"],
        "row_count": len(roundtrip), "expected_row_count": len(lines), "row_count_matches": len(roundtrip) == len(lines),
    }
    if not result["row_count_matches"]:
        raise AssertionError("Partitioned claim-line Parquet row count does not match source table")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "generation.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    reports = ROOT / "reports" / "phase2"
    reports.mkdir(parents=True, exist_ok=True)
    synthetic_root = ROOT / "data" / "synthetic"
    labels_root = ROOT / "data" / "labels"
    split_root = ROOT / "data" / "splits"
    summaries: dict[str, object] = {}
    fraud_rows: list[dict[str, object]] = []
    for name in ("pilot", "main", "external_validation"):
        settings = dict(config["profiles"][name])
        settings["dataset_id"] = f"SYNTH_{name.upper()}"
        profile = synthetic_root / name
        label_path = labels_root / settings["dataset_id"]
        summaries[name] = generate_profile(settings, profile, label_path)
        build_synthetic_splits(profile, label_path, split_root, seed=int(settings["seed"]))
        summary = summaries[name]
        for scenario, count in summary["scenario_counts"].items():
            fraud_rows.append({
                "source": settings["dataset_id"], "profile": name, "scenario": scenario,
                "claim_count": int(count), "fraud_prevalence": summary["fraud_prevalence"],
                "scenario_fraction_among_fraud": float(count) / int(summary["fraud_claims"]) if summary["fraud_claims"] else 0.0,
                "synthetic_only": True,
            })
        edge_src = profile / "provider_patient_edges.parquet"
        edge_dest = ROOT / "data" / "processed" / "graph_track" / "SYNTH" / f"{name}_provider_patient_edges.parquet"
        edge_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(edge_src, edge_dest)
    _write_processed_tracks()
    main_lines = pd.read_parquet(synthetic_root / "main" / "claim_lines.parquet")
    partitioned_summary = _write_partitioned_main(main_lines)
    storage_summary = create_storage_smoke(main_lines, ROOT / "data" / "storage" / "smoke")
    graph_summary = create_graph_fixtures(ROOT / "data" / "processed" / "graph_track" / "fixtures", labels_root / "GRAPH_FIXTURES")
    numerical_summary = create_numerical_fixtures(ROOT / "data" / "synthetic" / "numerical_fixtures")
    (reports / "generation_summary.json").write_text(json.dumps({"profiles": summaries, "storage_smoke": storage_summary,
        "graph_fixtures": graph_summary, "numerical_fixtures": numerical_summary,
        "partitioned_parquet": partitioned_summary,
        "performance_and_full_scale_generated": False}, indent=2, default=str) + "\n", encoding="utf-8")
    pd.DataFrame(fraud_rows).to_csv(reports / "fraud_distribution.csv", index=False)
    print(json.dumps({"profiles": {name: {"claims": item["claims"], "claim_lines": item["claim_lines"],
                                         "fraud_claims": item["fraud_claims"], "scenario_counts": item["scenario_counts"]}
                           for name, item in summaries.items()},
                      "storage": storage_summary, "partitioned_parquet": partitioned_summary,
                      "graph": graph_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
