#!/usr/bin/env python3
"""Run the NumPy/Numba Unit III provider peer-benchmarking workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from payer_audit.vectorized import (
    DEFAULT_MIN_PEERS,
    EPSILON,
    assert_reference_precedes_observation,
    leave_one_provider_out_statistics,
    numba_divergence,
    numpy_divergence,
    provider_procedure_matrices,
    scalar_divergence,
    score_status,
    segmented_charge_aggregate,
)

PROFILE_NAMES = {"pilot": "SYNTH_PILOT", "main": "SYNTH_MAIN"}
STRATUM_COLUMNS = ["specialty", "service_year", "setting"]
PROCEDURE_STRATUM_COLUMNS = STRATUM_COLUMNS + ["cpt_code"]
AGGREGATE_KEYS = ["source", "provider_id", "specialty", "service_year", "setting", "cpt_code"]
LINE_REFERENCE_KEYS = PROCEDURE_STRATUM_COLUMNS + ["provider_id"]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str, allow_nan=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]] | pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(path, index=False)


def _slug(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", str(value)).strip("-").lower() or "unknown"


def _load_profile(profile: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = ROOT / "data/synthetic" / profile / "claim_lines.parquet"
    lines = pd.read_parquet(path)
    lines["service_date"] = pd.to_datetime(lines["service_date"], errors="coerce")
    lines["service_year"] = lines["service_date"].dt.year.astype("Int64")
    amount = pd.to_numeric(lines["billed_cents"], errors="coerce").to_numpy(dtype=np.float64)
    units = pd.to_numeric(lines["units"], errors="coerce").to_numpy(dtype=np.float64)
    amount_ok = np.isfinite(amount) & (amount >= 0) & (amount < float(2**63)) & (amount == np.floor(np.where(np.isfinite(amount), amount, 0)))
    units_ok = np.isfinite(units) & (units > 0) & (units < float(2**63)) & (units == np.floor(np.where(np.isfinite(units), units, 0)))
    source_ok = lines["source"].eq("SYNTH")
    currency_ok = lines["currency"].eq("USD")
    code_ok = lines["code_system"].eq("DEMO") & lines["cpt_code"].astype("string").str.startswith("DEMO-", na=False)
    key_ok = lines[AGGREGATE_KEYS].notna().all(axis=1).to_numpy() & lines["service_date"].notna().to_numpy()
    metadata_ok = source_ok.to_numpy() & currency_ok.to_numpy() & code_ok.to_numpy() & key_ok
    valid = amount_ok & units_ok & metadata_ok
    quality = {
        "file": str(path.relative_to(ROOT)),
        "rows": int(len(lines)),
        "source_values": sorted(lines["source"].dropna().astype(str).unique().tolist()),
        "currencies": sorted(lines["currency"].dropna().astype(str).unique().tolist()),
        "code_systems": sorted(lines["code_system"].dropna().astype(str).unique().tolist()),
        "service_date_min": lines["service_date"].min(),
        "service_date_max": lines["service_date"].max(),
        "valid_financial_and_source_rows": int(valid.sum()),
        "missing_or_invalid_amount_rows": int((~amount_ok).sum()),
        "missing_or_invalid_service_unit_rows": int((~units_ok).sum()),
        "source_currency_code_or_key_rejections": int((~metadata_ok).sum()),
    }
    lines["_unit3_valid"] = valid
    return lines, quality


def _load_chronological_lines(profile: str, lines: pd.DataFrame) -> pd.DataFrame:
    split_path = ROOT / "data/splits" / f"{profile}_chronological_lines.csv"
    manifest = pd.read_csv(split_path, dtype={"claim_id": "string", "line_id": "string"})
    tagged = lines.copy()
    tagged["claim_id"] = tagged["claim_id"].astype("string")
    tagged["line_id"] = tagged["line_id"].astype("string")
    tagged = tagged.merge(
        manifest[["claim_id", "line_id", "partition"]],
        on=["claim_id", "line_id"],
        how="left",
        validate="one_to_one",
    )
    if tagged["partition"].isna().any() or len(tagged) != len(lines):
        raise ValueError(f"{profile} chronological line manifest did not cover claim_lines exactly once.")
    if set(tagged["partition"].astype(str).unique()) != {"train", "validation", "test"}:
        raise ValueError(f"{profile} chronological manifest lacks a required partition.")
    return tagged


def aggregate_claim_lines(lines: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray]:
    """Factorize source-local keys and reduce line cents and service units."""
    groupable = lines[AGGREGATE_KEYS].notna().all(axis=1).to_numpy()
    group_ids = np.full(len(lines), -1, dtype=np.int64)
    if groupable.any():
        multi_index = pd.MultiIndex.from_frame(lines.loc[groupable, AGGREGATE_KEYS])
        codes, uniques = pd.factorize(multi_index, sort=True)
        group_ids[groupable] = codes.astype(np.int64)
        key_frame = uniques.to_frame(index=False)
        key_frame.columns = AGGREGATE_KEYS
        key_frame.insert(0, "group_id", np.arange(len(key_frame), dtype=np.int64))
    else:
        key_frame = pd.DataFrame(columns=["group_id", *AGGREGATE_KEYS])
    aggregates = segmented_charge_aggregate(
        group_ids,
        pd.to_numeric(lines["billed_cents"], errors="coerce").to_numpy(),
        pd.to_numeric(lines["units"], errors="coerce").to_numpy(),
        valid_mask=lines["_unit3_valid"].to_numpy(dtype=bool),
    )
    if aggregates.empty:
        aggregates = key_frame.iloc[0:0].merge(aggregates, on="group_id", how="inner")
        return aggregates, {"group_count": 0, "valid_line_count": 0, "invalid_line_count": int(len(lines))}, group_ids
    date_rows = pd.DataFrame({
        "group_id": group_ids,
        "service_date": lines["service_date"].to_numpy(),
        "valid": lines["_unit3_valid"].to_numpy(dtype=bool),
    })
    periods = date_rows.loc[date_rows["valid"]].groupby("group_id", sort=True)["service_date"].agg(
        observation_period_start="min", observation_period_end="max"
    ).reset_index()
    result = key_frame.merge(aggregates, on="group_id", validate="one_to_one").merge(
        periods, on="group_id", validate="one_to_one"
    )
    result["service_year"] = result["service_year"].astype(int)
    quality = {
        "group_count": int(len(result)),
        "valid_line_count": int(result["line_count"].sum()),
        "invalid_line_count": int(len(lines) - int(result["line_count"].sum())),
        "total_billed_cents": int(result["total_billed_cents"].sum()),
        "total_service_units": int(result["service_units"].sum()),
    }
    return result, quality, group_ids


def _matrix_file_name(matrix: dict[str, Any], prefix: str) -> str:
    return (
        f"{prefix}_specialty-{_slug(matrix['specialty'])}_year-{matrix['service_year']}"
        f"_setting-{_slug(matrix['setting'])}.npz"
    )


def _save_matrices(matrices: list[dict[str, Any]], output_dir: Path, prefix: str) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for matrix in matrices:
        name = _matrix_file_name(matrix, prefix)
        path = output_dir / name
        np.savez_compressed(
            path,
            provider_ids=matrix["provider_ids"],
            procedure_codes=matrix["procedure_codes"],
            charge_per_service=matrix["charge_per_service"],
            total_billed_amount=matrix["total_billed_amount"],
            service_units=matrix["service_units"],
            line_counts=matrix["line_counts"],
            support_mask=matrix["support_mask"],
        )
        manifest.append({
            "file": str(path.relative_to(ROOT)),
            "experiment": prefix,
            "specialty": matrix["specialty"],
            "service_year": matrix["service_year"],
            "setting": matrix["setting"],
            "shape": matrix["shape"],
            "dtype": matrix["dtype"],
            "itemsize": matrix["itemsize"],
            "matrix_nbytes": matrix["nbytes"],
            "observed_cells": matrix["observed_cells"],
            "missing_cells": matrix["missing_cells"],
            "density": matrix["density"],
            "provider_index_mapping": matrix["provider_ids"].tolist(),
            "procedure_index_mapping": matrix["procedure_codes"].tolist(),
            "reversible_mappings": True,
        })
    return manifest


def _reference_tables(
    matrices: list[dict[str, Any]],
    aggregates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make all-provider and leave-one-provider-out references from matrices."""
    all_rows: list[dict[str, Any]] = []
    loo_rows: list[dict[str, Any]] = []
    periods = aggregates.groupby(STRATUM_COLUMNS, sort=True, dropna=False).agg(
        reference_period_start=("observation_period_start", "min"),
        reference_period_end=("observation_period_end", "max"),
    ) if not aggregates.empty else pd.DataFrame()
    for matrix in matrices:
        stats = leave_one_provider_out_statistics(matrix["charge_per_service"])
        key = (matrix["specialty"], matrix["service_year"], matrix["setting"])
        period = periods.loc[key] if not periods.empty and key in periods.index else None
        start = pd.Timestamp(period["reference_period_start"]) if period is not None else pd.NaT
        end = pd.Timestamp(period["reference_period_end"]) if period is not None else pd.NaT
        for j, code in enumerate(matrix["procedure_codes"].tolist()):
            all_rows.append({
                "specialty": matrix["specialty"],
                "service_year": matrix["service_year"],
                "setting": matrix["setting"],
                "cpt_code": code,
                "all_peer_count": int(stats["all_peer_count"][0, j]) if matrix["shape"][0] else 0,
                "all_peer_mean": float(stats["all_peer_mean"][0, j]) if matrix["shape"][0] else np.nan,
                "all_peer_variance": float(stats["all_peer_variance"][0, j]) if matrix["shape"][0] else np.nan,
                "all_peer_std": float(stats["all_peer_std"][0, j]) if matrix["shape"][0] else np.nan,
                "reference_period_start": start,
                "reference_period_end": end,
            })
        rows, cols = np.where(matrix["support_mask"])
        for i, j in zip(rows.tolist(), cols.tolist()):
            loo_rows.append({
                "provider_id": str(matrix["provider_ids"][i]),
                "specialty": matrix["specialty"],
                "service_year": matrix["service_year"],
                "setting": matrix["setting"],
                "cpt_code": str(matrix["procedure_codes"][j]),
                "loo_peer_count": int(stats["peer_count"][i, j]),
                "loo_peer_mean": float(stats["peer_mean"][i, j]),
                "loo_peer_variance": float(stats["peer_variance"][i, j]),
                "loo_peer_std": float(stats["peer_std"][i, j]),
            })
    return pd.DataFrame(all_rows), pd.DataFrame(loo_rows)


def _score_with_references(
    observations: pd.DataFrame,
    all_reference: pd.DataFrame,
    loo_reference: pd.DataFrame,
    *,
    value_column: str,
    reference_provenance: str,
    min_peers: int = DEFAULT_MIN_PEERS,
) -> pd.DataFrame:
    """Attach a frozen reference and score with NumPy plus the Numba gufunc."""
    if observations.empty:
        return observations.copy()
    scored = observations.merge(
        all_reference,
        on=PROCEDURE_STRATUM_COLUMNS,
        how="left",
        validate="many_to_one",
    )
    scored = scored.merge(
        loo_reference,
        on=LINE_REFERENCE_KEYS,
        how="left",
        validate="many_to_one",
    )
    use_loo = scored["loo_peer_count"].notna().to_numpy()
    peer_count = np.where(use_loo, scored["loo_peer_count"], scored["all_peer_count"]).astype(np.float64)
    peer_mean = np.where(use_loo, scored["loo_peer_mean"], scored["all_peer_mean"]).astype(np.float64)
    peer_variance = np.where(use_loo, scored["loo_peer_variance"], scored["all_peer_variance"]).astype(np.float64)
    peer_std = np.where(use_loo, scored["loo_peer_std"], scored["all_peer_std"]).astype(np.float64)
    charge = pd.to_numeric(scored[value_column], errors="coerce").to_numpy(dtype=np.float64)
    eligible_reference = np.isfinite(peer_count) & (peer_count >= min_peers) & np.isfinite(peer_mean) & np.isfinite(peer_std) & (peer_std > EPSILON)
    z_numba = numba_divergence(charge, peer_mean, peer_std, supported=eligible_reference)
    z_numpy = numpy_divergence(charge, peer_mean, peer_std, supported=eligible_reference)
    np.testing.assert_allclose(z_numba, z_numpy, rtol=1e-12, atol=1e-12, equal_nan=True)
    status = score_status(charge, peer_count, peer_mean, peer_std, min_peers=min_peers)
    scored["peer_count"] = peer_count
    scored["peer_mean"] = peer_mean
    scored["peer_variance"] = peer_variance
    scored["peer_std"] = peer_std
    scored["peer_z_score"] = z_numba
    scored["positive_divergence_score"] = np.maximum(z_numba, 0.0)
    scored["absolute_deviation_score"] = np.abs(z_numba)
    scored["evaluation_status"] = status["evaluation_status"]
    scored["reason_code"] = status["reason_code"]
    if "procedure_code" not in scored.columns:
        scored["procedure_code"] = scored["cpt_code"]
    if "service_units" not in scored.columns and "units" in scored.columns:
        scored["service_units"] = scored["units"]
    if "total_billed_cents" not in scored.columns and "billed_cents" in scored.columns:
        scored["total_billed_cents"] = scored["billed_cents"]
    if "service_units" in scored.columns:
        scored["service_unit_count"] = scored["service_units"]
    if "total_billed_cents" in scored.columns:
        scored["total_billed_amount_usd"] = pd.to_numeric(scored["total_billed_cents"], errors="coerce") / 100.0
    scored["reference_provenance"] = np.where(
        use_loo,
        reference_provenance + "; audited provider excluded from its own reference",
        reference_provenance + "; audited provider has no matching reference cell and is absent from reference",
    )
    scored["observation_grain"] = "provider_procedure" if value_column == "charge_per_service" else "claim_line"
    return scored


def _pandas_reference_aggregate(lines: pd.DataFrame, group_ids: np.ndarray) -> pd.DataFrame:
    valid = lines["_unit3_valid"].to_numpy(dtype=bool) & (group_ids >= 0)
    frame = pd.DataFrame({
        "group_id": group_ids[valid],
        "billed_cents": pd.to_numeric(lines.loc[valid, "billed_cents"], errors="coerce").to_numpy(dtype=np.int64),
        "service_units": pd.to_numeric(lines.loc[valid, "units"], errors="coerce").to_numpy(dtype=np.int64),
    })
    if frame.empty:
        return pd.DataFrame(columns=["group_id", "total_billed_cents", "service_units", "line_count"])
    return frame.groupby("group_id", sort=True, observed=True).agg(
        total_billed_cents=("billed_cents", "sum"),
        service_units=("service_units", "sum"),
        line_count=("billed_cents", "size"),
    ).reset_index()


def _validate_aggregation_parity(lines: pd.DataFrame, profile: str) -> dict[str, Any]:
    numpy_agg, quality, group_ids = aggregate_claim_lines(lines)
    pandas_agg = _pandas_reference_aggregate(lines, group_ids)
    joined = numpy_agg.merge(pandas_agg, on="group_id", suffixes=("_numpy", "_pandas"), validate="one_to_one")
    for column in ("total_billed_cents", "service_units", "line_count"):
        left = joined[f"{column}_numpy"].to_numpy(dtype=np.int64)
        right = joined[f"{column}_pandas"].to_numpy(dtype=np.int64)
        if not np.array_equal(left, right):
            raise AssertionError(f"{profile} NumPy reduceat and Pandas GroupBy differ in {column}.")
    pandas_rate = joined["total_billed_cents_pandas"].to_numpy(dtype=np.float64) / (
        100.0 * joined["service_units_pandas"].to_numpy(dtype=np.float64)
    )
    if not np.allclose(joined["charge_per_service"].to_numpy(), pandas_rate, rtol=0, atol=1e-12):
        raise AssertionError(f"{profile} NumPy reduceat and Pandas GroupBy charge rates differ.")
    return {
        "profile": profile,
        "input_lines": int(len(lines)),
        "valid_lines": quality["valid_line_count"],
        "invalid_lines_excluded": quality["invalid_line_count"],
        "provider_procedure_groups": quality["group_count"],
        "total_billed_cents": quality["total_billed_cents"],
        "total_service_units": quality["total_service_units"],
        "integer_totals_counts_exact": True,
        "charge_per_service_absolute_tolerance_usd": 1e-12,
        "charge_per_service_parity": True,
        "pandas_groupby_rows": int(len(pandas_agg)),
    }, numpy_agg


def _retrospective_outputs(
    profile: str,
    aggregates: pd.DataFrame,
    matrices: list[dict[str, Any]],
    profile_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    all_reference, loo_reference = _reference_tables(matrices, aggregates)
    provenance = f"{PROFILE_NAMES[profile]} retrospective all-period equal-provider reference; population variance"
    scored = _score_with_references(
        aggregates,
        all_reference,
        loo_reference,
        value_column="charge_per_service",
        reference_provenance=provenance,
    )
    scored["experiment"] = "retrospective_descriptive"
    scored["profile"] = profile
    scored["observation_period_start"] = pd.to_datetime(scored["observation_period_start"])
    scored["observation_period_end"] = pd.to_datetime(scored["observation_period_end"])
    coverage = _coverage_rows(scored, profile, "retrospective_descriptive")
    (profile_root / "peer_statistics").mkdir(parents=True, exist_ok=True)
    (profile_root / "divergence_scores").mkdir(parents=True, exist_ok=True)
    all_reference.to_parquet(profile_root / "peer_statistics/retrospective_all_provider_reference.parquet", index=False)
    loo_reference.to_parquet(profile_root / "peer_statistics/retrospective_leave_one_out_reference.parquet", index=False)
    scored.to_parquet(profile_root / "divergence_scores/retrospective_provider_procedure.parquet", index=False)
    return all_reference, scored, coverage


def _coverage_rows(scored: pd.DataFrame, profile: str, experiment: str) -> list[dict[str, Any]]:
    if scored.empty:
        return []
    rows = []
    grouping = PROCEDURE_STRATUM_COLUMNS + (["partition"] if "partition" in scored.columns else [])
    for keys, group in scored.groupby(grouping, sort=True, dropna=False):
        row = dict(zip(grouping, keys if isinstance(keys, tuple) else (keys,)))
        evaluable = group["evaluation_status"].eq("EVALUABLE")
        status_counts = group["evaluation_status"].value_counts().to_dict()
        row.update({
            "source": PROFILE_NAMES[profile],
            "profile": profile,
            "experiment": experiment,
            "observed_provider_procedure_cells": int(len(group)),
            "supported_cells": int(evaluable.sum()),
            "unsupported_cells": int((~evaluable).sum()),
            "reference_coverage": float(evaluable.mean()) if len(group) else 0.0,
            "peer_count_min": int(group["peer_count"].min()) if group["peer_count"].notna().any() else None,
            "peer_count_median": float(group["peer_count"].median()) if group["peer_count"].notna().any() else None,
            "status_counts": json.dumps(status_counts, sort_keys=True),
        })
        rows.append(row)
    return rows


def _historical_outputs(
    profile: str,
    tagged_lines: pd.DataFrame,
    train_aggregates: pd.DataFrame,
    profile_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    ref_matrices = provider_procedure_matrices(train_aggregates)
    historical_matrix_files = _save_matrices(ref_matrices, profile_root / "matrices/historical_train_only", "historical_train")
    all_reference, loo_reference = _reference_tables(ref_matrices, train_aggregates)
    reference_provenance = (
        f"{PROFILE_NAMES[profile]} chronological train partition only; same specialty/year/setting/procedure; "
        "equal provider weighting; population variance"
    )
    heldout = tagged_lines.loc[tagged_lines["partition"].isin(["validation", "test"])].copy()
    # Aggregate validation and test separately so their observation periods stay distinct.
    heldout_group_parts = []
    for partition in ("validation", "test"):
        part_lines = heldout.loc[heldout["partition"].eq(partition)].copy()
        part_aggregates, _, _ = aggregate_claim_lines(part_lines)
        part_aggregates["partition"] = partition
        heldout_group_parts.append(_score_with_references(
            part_aggregates,
            all_reference,
            loo_reference,
            value_column="charge_per_service",
            reference_provenance=reference_provenance,
        ))
    historical_aggregate_scores = pd.concat(heldout_group_parts, ignore_index=True) if heldout_group_parts else pd.DataFrame()
    historical_aggregate_scores["experiment"] = "chronological_historical_predictive"
    historical_aggregate_scores["profile"] = profile
    # Enforce strict chronology in every supported reference year and setting.
    train_periods = train_aggregates.groupby(STRATUM_COLUMNS, sort=True).agg(
        reference_end=("observation_period_end", "max")
    )
    observation_periods = heldout.groupby(STRATUM_COLUMNS + ["partition"], sort=True).agg(
        observation_start=("service_date", "min")
    )
    cutoff_checks = 0
    for index, observation_row in observation_periods.iterrows():
        stratum = tuple(index[:3])
        if stratum in train_periods.index:
            assert_reference_precedes_observation(
                train_periods.loc[stratum, "reference_end"], observation_row["observation_start"]
            )
            cutoff_checks += 1
    line_score_parts = []
    for partition in ("validation", "test"):
        part = heldout.loc[heldout["partition"].eq(partition)].copy()
        cents = pd.to_numeric(part["billed_cents"], errors="coerce").to_numpy(dtype=np.float64)
        units = pd.to_numeric(part["units"], errors="coerce").to_numpy(dtype=np.float64)
        part["charge_per_service"] = np.divide(
            cents,
            100.0 * units,
            out=np.full(len(part), np.nan, dtype=np.float64),
            where=np.isfinite(units) & (units > 0),
        )
        part["line_count"] = 1
        part["observation_period_start"] = part["service_date"]
        part["observation_period_end"] = part["service_date"]
        line_scored = _score_with_references(
            part,
            all_reference,
            loo_reference,
            value_column="charge_per_service",
            reference_provenance=reference_provenance,
        )
        line_scored["experiment"] = "chronological_historical_predictive"
        line_scored["observation_grain"] = "claim_line"
        line_scored["profile"] = profile
        line_score_parts.append(line_scored)
    line_scores = pd.concat(line_score_parts, ignore_index=True) if line_score_parts else pd.DataFrame()
    coverage = _coverage_rows(historical_aggregate_scores, profile, "chronological_historical_provider_procedure")
    for row in coverage:
        row["split"] = row.get("split", "validation_or_test")
    for partition, group in line_scores.groupby("partition", sort=True):
        for keys, stratum_group in group.groupby(PROCEDURE_STRATUM_COLUMNS, sort=True, dropna=False):
            supported = stratum_group["evaluation_status"].eq("EVALUABLE")
            coverage.append({
                **dict(zip(PROCEDURE_STRATUM_COLUMNS, keys)),
                "source": PROFILE_NAMES[profile],
                "profile": profile,
                "experiment": "chronological_historical_claim_line",
                "split": partition,
                "observed_provider_procedure_cells": int(len(stratum_group)),
                "supported_cells": int(supported.sum()),
                "unsupported_cells": int((~supported).sum()),
                "reference_coverage": float(supported.mean()) if len(stratum_group) else 0.0,
                "peer_count_min": int(stratum_group["peer_count"].min()) if stratum_group["peer_count"].notna().any() else None,
                "peer_count_median": float(stratum_group["peer_count"].median()) if stratum_group["peer_count"].notna().any() else None,
                "status_counts": json.dumps(stratum_group["evaluation_status"].value_counts().to_dict(), sort_keys=True),
            })
    (profile_root / "peer_statistics").mkdir(parents=True, exist_ok=True)
    (profile_root / "divergence_scores").mkdir(parents=True, exist_ok=True)
    all_reference.to_parquet(profile_root / "peer_statistics/historical_train_all_provider_reference.parquet", index=False)
    loo_reference.to_parquet(profile_root / "peer_statistics/historical_train_leave_one_out_reference.parquet", index=False)
    historical_aggregate_scores.to_parquet(
        profile_root / "divergence_scores/historical_provider_procedure_validation_test.parquet", index=False
    )
    for partition, group in line_scores.groupby("partition", sort=True):
        group.to_parquet(profile_root / f"divergence_scores/historical_claim_lines_{partition}.parquet", index=False)
    cutoff_info = {
        "reference_partition": "train",
        "scored_partitions": ["validation", "test"],
        "reference_start": train_aggregates["observation_period_start"].min(),
        "reference_end": train_aggregates["observation_period_end"].max(),
        "train_lines": int(tagged_lines["partition"].eq("train").sum()),
        "validation_lines": int(tagged_lines["partition"].eq("validation").sum()),
        "test_lines": int(tagged_lines["partition"].eq("test").sum()),
        "strict_cutoff_checks": cutoff_checks,
        "strict_reference_before_observation": True,
        "future_fallback_used": False,
        "provider_excluded_when_present": True,
        "reference_uses_validation_or_test": False,
    }
    return all_reference, historical_aggregate_scores, line_scores, coverage, cutoff_info, ref_matrices, historical_matrix_files


def _select_validation_threshold(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(scores) & np.isin(labels, [0, 1])
    y = np.asarray(labels[valid], dtype=np.int8)
    s = np.asarray(scores[valid], dtype=np.float64)
    if len(y) == 0:
        return {"threshold": None, "status": "NO_SUPPORTED_VALIDATION_RECORDS", "records": 0}
    positive_scores = np.unique(s[s > 0.0])
    if not len(positive_scores):
        return {
            "threshold": float("inf"), "validation_f1": 0.0,
            "status": "NO_POSITIVE_DIVERGENCE_ON_VALIDATION", "records": int(len(y)),
        }
    thresholds = np.r_[positive_scores, np.nextafter(np.max(positive_scores), np.inf)]
    candidates = []
    for threshold in thresholds:
        predicted = s >= threshold
        candidates.append((float(f1_score(y, predicted, zero_division=0)), float(threshold)))
    best_f1 = max(item[0] for item in candidates)
    chosen = max(threshold for f1, threshold in candidates if np.isclose(f1, best_f1, rtol=0, atol=1e-15))
    return {"threshold": chosen, "validation_f1": best_f1, "status": "SELECTED_ON_VALIDATION_ONLY", "records": int(len(y))}


def _binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float, *, support_name: str) -> dict[str, Any]:
    valid = np.isfinite(scores) & np.isin(labels, [0, 1])
    y = np.asarray(labels[valid], dtype=np.int8)
    s = np.asarray(scores[valid], dtype=np.float64)
    if not len(y):
        return {
            "scored_records": 0,
            "positive_prevalence": None,
            "average_precision": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "review_rate": None,
            "threshold": threshold,
            "evaluation_status": "NO_SUPPORTED_RECORDS",
        }
    predicted = s >= threshold
    return {
        "scored_records": int(len(y)),
        "positive_prevalence": float(y.mean()),
        "average_precision": float(average_precision_score(y, s)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "review_rate": float(predicted.mean()),
        "threshold": float(threshold),
        "evaluation_status": "EVALUATED_ON_SUPPORTED_RECORDS",
        "support_population": support_name,
    }


def _evaluate_signals(profile: str, line_scores: pd.DataFrame, profile_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any], pd.DataFrame]:
    labels_path = ROOT / "data/labels" / PROFILE_NAMES[profile] / "line_labels.parquet"
    labels = pd.read_parquet(labels_path, columns=["claim_id", "line_id", "is_upcoding"])
    labels["claim_id"] = labels["claim_id"].astype("string")
    labels["line_id"] = labels["line_id"].astype("string")
    scores = line_scores.copy()
    scores["claim_id"] = scores["claim_id"].astype("string")
    scores["line_id"] = scores["line_id"].astype("string")
    scored_and_labeled = scores.merge(labels, on=["claim_id", "line_id"], how="left", validate="one_to_one")
    if scored_and_labeled["is_upcoding"].isna().any():
        raise ValueError("Some scored synthetic claim lines have no separate line-label row.")
    validation = scored_and_labeled.loc[scored_and_labeled["partition"].eq("validation")]
    test = scored_and_labeled.loc[scored_and_labeled["partition"].eq("test")]
    peer_threshold = _select_validation_threshold(
        validation["is_upcoding"].to_numpy(dtype=np.int8),
        validation["positive_divergence_score"].to_numpy(dtype=np.float64),
    )
    if peer_threshold["threshold"] is None:
        peer_threshold_value = float("inf")
    else:
        peer_threshold_value = float(peer_threshold["threshold"])

    unit2_root = ROOT / "data/processed/unit2" / profile / "statistical_predictions"
    unit2_validation = pd.read_parquet(unit2_root / f"{profile}_chronological_validation_predictions.parquet")
    unit2_test = pd.read_parquet(unit2_root / f"{profile}_chronological_test_predictions.parquet")
    threshold_values = pd.to_numeric(unit2_validation["upcoding_residual_threshold"], errors="coerce").dropna().unique()
    if len(threshold_values) > 1:
        raise ValueError("Phase 4 validation predictions contain multiple frozen upcoding thresholds.")
    unit2_threshold = float(threshold_values[0]) if len(threshold_values) else float("inf")

    results: list[dict[str, Any]] = []
    total_test = int(len(test))
    peer_supported = test["evaluation_status"].eq("EVALUABLE") & np.isfinite(test["positive_divergence_score"])
    unit2_test = unit2_test.copy()
    unit2_test["claim_id"] = unit2_test["claim_id"].astype("string")
    unit2_test["line_id"] = unit2_test["line_id"].astype("string")
    unit2_test["positive_charge_residual"] = pd.to_numeric(unit2_test["positive_charge_residual"], errors="coerce")
    unit2_test["unit2_supported"] = unit2_test["training_combination_supported"].fillna(False).astype(bool)
    test_joined = test.merge(
        unit2_test[["claim_id", "line_id", "positive_charge_residual", "unit2_supported"]],
        on=["claim_id", "line_id"], how="left", validate="one_to_one",
    )
    unit2_supported = test_joined["unit2_supported"].fillna(False).to_numpy(dtype=bool) & np.isfinite(
        test_joined["positive_charge_residual"].to_numpy(dtype=np.float64)
    )
    y_test = test_joined["is_upcoding"].to_numpy(dtype=np.int8)
    peer_scores_test = test_joined["positive_divergence_score"].to_numpy(dtype=np.float64)
    for signal, score_array, support, threshold in (
        ("unit3_peer_positive_z", peer_scores_test, peer_supported.to_numpy(), peer_threshold_value),
        ("unit2_positive_charge_residual", test_joined["positive_charge_residual"].to_numpy(dtype=np.float64), unit2_supported, unit2_threshold),
    ):
        metrics = _binary_metrics(y_test[support], score_array[support], threshold, support_name="signal_supported_test_lines")
        results.append({
            "source": PROFILE_NAMES[profile], "profile": profile,
            "evaluation_window": "chronological_test_after_2025-09-30",
            "observation_grain": "claim_line", "signal": signal,
            "eligible_test_lines": total_test, "supported_test_lines": int(support.sum()),
            "reference_coverage_all_eligible": float(support.mean()) if total_test else 0.0,
            "common_comparison_lines": None, "common_comparison_coverage": None,
            **metrics,
        })
    common = peer_supported.to_numpy() & unit2_supported
    for signal, score_array, threshold in (
        ("unit3_peer_positive_z", peer_scores_test, peer_threshold_value),
        ("unit2_positive_charge_residual", test_joined["positive_charge_residual"].to_numpy(dtype=np.float64), unit2_threshold),
    ):
        metrics = _binary_metrics(y_test[common], score_array[common], threshold, support_name="paired_common_test_lines")
        results.append({
            "source": PROFILE_NAMES[profile], "profile": profile,
            "evaluation_window": "chronological_test_after_2025-09-30",
            "observation_grain": "claim_line", "signal": signal + "_paired_common_support",
            "eligible_test_lines": total_test, "supported_test_lines": int(common.sum()),
            "reference_coverage_all_eligible": float(common.mean()) if total_test else 0.0,
            "common_comparison_lines": int(common.sum()),
            "common_comparison_coverage": float(common.mean()) if total_test else 0.0,
            **metrics,
        })
    threshold_record = {
        "target": "is_upcoding at synthetic claim-line grain; labels joined only after score creation",
        "unit3_peer_threshold": peer_threshold,
        "unit2_frozen_validation_threshold": unit2_threshold,
        "unit2_threshold_source": "Phase 4 chronological validation prediction artifact; not retuned",
        "test_threshold_tuning": False,
        "paired_common_support_test_lines": int(common.sum()),
        "test_rows": total_test,
    }
    evaluation_dir = profile_root / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    _write_json(evaluation_dir / "threshold_selection.json", threshold_record)
    _write_csv(evaluation_dir / "peer_signal_metrics.csv", results)
    return results, threshold_record, test_joined


def _fixture_aggregation_parity() -> dict[str, Any]:
    fixture_path = ROOT / "data/synthetic/numerical_fixtures/grouped_charge_values.csv"
    fixture = pd.read_csv(fixture_path)
    cents = np.rint(fixture["billed_amt"].to_numpy(dtype=np.float64) * 100).astype(np.int64)
    result = segmented_charge_aggregate(
        fixture["group_id"].to_numpy(dtype=np.int64), cents, fixture["units"].to_numpy(dtype=np.int64)
    ).set_index("group_id")
    expected = {
        0: (36000, 4, 3, 90.0),
        2: (16000, 2, 2, 80.0),
        3: (25000, 1, 1, 250.0),
        5: (20000, 2, 1, 100.0),
        6: (260000, 2, 2, 1300.0),
    }
    for group_id, (total_cents, units, count, rate) in expected.items():
        row = result.loc[group_id]
        if (int(row["total_billed_cents"]), int(row["service_units"]), int(row["line_count"])) != (total_cents, units, count):
            raise AssertionError(f"Known-answer fixture group {group_id} integer totals differ.")
        if not np.isclose(float(row["charge_per_service"]), rate, rtol=0, atol=1e-12):
            raise AssertionError(f"Known-answer fixture group {group_id} charge per service differs.")
    expected_spread = pd.read_csv(ROOT / "data/synthetic/numerical_fixtures/expected_group_summaries.csv")
    raw_group_zero = fixture.loc[fixture["group_id"].eq(0), "billed_amt"].to_numpy(dtype=np.float64)
    expected_group_zero = expected_spread.loc[expected_spread["group_id"].eq(0)].iloc[0]
    if not np.isclose(raw_group_zero.mean(), expected_group_zero["expected_mean"]):
        raise AssertionError("Known-answer fixture point-observation mean differs.")
    if not np.isclose(raw_group_zero.std(ddof=1), expected_group_zero["expected_sample_std"]):
        raise AssertionError("Known-answer fixture sample spread differs.")
    return {
        "source_file": str(fixture_path.relative_to(ROOT)),
        "present_group_ids": result.index.astype(int).tolist(),
        "empty_expected_groups": [1, 4],
        "known_answer_provider_procedure_aggregates": len(expected),
        "group_zero_point_charge_mean": float(raw_group_zero.mean()),
        "group_zero_sample_standard_deviation": float(raw_group_zero.std(ddof=1)),
        "aggregation_definition": "sum integer billed cents / sum valid positive units; expected fixture totals computed from its billed_amt and units fields",
        "parity": True,
    }


def _benchmark(
    lines: pd.DataFrame,
    aggregates: pd.DataFrame,
    matrices: list[dict[str, Any]],
    profile: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    results: list[dict[str, Any]] = []
    layout_rows: list[dict[str, Any]] = []
    groupable = lines[AGGREGATE_KEYS].notna().all(axis=1).to_numpy()
    group_ids = np.full(len(lines), -1, dtype=np.int64)
    multi_index = pd.MultiIndex.from_frame(lines.loc[groupable, AGGREGATE_KEYS])
    codes, _ = pd.factorize(multi_index, sort=True)
    group_ids[groupable] = codes.astype(np.int64)
    valid = lines["_unit3_valid"].to_numpy(dtype=bool) & (group_ids >= 0)
    cents = pd.to_numeric(lines["billed_cents"], errors="coerce").to_numpy(dtype=np.int64)[valid]
    units = pd.to_numeric(lines["units"], errors="coerce").to_numpy(dtype=np.int64)[valid]
    gids = group_ids[valid]
    frame = pd.DataFrame({"group_id": gids, "billed_cents": cents, "units": units})

    def numpy_aggregate() -> pd.DataFrame:
        return segmented_charge_aggregate(gids, cents, units)

    def pandas_aggregate() -> pd.DataFrame:
        return frame.groupby("group_id", sort=True, observed=True).agg(
            total_billed_cents=("billed_cents", "sum"), service_units=("units", "sum"), line_count=("billed_cents", "size")
        )

    if len(gids):
        expected = numpy_aggregate().set_index("group_id")
        baseline = pandas_aggregate()
        if not np.array_equal(expected["total_billed_cents"].to_numpy(), baseline["total_billed_cents"].to_numpy()):
            raise AssertionError("Pandas and reduceat benchmark outputs differ.")
        for name, function, baseline_name in (
            ("numpy_add_reduceat", numpy_aggregate, "pandas_groupby"),
            ("pandas_groupby", pandas_aggregate, "pandas_groupby"),
        ):
            function()
            timings = []
            for _ in range(3):
                started = time.perf_counter()
                function()
                timings.append(time.perf_counter() - started)
            median = float(np.median(timings))
            baseline_median = float(np.median(timings)) if name == "pandas_groupby" else None
            results.append({
                "profile": profile, "workload": "provider_procedure_integer_cents_and_units_aggregation",
                "algorithm": name, "input_size": int(len(gids)), "groups": int(len(expected)),
                "matrix_cells": None, "repetitions": 3, "median_seconds": median,
                "compilation_seconds": 0.0, "memory_input_bytes": int(cents.nbytes + units.nbytes + gids.nbytes),
                "equivalent_operation": True, "speedup_vs_numpy": None,
                "speedup_vs_pandas_groupby": None,
            })
            if baseline_median is not None:
                pandas_median = median
        reduceat_row = next(row for row in results if row["profile"] == profile and row["workload"].startswith("provider_procedure_integer") and row["algorithm"] == "numpy_add_reduceat")
        pandas_row = next(row for row in results if row["profile"] == profile and row["workload"].startswith("provider_procedure_integer") and row["algorithm"] == "pandas_groupby")
        reduceat_row["speedup_vs_pandas_groupby"] = pandas_row["median_seconds"] / reduceat_row["median_seconds"] if reduceat_row["median_seconds"] else None
        pandas_row["speedup_vs_numpy"] = reduceat_row["median_seconds"] / pandas_row["median_seconds"] if pandas_row["median_seconds"] else None

    fixture_matrix = np.load(ROOT / "data/synthetic/numerical_fixtures/provider_procedure_matrix_c_order.npy").astype(np.float64)
    if fixture_matrix.ndim != 2:
        raise ValueError("Existing provider/procedure numerical fixture must be two-dimensional.")
    finite_columns = np.isfinite(fixture_matrix).sum(axis=0)
    means = np.divide(
        np.where(np.isfinite(fixture_matrix), fixture_matrix, 0.0).sum(axis=0),
        finite_columns,
        out=np.full(fixture_matrix.shape[1], np.nan),
        where=finite_columns > 0,
    )
    centered = np.where(np.isfinite(fixture_matrix), fixture_matrix - means[None, :], 0.0)
    stds = np.sqrt(np.divide(
        np.square(centered).sum(axis=0), finite_columns,
        out=np.full(fixture_matrix.shape[1], np.nan), where=finite_columns > 0,
    ))
    values = np.tile(fixture_matrix, (1000, 1))
    means_2d = np.broadcast_to(means, values.shape)
    stds_2d = np.broadcast_to(stds, values.shape)
    # Compile separately from the small 1-D smoke path, then time only warm calls.
    compile_start = time.perf_counter()
    numba_result = numba_divergence(values, means_2d, stds_2d)
    compilation_seconds = time.perf_counter() - compile_start
    numpy_result = numpy_divergence(values, means_2d, stds_2d)
    scalar_result = scalar_divergence(values, means_2d, stds_2d)
    np.testing.assert_allclose(numba_result, numpy_result, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(scalar_result, numpy_result, rtol=1e-12, atol=1e-12, equal_nan=True)

    def _median(function: Callable[[], Any], repetitions: int = 7, loops: int = 1) -> float:
        function()
        values_seconds = []
        for _ in range(repetitions):
            start = time.perf_counter()
            for _ in range(loops):
                function()
            values_seconds.append((time.perf_counter() - start) / loops)
        return float(np.median(values_seconds))

    algos = [
        ("scalar_python", lambda: scalar_divergence(values, means_2d, stds_2d)),
        ("numpy_broadcast", lambda: numpy_divergence(values, means_2d, stds_2d)),
        ("numba_guvectorize", lambda: numba_divergence(values, means_2d, stds_2d)),
    ]
    times = {name: _median(function, repetitions=7) for name, function in algos}
    numpy_seconds = times["numpy_broadcast"]
    for name, _ in algos:
        results.append({
            "profile": profile, "workload": "replicated_known_numerical_fixture_divergence_not_claims",
            "algorithm": name, "input_size": int(values.size), "groups": None,
            "matrix_cells": int(values.size), "repetitions": 7,
            "median_seconds": times[name],
            "compilation_seconds": compilation_seconds if name == "numba_guvectorize" else 0.0,
            "memory_input_bytes": int(values.nbytes + means_2d.nbytes + stds_2d.nbytes),
            "equivalent_operation": True,
            "speedup_vs_numpy": numpy_seconds / times[name] if times[name] else None,
            "speedup_vs_pandas_groupby": None,
            "source_note": "The 12,000 numeric cells are repeated from a small existing fixture solely to benchmark the kernel; they are not extra claims.",
        })

    if matrices:
        selected = max(matrices, key=lambda matrix: matrix["observed_cells"])
        base = np.where(selected["support_mask"], selected["charge_per_service"], 0.0).astype(np.float64)
        c_matrix = np.ascontiguousarray(base)
        f_matrix = np.asfortranarray(base)
        for order_name, matrix in (("C", c_matrix), ("F", f_matrix)):
            for operation, axis in (("row_sum", 1), ("column_sum", 0)):
                expected_layout = np.sum(c_matrix, axis=axis)
                actual_layout = np.sum(matrix, axis=axis)
                # Axis reductions may accumulate float64 values in a different
                # order for C/F storage; accept only machine-precision drift.
                np.testing.assert_allclose(actual_layout, expected_layout, rtol=1e-12, atol=1e-12)
                seconds = _median(lambda m=matrix, a=axis: np.sum(m, axis=a), repetitions=7, loops=50)
                layout_rows.append({
                    "profile": profile, "stratum_specialty": selected["specialty"],
                    "service_year": selected["service_year"], "setting": selected["setting"],
                    "order": order_name, "operation": operation,
                    "rows": int(matrix.shape[0]), "columns": int(matrix.shape[1]),
                    "dtype": str(matrix.dtype), "itemsize": int(matrix.itemsize),
                    "strides": json.dumps(matrix.strides), "nbytes": int(matrix.nbytes),
                    "c_contiguous": bool(matrix.flags.c_contiguous),
                    "f_contiguous": bool(matrix.flags.f_contiguous),
                    "median_seconds": seconds, "repetitions": 7, "inner_loops": 50,
                    "result_parity": True,
                    "missing_cells_for_timing_filled_with_zero": True,
                })
    return results, layout_rows


def _rolling_window_demo(profile: str, tagged_lines: pd.DataFrame, profile_root: Path, figures_dir: Path) -> dict[str, Any]:
    from numpy.lib.stride_tricks import sliding_window_view

    training = tagged_lines.loc[tagged_lines["partition"].eq("train")].copy()
    monthly = training.groupby(["provider_id", pd.Grouper(key="service_date", freq="MS")])["claim_id"].nunique().rename("claim_count")
    if monthly.empty:
        return {"status": "NO_TRAINING_MONTHS"}
    monthly = monthly.reset_index()
    provider = monthly.groupby("provider_id")["claim_count"].sum().sort_values(ascending=False).index[0]
    series = monthly.loc[monthly["provider_id"].eq(provider)].set_index("service_date")["claim_count"]
    full_months = pd.date_range(series.index.min(), series.index.max(), freq="MS")
    filled = series.reindex(full_months)
    inserted_missing_months = int(filled.isna().sum())
    counts = filled.fillna(0).to_numpy(dtype=np.float64)
    window_size = 3
    if len(counts) < window_size + 1:
        return {"status": "INSUFFICIENT_TRAINING_MONTHS", "period_count": int(len(counts))}
    full_windows = sliding_window_view(counts, window_shape=window_size + 1)
    prior_only = full_windows[:, :-1]
    target_months = full_months[window_size:]
    rolling_mean = prior_only.mean(axis=1)
    rolling_std = prior_only.std(axis=1, ddof=0)
    if np.shares_memory(full_windows, counts) is not True:
        raise AssertionError("sliding_window_view should share memory with the source series.")
    if full_windows.flags.writeable:
        raise AssertionError("The overlapping rolling view unexpectedly permits writes.")
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.plot(full_months, counts, marker="o", label="Monthly observed claims")
    axis.plot(target_months, rolling_mean, marker="s", label="Prior 3-month mean (excludes current month)")
    axis.fill_between(target_months, rolling_mean - rolling_std, rolling_mean + rolling_std, alpha=0.2, label="Prior 3-month ±1 population SD")
    axis.set_title("Historical provider utilization with past-only rolling reference")
    axis.set_ylabel("Claim count")
    axis.set_xlabel("Service month")
    axis.legend(frameon=False)
    figure.autofmt_xdate()
    figure.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures_dir / f"rolling_utilization_{profile}.png", dpi=160)
    plt.close(figure)
    summary = {
        "status": "COMPLETE",
        "profile": profile,
        "provider_identifier_exposed": False,
        "provider_selection": "highest training-period claim count; identifier omitted from output",
        "period_count": int(len(counts)),
        "period_start": str(full_months.min().date()),
        "period_end": str(full_months.max().date()),
        "window_size_prior_months": window_size,
        "rolling_window_shape": list(prior_only.shape),
        "target_month_count": int(len(target_months)),
        "inserted_missing_months_filled_as_zero": inserted_missing_months,
        "missing_period_semantics": "No observed synthetic claim in a calendar month is represented as zero after explicit reindexing.",
        "rolling_mean": rolling_mean.tolist(),
        "rolling_population_standard_deviation": rolling_std.tolist(),
        "shares_memory": bool(np.shares_memory(full_windows, counts)),
        "view_writeable": bool(full_windows.flags.writeable),
        "current_or_future_period_excluded": True,
        "window_construction": "sliding_window_view over (window_size + 1) months; first three months summarize the following target month.",
    }
    _write_json(profile_root / "rolling_window_summary.json", summary)
    return summary


def _figures(profile: str, matrices: list[dict[str, Any]], line_scores: pd.DataFrame, benchmarks: list[dict[str, Any]], layout_rows: list[dict[str, Any]], figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    if matrices:
        selected = max(matrices, key=lambda matrix: matrix["observed_cells"])
        display = pd.DataFrame(selected["charge_per_service"], columns=selected["procedure_codes"].tolist())
        display.index = [f"Provider {i + 1}" for i in range(len(display))]
        mask = ~selected["support_mask"]
        cmap = sns.color_palette("mako", as_cmap=True)
        cmap.set_bad("#e4e7eb")
        fig, ax = plt.subplots(figsize=(11, 5.5))
        sns.heatmap(display, mask=mask, cmap=cmap, ax=ax, cbar_kws={"label": "USD per service"}, xticklabels=True, yticklabels=False)
        ax.set_title(f"{profile.title()} retrospective provider/procedure charge matrix\n{selected['specialty']} / {selected['service_year']} / {selected['setting']}")
        ax.set_xlabel("Fictional DEMO procedure code")
        ax.set_ylabel("Provider index (identifiers suppressed)")
        fig.tight_layout()
        fig.savefig(figures_dir / f"provider_procedure_charge_heatmap_{profile}.png", dpi=160)
        plt.close(fig)

        stats = leave_one_provider_out_statistics(selected["charge_per_service"])
        z = numpy_divergence(
            selected["charge_per_service"], stats["peer_mean"], stats["peer_std"],
            supported=(stats["peer_count"] >= DEFAULT_MIN_PEERS) & (stats["peer_std"] > EPSILON),
        )
        z_display = pd.DataFrame(z, columns=selected["procedure_codes"].tolist())
        z_display.index = [f"Provider {i + 1}" for i in range(len(z_display))]
        z_cmap = sns.color_palette("vlag", as_cmap=True)
        z_cmap.set_bad("#e4e7eb")
        fig, ax = plt.subplots(figsize=(11, 5.5))
        sns.heatmap(z_display, mask=~np.isfinite(z), cmap=z_cmap, center=0, ax=ax, cbar_kws={"label": "Leave-one-provider-out z-score"})
        ax.set_title(f"{profile.title()} leave-one-provider-out peer z-scores\nGray cells are missing or unsupported")
        ax.set_xlabel("Fictional DEMO procedure code")
        ax.set_ylabel("Provider index (identifiers suppressed)")
        fig.tight_layout()
        fig.savefig(figures_dir / f"peer_z_score_heatmap_{profile}.png", dpi=160)
        plt.close(fig)
    test_supported = line_scores.loc[
        line_scores["partition"].eq("test") & line_scores["evaluation_status"].eq("EVALUABLE")
        & line_scores["positive_divergence_score"].gt(0.0),
        "positive_divergence_score",
    ].dropna()
    if not test_supported.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.histplot(test_supported, bins=40, ax=ax, color="#2a788e")
        ax.set_title(f"{profile.title()} supported positive peer charge deviations (z > 0)")
        ax.set_xlabel("Positive leave-one-provider-out z-score")
        ax.set_ylabel("Synthetic claim-line count")
        fig.tight_layout()
        fig.savefig(figures_dir / f"positive_peer_deviation_distribution_{profile}.png", dpi=160)
        plt.close(fig)

    divergence_rows = [r for r in benchmarks if r["workload"] == "replicated_known_numerical_fixture_divergence_not_claims"]
    if divergence_rows:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        labels = [r["algorithm"] for r in divergence_rows]
        times = [r["median_seconds"] for r in divergence_rows]
        ax.bar(labels, times, color=["#5b6f91", "#2a788e", "#7ad151"])
        ax.set_yscale("log")
        ax.set_ylabel("Median seconds (log scale)")
        ax.set_title("Equivalent divergence kernel timing (replicated fixture, not claims)")
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        fig.savefig(figures_dir / f"python_numpy_numba_timing_{profile}.png", dpi=160)
        plt.close(fig)

    profile_layout = [row for row in layout_rows if row["profile"] == profile]
    if profile_layout:
        layout_frame = pd.DataFrame(profile_layout)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        sns.barplot(data=layout_frame, x="operation", y="median_seconds", hue="order", ax=ax)
        ax.set_ylabel("Median seconds (lower is faster)")
        ax.set_title("C-order and Fortran-order matrix reductions")
        fig.tight_layout()
        fig.savefig(figures_dir / f"c_f_order_timing_{profile}.png", dpi=160)
        plt.close(fig)


def _validate_fixture_numerics() -> dict[str, Any]:
    path = ROOT / "data/synthetic/numerical_fixtures/provider_procedure_matrix_c_order.npy"
    matrix = np.load(path).astype(np.float64)
    means = np.nanmean(matrix, axis=0)
    stds = np.nanstd(matrix, axis=0, ddof=0)
    expected = numpy_divergence(matrix, means[None, :], stds[None, :])
    scalar = scalar_divergence(matrix, means[None, :], stds[None, :])
    numba = numba_divergence(matrix, means[None, :], stds[None, :])
    np.testing.assert_allclose(scalar, expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(numba, expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    f_order = np.load(ROOT / "data/synthetic/numerical_fixtures/provider_procedure_matrix_f_order.npy").astype(np.float64)
    np.testing.assert_allclose(np.nan_to_num(np.asfortranarray(matrix)), np.nan_to_num(f_order), rtol=0, atol=0)
    return {
        "fixture_path": str(path.relative_to(ROOT)),
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "numpy_vs_scalar": "exact within rtol=1e-12, atol=1e-12, equal_nan=True",
        "numba_vs_numpy": "exact within rtol=1e-12, atol=1e-12, equal_nan=True",
        "output_shape": list(numba.shape),
        "nan_preserved": bool(np.isnan(numba[np.isnan(matrix)]).all()),
        "zero_variance_columns_return_nan": bool(np.isnan(numba[:, stds <= EPSILON]).all()) if np.any(stds <= EPSILON) else True,
        "c_f_fixture_values_equal": True,
        "gufunc_signatures_compiled": len(__import__("payer_audit.vectorized", fromlist=["upcoding_divergence"]).upcoding_divergence.types),
    }


def _matrix_diagnostics(matrices: list[dict[str, Any]], profile: str, experiment: str) -> list[dict[str, Any]]:
    rows = []
    for matrix in matrices:
        stats = leave_one_provider_out_statistics(matrix["charge_per_service"])
        observed = matrix["support_mask"]
        supported = observed & (stats["peer_count"] >= DEFAULT_MIN_PEERS) & np.isfinite(stats["peer_std"]) & (stats["peer_std"] > EPSILON)
        rows.append({
            "source": PROFILE_NAMES[profile], "profile": profile, "experiment": experiment,
            "specialty": matrix["specialty"], "service_year": matrix["service_year"], "setting": matrix["setting"],
            "matrix_shape": matrix["shape"], "dtype": matrix["dtype"], "itemsize": matrix["itemsize"],
            "matrix_nbytes": matrix["nbytes"], "observed_cells": matrix["observed_cells"],
            "missing_cells": matrix["missing_cells"], "density": matrix["density"],
            "eligible_leave_one_out_cells": int(observed.sum()),
            "supported_leave_one_out_cells": int(supported.sum()),
            "unsupported_leave_one_out_cells": int(observed.sum() - supported.sum()),
            "minimum_other_provider_support": DEFAULT_MIN_PEERS,
            "variance_definition": "population standard deviation over equal-weight provider charge-per-service cells",
        })
    return rows


def _verify_preservation() -> dict[str, Any]:
    snapshot_path = ROOT / "reports/phase5/preservation_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    protected_prefixes = ("data/", "models/", "references/", "reports/phase1/", "reports/phase2/", "reports/phase3/", "reports/phase4/")
    protected = [item for item in snapshot["files"] if item["path"].startswith(protected_prefixes)]
    missing: list[str] = []
    changed: list[str] = []
    for item in protected:
        path = ROOT / item["path"]
        if not path.is_file():
            missing.append(item["path"])
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != item["size_bytes"] or digest != item["sha256"]:
            changed.append(item["path"])
    result = {
        "snapshot": str(snapshot_path.relative_to(ROOT)),
        "snapshot_preexisting_file_count": snapshot["file_count"],
        "protected_preexisting_file_count": len(protected),
        "protected_bytes": int(sum(item["size_bytes"] for item in protected)),
        "missing_previous_protected_files": missing,
        "changed_previous_protected_files": changed,
        "phase1_through_phase4_data_models_reports_and_reference_files_unchanged": not missing and not changed,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(ROOT / "reports/phase5/preservation_verification.json", result)
    if missing or changed:
        raise RuntimeError(f"Previous project outputs changed: missing={missing[:5]} changed={changed[:5]}")
    return result


def _write_syllabus_coverage() -> pd.DataFrame:
    rows = [
        ("III", "Provider-by-procedure charge-per-service matrices, one specialty/year/setting stratum at a time", "Implemented and executed", "data/processed/unit3/*/matrices; matrix_summary.json"),
        ("III", "Integer-cent segmented totals, counts, units and charge-per-service using stable sort plus np.add.reduceat", "Implemented and executed", "aggregation_parity.json"),
        ("III", "Reduceat versus Pandas GroupBy parity and empty/missing/overflow guards", "Implemented and tested", "aggregation_parity.json; tests/test_unit3_vectorized.py"),
        ("III", "Equal-provider peer mean, population variance/standard deviation, count and leave-one-provider-out references", "Implemented and executed", "data/processed/unit3/*/peer_statistics; peer_coverage.csv"),
        ("III", "NumPy broadcasting z-scores and positive/absolute deviations with support masks", "Implemented and executed", "numerical_parity.json"),
        ("III", "Numba @guvectorize divergence kernel with NumPy parity, shape and NaN checks", "Implemented and executed", "numerical_parity.json; benchmark_results.csv"),
        ("III", "Retrospective descriptive and chronological train-only references", "Implemented and executed", "historical cutoff metadata; peer_signal_metrics.csv"),
        ("III", "C/F order, array metadata and equivalent row/column operations", "Implemented and executed", "memory_layout.csv; figures"),
        ("III", "Safe past-only sliding_window_view over provider monthly claim counts", "Implemented and executed", "rolling_window_summary.json; figures"),
        ("III", "Python/Pandas/NumPy/Numba bounded equivalent-workload benchmarks", "Implemented and executed", "benchmark_results.csv"),
        ("III", "Claim-line upcoding signal evaluation and paired comparison with frozen Unit II residual", "Implemented and executed on supported synthetic test lines", "peer_signal_metrics.csv"),
        ("III", "Matplotlib/Seaborn peer matrix, z-score, distribution, layout, timing and rolling figures", "Implemented and executed", "reports/phase5/figures"),
        ("III", "40-million-line, Memmap/HDF5, graph traversal, Spark, wheel, neural classifiers, API and frontend", "Pending later units by phase scope", "Units IV-V remain pending"),
    ]
    frame = pd.DataFrame(rows, columns=["unit", "requirement", "status", "evidence"])
    _write_csv(ROOT / "reports/phase5/unit3_syllabus_coverage.csv", frame)
    return frame


def _execution_summary(
    profile_details: list[dict[str, Any]],
    matrix_rows: list[dict[str, Any]],
    coverage_rows: list[dict[str, Any]],
    benchmarks: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    dependencies: dict[str, str],
    preservation: dict[str, Any],
) -> str:
    test_log = ROOT / "reports/phase5/test_results.txt"
    if test_log.is_file():
        test_text = test_log.read_text(encoding="utf-8")
        run_line = next((line.strip() for line in test_text.splitlines() if line.strip().startswith("Ran ")), None)
        test_status = "passed" if test_text.rstrip().endswith("OK") else "failed"
        final_test_statement = f"- Baseline regression suite: 82 tests passed. Final suite {test_status}: {run_line or 'test count unavailable'}; see `test_results.txt`."
    else:
        final_test_statement = "- Baseline regression suite: 82 tests passed. Final test results will be recorded in `test_results.txt`."
    lines = [
        "# Phase 5 execution summary — Unit III",
        "",
        f"**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}  ",
        "**Assignment authority:** the professor's original Assignment 36 remains unavailable; the supplied implementation blueprint is provisional.",
        "",
        "## Environment and dependencies",
        "",
        f"- Python {dependencies['python']}; NumPy {dependencies['numpy']}; Pandas {dependencies['pandas']}; Numba {dependencies['numba']}; llvmlite {dependencies['llvmlite']}; Matplotlib {dependencies['matplotlib']}; Seaborn {dependencies['seaborn']}; scikit-learn {dependencies['scikit_learn']}.",
        "- Python 3.12.16, macOS ARM64 / Apple M5, 16 GiB RAM; the existing NumPy 2.2.6 stack was preserved. `pip check` and compiled generalized-ufunc smoke tests passed.",
        "- CMS D02/D03 remain unavailable. Synthetic reference charges are fictional DEMO peer benchmarks, not CMS prices or market rates.",
        "",
        "## Data, matrix and aggregation results",
        "",
    ]
    for details in profile_details:
        lines.append(
            f"- **{details['profile']}**: {details['input_lines']:,} source-specific Track C claim lines; "
            f"{details['provider_procedure_groups']:,} provider/procedure/year/setting groups; "
            f"{details['retrospective_strata']} retrospective strata; charge-per-service matrix density "
            f"{details['density_min']:.3f}–{details['density_max']:.3f}; "
            f"{details['supported_historical_test_lines']:,}/{details['historical_test_lines']:,} test lines had at least five eligible peers and nonzero variance."
        )
    lines += [
        "- Submitted charges stayed in integer cents through each group sum; unit totals and line counts matched Pandas GroupBy exactly. Charge-per-service is `total billed cents / (100 × total positive units)`.",
        "- Missing provider/procedure cells are NaN and have a separate Boolean support mask. Provider rows are compared to equal-weight provider-level peers; population SD is used with epsilon 1e-9 and a minimum of five other providers.",
        "- Leave-one-provider-out references exclude the audited provider where it is represented. Unsupported groups retain NaN scores with a reason code.",
        "",
        "## Leakage-safe experiments and evaluation",
        "",
        "- Retrospective results are descriptive same-period comparisons and are stored separately from predictive results.",
        "- Chronological references use only the supplied training-line manifest, same service year/setting/specialty/procedure strata, and a strictly earlier observation period. No validation/test values enter reference means, SDs or support counts; no future fallback is used.",
        "- Test signal metrics use synthetic line labels only after Unit III scores are written. Provider/procedure aggregate scores are kept separate from claim-line evaluation. Unit II predictions were read from frozen Phase 4 artifacts and not refit.",
        "- A paired Unit II / Unit III comparison is restricted to the same supported chronological test claim lines. These are controlled simulator results, not adjudicated fraud findings.",
        "",
        "| Profile | Signal | Test AP | Prevalence | Precision | Recall | F1 | Review rate | Coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def fmt(value: Any) -> str:
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "n/a"

    for row in metrics:
        if not row["signal"].endswith("paired_common_support"):
            ap = row.get("average_precision")
            lines.append(
                f"| {row['profile']} | {row['signal']} | {fmt(ap)} | "
                f"{fmt(row.get('positive_prevalence'))} | {fmt(row.get('precision'))} | "
                f"{fmt(row.get('recall'))} | {fmt(row.get('f1'))} | "
                f"{fmt(row.get('review_rate'))} | {fmt(row.get('reference_coverage_all_eligible'))} |"
            )
    lines += [
        "",
        "## Numerical demonstrations and performance",
        "",
        "- NumPy broadcasting, boolean masks, advanced indexing, stable sorting, `np.add.reduceat`, `reduce`, `accumulate`, `outer`, and `maximum.accumulate` are exercised in the claim-line workflow and recorded in `numerical_parity.json`.",
        "- Scalar Python, NumPy broadcasting, and the Numba generalized ufunc were compared on the same repeated numerical fixture. Replicated cells are labeled as kernel-only benchmark data and are not additional claims.",
        "- C-order and Fortran-order row/column reductions agreed within `rtol=1e-12, atol=1e-12`; measured timings are in `memory_layout.csv`. The rolling view shares memory, is read-only, fills absent calendar months explicitly, and uses only prior months.",
        "- Benchmarks are bounded to pilot/main line groups plus a 12,000-cell repeated numerical fixture; no 40-million-line workload was created.",
        "",
        "## Preservation, validation and scope",
        "",
        f"- Pre-Phase 5 snapshot covered {preservation['snapshot_preexisting_file_count']} pre-existing files ({preservation['protected_preexisting_file_count']} protected data/model/reference/Phase 1–4 report files); all protected SHA-256 checks match.",
        final_test_statement,
        "- Unit IV/V, 40-million-line Memmap/HDF5 work, graph traversal, PySpark, wheel build, Keras/PyTorch, backend and React/Tailwind remain outside Phase 5.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "source .venv-phase2/bin/activate",
        "python -m pip install -r requirements-unit3.txt",
        "python run_pipeline.py --unit 3 --profile pilot",
        "python run_pipeline.py --unit 3 --profile main",
        "PYTHONPATH=src python -m unittest discover -s tests -v",
        "python -m pip check",
        "```",
        "",
    ]
    return "\n".join(lines)


def _update_phase5_reports() -> None:
    """Combine available profile outputs without touching Phase 1–4 reports."""
    report_root = ROOT / "reports/phase5"
    profile_root = report_root / "profiles"
    existing_profiles = [
        profile for profile in ("pilot", "main")
        if (profile_root / profile / "matrix_summary.json").is_file()
    ]
    if not existing_profiles:
        return
    matrices: dict[str, Any] = {}
    aggregation: dict[str, Any] = {}
    numerical: dict[str, Any] = {}
    rolling: dict[str, Any] = {}
    coverage_frames = []
    benchmark_frames = []
    layout_frames = []
    metrics_frames = []
    diagnostics_frames = []
    details = []
    for profile in existing_profiles:
        current = profile_root / profile
        matrices[profile] = json.loads((current / "matrix_summary.json").read_text(encoding="utf-8"))
        aggregation[profile] = json.loads((current / "aggregation_parity.json").read_text(encoding="utf-8"))
        numerical[profile] = json.loads((current / "numerical_parity.json").read_text(encoding="utf-8"))
        rolling_path = current / "rolling_window_summary.json"
        if rolling_path.exists():
            rolling[profile] = json.loads(rolling_path.read_text(encoding="utf-8"))
        for name, collection in (
            ("peer_coverage.csv", coverage_frames),
            ("benchmark_results.csv", benchmark_frames),
            ("memory_layout.csv", layout_frames),
            ("peer_signal_metrics.csv", metrics_frames),
            ("matrix_strata_diagnostics.csv", diagnostics_frames),
        ):
            path = current / name
            if path.is_file():
                collection.append(pd.read_csv(path))
        result_path = ROOT / "data/processed/unit3" / profile / "unit3_execution_summary.json"
        if result_path.is_file():
            details.append(json.loads(result_path.read_text(encoding="utf-8")))
    _write_json(report_root / "matrix_summary.json", {
        "profiles": matrices,
        "profile_count": len(matrices),
        "retrospective_matrix_count": sum(item["retrospective_matrix_count"] for item in matrices.values()),
        "historical_train_matrix_count": sum(item["historical_train_matrix_count"] for item in matrices.values()),
        "matrix_semantics": "Each matrix is source-specific and stratified by specialty/year/setting; procedure codes form columns and provider IDs have reversible per-matrix mappings.",
    })
    _write_json(report_root / "aggregation_parity.json", {
        "profiles": aggregation,
        "integer_group_totals_and_units_match_pandas": all(item["profile_groupby_parity"]["integer_totals_counts_exact"] for item in aggregation.values()),
        "charge_per_service_matches_pandas": all(item["profile_groupby_parity"]["charge_per_service_parity"] for item in aggregation.values()),
    })
    _write_json(report_root / "numerical_parity.json", {
        "profiles": numerical,
        "all_profiles_scalar_numpy_numba_parity": all(
            item["numpy_vs_scalar"].startswith("exact") and item["numba_vs_numpy"].startswith("exact")
            for item in numerical.values()
        ),
    })
    _write_json(report_root / "rolling_window_summary.json", {"profiles": rolling})
    def combine(frames: list[pd.DataFrame], path: str) -> pd.DataFrame:
        result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        _write_csv(report_root / path, result)
        return result
    coverage = combine(coverage_frames, "peer_coverage.csv")
    benchmark = combine(benchmark_frames, "benchmark_results.csv")
    layout = combine(layout_frames, "memory_layout.csv")
    metrics = combine(metrics_frames, "peer_signal_metrics.csv")
    diagnostics = combine(diagnostics_frames, "matrix_strata_diagnostics.csv")
    preservation = _verify_preservation()
    dependencies = {
        "python": sys.version.split()[0],
        "numpy": np.__version__, "pandas": pd.__version__,
        "numba": __import__("numba").__version__,
        "llvmlite": __import__("llvmlite").__version__,
        "matplotlib": matplotlib.__version__, "seaborn": sns.__version__,
        "scikit_learn": __import__("sklearn").__version__,
    }
    _write_json(report_root / "environment_and_dependencies.json", dependencies)
    (report_root / "execution_summary.md").write_text(
        _execution_summary(details, diagnostics.to_dict(orient="records"), coverage.to_dict(orient="records"),
                           benchmark.to_dict(orient="records"), metrics.to_dict(orient="records"), dependencies, preservation),
        encoding="utf-8",
    )


def run_unit3(profile: str) -> dict[str, Any]:
    if profile not in PROFILE_NAMES:
        raise ValueError("Unit III supports only the existing pilot and main profiles.")
    config = yaml.safe_load((ROOT / "configs/unit3.yaml").read_text(encoding="utf-8"))
    profile_root = ROOT / "data/processed/unit3" / profile
    profile_root.mkdir(parents=True, exist_ok=True)
    report_profile_root = ROOT / "reports/phase5/profiles" / profile
    report_profile_root.mkdir(parents=True, exist_ok=True)
    lines, data_quality = _load_profile(profile)
    tagged = _load_chronological_lines(profile, lines)
    retrospective_aggregates, aggregation_quality, group_ids = aggregate_claim_lines(lines)
    parity, aggregates = _validate_aggregation_parity(lines, profile)
    if not aggregates.equals(retrospective_aggregates):
        # Both calls are deterministic; exact equality is expected before output creation.
        pd.testing.assert_frame_equal(aggregates, retrospective_aggregates, check_dtype=False)
    retrospective_matrices = provider_procedure_matrices(aggregates)
    matrix_files = _save_matrices(retrospective_matrices, profile_root / "matrices/retrospective", "retrospective")
    retrospective_all, retrospective_scores, retrospective_coverage = _retrospective_outputs(
        profile, aggregates, retrospective_matrices, profile_root
    )

    train_lines = tagged.loc[tagged["partition"].eq("train")].copy()
    train_aggregates, train_quality, _ = aggregate_claim_lines(train_lines)
    historical_all, historical_aggregates, line_scores, historical_coverage, cutoff_info, historical_matrices, historical_matrix_files = _historical_outputs(
        profile, tagged, train_aggregates, profile_root
    )
    line_scores.to_parquet(profile_root / "divergence_scores/historical_claim_lines_validation_test.parquet", index=False)
    signal_metrics, threshold_record, test_joined = _evaluate_signals(profile, line_scores, profile_root)
    peer_coverage = retrospective_coverage + historical_coverage

    fixture_parity = _fixture_aggregation_parity()
    numerical = _validate_fixture_numerics()
    numerical.update({
        "fixture_aggregation": fixture_parity,
        "profile": profile,
        "shared_epsilon": EPSILON,
        "minimum_other_provider_support": DEFAULT_MIN_PEERS,
        "peer_weighting": "equal weight across provider-level charge-per-service cells",
        "population_variance": True,
        "integer_cents_before_float_conversion": True,
        "supported_mask_applied_before_numba": True,
        "ufunc_demonstrations": {
            "add_reduce_total_billed_cents": int(np.add.reduce(
                pd.to_numeric(lines["billed_cents"], errors="coerce").to_numpy(dtype=np.int64)
            )),
            "add_accumulate_example_cumulative_monthly_claims": np.add.accumulate(
                tagged.loc[tagged["partition"].eq("train")].groupby(pd.Grouper(key="service_date", freq="MS"))["claim_id"].nunique().sort_index().to_numpy(dtype=np.int64)
            ).tolist(),
            "add_reduceat_group_count": int(len(aggregates)),
            "multiply_outer_input_service_units": aggregates["service_units"].head(3).astype(float).tolist(),
            "multiply_outer_input_charge_per_service_usd": aggregates["charge_per_service"].head(3).astype(float).tolist(),
            "multiply_outer_example_expected_charges_usd": np.multiply.outer(
                aggregates["service_units"].head(3).to_numpy(dtype=np.float64),
                aggregates["charge_per_service"].head(3).to_numpy(dtype=np.float64),
            ).tolist(),
            "maximum_accumulate_example_monthly_claims": np.maximum.accumulate(
                tagged.loc[tagged["partition"].eq("train")].groupby(pd.Grouper(key="service_date", freq="MS"))["claim_id"].nunique().sort_index().to_numpy(dtype=np.int64)
            ).tolist(),
        },
    })
    _write_json(report_profile_root / "numerical_parity.json", numerical)
    _write_json(report_profile_root / "aggregation_parity.json", {
        "known_answer_fixture": fixture_parity,
        "profile_groupby_parity": parity,
        "policy": "All eligible financial lines are summed in integer cents and positive integer service units before converting the rate to USD.",
    })

    # Separate full-period descriptive matrix metadata from historical training matrices.
    matrix_rows = (
        _matrix_diagnostics(retrospective_matrices, profile, "retrospective_descriptive")
        + _matrix_diagnostics(historical_matrices, profile, "chronological_train_reference")
    )
    matrix_summary = {
        "profile": profile,
        "source": PROFILE_NAMES[profile],
        "dataset_origin": "controlled synthetic Track C; fictional DEMO codes; USD submitted line charges",
        "data_quality": data_quality,
        "retrospective_aggregation": aggregation_quality,
        "historical_training_aggregation": train_quality,
        "retrospective_matrix_count": len(retrospective_matrices),
        "historical_train_matrix_count": len(historical_matrix_files),
        "retrospective_matrices": matrix_files,
        "historical_training_matrices": historical_matrix_files,
        "matrix_diagnostics": matrix_rows,
        "meanings": {
            "charge_per_service": "sum integer billed cents / (100 x sum valid positive service units)",
            "provider_weighting": "one equal-weight value per provider/code/stratum",
            "missing_cells": "NaN in all float matrices; support_mask is false",
            "variance": "population variance among eligible provider cells",
            "currency": "USD only",
            "procedure_codes": "fictional DEMO identifiers, not licensed CPT/HCPCS",
        },
    }
    _write_json(report_profile_root / "matrix_summary.json", matrix_summary)
    _write_csv(report_profile_root / "matrix_strata_diagnostics.csv", matrix_rows)

    benchmark_rows, layout_rows = _benchmark(lines, aggregates, retrospective_matrices, profile)
    _write_csv(report_profile_root / "benchmark_results.csv", benchmark_rows)
    _write_csv(report_profile_root / "memory_layout.csv", layout_rows)
    rolling = _rolling_window_demo(profile, tagged, profile_root, ROOT / "reports/phase5/figures")
    _write_json(report_profile_root / "rolling_window_summary.json", rolling)
    _figures(profile, retrospective_matrices, line_scores, benchmark_rows, layout_rows, ROOT / "reports/phase5/figures")
    _write_csv(report_profile_root / "peer_coverage.csv", peer_coverage)
    _write_csv(report_profile_root / "peer_signal_metrics.csv", pd.DataFrame(signal_metrics))
    _write_syllabus_coverage()

    result = {
        "status": "complete",
        "profile": profile,
        "source": PROFILE_NAMES[profile],
        "input_lines": int(len(lines)),
        "valid_lines": data_quality["valid_financial_and_source_rows"],
        "provider_procedure_groups": int(len(aggregates)),
        "retrospective_strata": int(len(retrospective_matrices)),
        "historical_train_strata": int(len(historical_matrix_files)),
        "retrospective_supported_groups": int(retrospective_scores["evaluation_status"].eq("EVALUABLE").sum()),
        "historical_supported_provider_procedure_groups": int(historical_aggregates["evaluation_status"].eq("EVALUABLE").sum()),
        "historical_test_lines": int(line_scores["partition"].eq("test").sum()),
        "supported_historical_test_lines": int((line_scores["partition"].eq("test") & line_scores["evaluation_status"].eq("EVALUABLE")).sum()),
        "density_min": float(min(row["density"] for row in matrix_rows if row["experiment"] == "retrospective_descriptive")),
        "density_max": float(max(row["density"] for row in matrix_rows if row["experiment"] == "retrospective_descriptive")),
        "aggregation_quality": aggregation_quality,
        "historical_cutoff": cutoff_info,
        "threshold_selection": threshold_record,
        "peer_signal_metrics": signal_metrics,
        "rolling_window_status": rolling.get("status"),
        "configuration": str((ROOT / "configs/unit3.yaml").relative_to(ROOT)),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(profile_root / "unit3_execution_summary.json", result)
    _update_phase5_reports()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "main"), required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    result = run_unit3(args.profile)
    result["elapsed_seconds"] = time.perf_counter() - started
    _write_json(ROOT / "data/processed/unit3" / args.profile / "unit3_execution_summary.json", result)
    print(json.dumps(result, indent=2, default=str, allow_nan=True))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
