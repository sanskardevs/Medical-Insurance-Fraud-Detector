"""Source-aware split manifests; all manifests remain separate from features."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PARTITIONS = ("train", "validation", "test")
FRACTIONS = (0.70, 0.15, 0.15)


def _counts(n: int) -> list[int]:
    raw = np.asarray(FRACTIONS) * n
    values = np.floor(raw).astype(int)
    for ix in np.argsort(-(raw - values), kind="stable")[: n - int(values.sum())]:
        values[ix] += 1
    return values.tolist()


def stratified_provider_split(provider_labels: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Split labeled D01 providers by label while keeping each provider intact."""
    rng = np.random.default_rng(seed)
    outputs: list[dict[str, Any]] = []
    for label, group in provider_labels.groupby("potential_fraud", dropna=False, sort=True):
        provider_ids = group["provider_id"].astype(str).to_numpy().copy()
        rng.shuffle(provider_ids)
        counts = _counts(len(provider_ids))
        cursor = 0
        for partition, count in zip(PARTITIONS, counts):
            outputs.extend({"source": "D01", "provider_id": item, "potential_fraud": int(label), "partition": partition}
                           for item in provider_ids[cursor:cursor + count])
            cursor += count
    return pd.DataFrame(outputs).sort_values(["partition", "provider_id"]).reset_index(drop=True)


def _chronological_assignment(claims: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(claims["claim_start_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Synthetic split requires every claim to have a valid service date")
    # These cutoffs align with the synthetic ring activity windows in generation.yaml.
    assignment = pd.Series("test", index=claims.index, dtype="string")
    assignment.loc[dates <= pd.Timestamp("2025-09-30")] = "validation"
    assignment.loc[dates <= pd.Timestamp("2025-05-31")] = "train"
    return assignment


def _ring_aware_provider_assignment(provider_ids: list[str], ring_labels: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ring_ids = sorted(ring_labels["ring_id"].astype(str).unique())
    rng.shuffle(ring_ids)
    ring_counts = _counts(len(ring_ids))
    ring_partition: dict[str, str] = {}
    cursor = 0
    for partition, count in zip(PARTITIONS, ring_counts):
        for ring_id in ring_ids[cursor:cursor + count]:
            ring_partition[ring_id] = partition
        cursor += count
    member_to_ring = dict(zip(ring_labels["provider_id"].astype(str), ring_labels["ring_id"].astype(str)))
    output: list[dict[str, str]] = []
    for ring_id, group in ring_labels.groupby("ring_id", sort=True):
        output.extend({"provider_id": str(pid), "partition": ring_partition[str(ring_id)], "group_type": "ring_group", "group_key": str(ring_id)}
                      for pid in group["provider_id"])
    nonmembers = [provider_id for provider_id in provider_ids if provider_id not in member_to_ring]
    desired = _counts(len(provider_ids))
    assigned = [sum(row["partition"] == part for row in output) for part in PARTITIONS]
    remaining = [max(0, target - current) for target, current in zip(desired, assigned)]
    while sum(remaining) < len(nonmembers):
        remaining[int(np.argmin(remaining))] += 1
    while sum(remaining) > len(nonmembers):
        idx = int(np.argmax(remaining))
        remaining[idx] -= 1
    rng.shuffle(nonmembers)
    cursor = 0
    for partition, count in zip(PARTITIONS, remaining):
        output.extend({"provider_id": pid, "partition": partition, "group_type": "provider", "group_key": pid}
                      for pid in nonmembers[cursor:cursor + count])
        cursor += count
    return pd.DataFrame(output).sort_values(["partition", "provider_id"]).reset_index(drop=True)


def build_synthetic_splits(profile_path: Path, label_path: Path, split_root: Path, seed: int = 42) -> list[dict[str, Any]]:
    split_root.mkdir(parents=True, exist_ok=True)
    claims = pd.read_parquet(profile_path / "claims.parquet")
    lines = pd.read_parquet(profile_path / "claim_lines.parquet")
    ring_labels = pd.read_parquet(label_path / "billing_ring_labels.parquet")
    duplicates = pd.read_parquet(label_path / "duplicate_truth.parquet")
    chron = _chronological_assignment(claims)
    chron_claims = pd.DataFrame({"dataset_id": profile_path.name, "claim_id": claims["claim_id"], "partition": chron})
    chron_lines = lines[["claim_id", "line_id"]].merge(chron_claims, on="claim_id", how="left", validate="many_to_one")
    chron_claims.to_csv(split_root / f"{profile_path.name}_chronological_claims.csv", index=False)
    chron_lines.to_csv(split_root / f"{profile_path.name}_chronological_lines.csv", index=False)

    provider_ids = sorted(claims["provider_id"].astype(str).unique())
    provider_split = _ring_aware_provider_assignment(provider_ids, ring_labels, seed + 17)
    holdout_claims = claims[["claim_id", "provider_id"]].merge(
        provider_split[["provider_id", "partition"]], on="provider_id", how="left", validate="many_to_one"
    ).rename(columns={"partition": "provider_group_partition"})
    holdout_lines = lines[["claim_id", "line_id"]].merge(
        holdout_claims[["claim_id", "provider_group_partition"]], on="claim_id", how="left", validate="many_to_one"
    )
    provider_split.to_csv(split_root / f"{profile_path.name}_provider_groups.csv", index=False)
    holdout_claims.to_csv(split_root / f"{profile_path.name}_provider_holdout_claims.csv", index=False)
    holdout_lines.to_csv(split_root / f"{profile_path.name}_provider_holdout_lines.csv", index=False)

    claim_partition = dict(zip(chron_claims["claim_id"], chron_claims["partition"]))
    holdout_partition = dict(zip(holdout_claims["claim_id"], holdout_claims["provider_group_partition"]))
    duplicate_cross = sum(
        claim_partition.get(row.duplicate_claim_id) != claim_partition.get(row.source_claim_id)
        for row in duplicates.itertuples(index=False)
    )
    holdout_duplicate_cross = sum(
        holdout_partition.get(row.duplicate_claim_id) != holdout_partition.get(row.source_claim_id)
        for row in duplicates.itertuples(index=False)
    )
    if duplicate_cross or holdout_duplicate_cross:
        raise ValueError(f"Duplicate groups cross partitions: chronological={duplicate_cross}, provider_holdout={holdout_duplicate_cross}")
    ring_claim_partitions = claims[["claim_id", "provider_id", "claim_start_date"]].merge(
        ring_labels[["provider_id", "ring_id", "active_from", "active_to"]], on="provider_id", how="inner", validate="many_to_many"
    )
    ring_claim_partitions["partition"] = _chronological_assignment(claims.set_index("claim_id").loc[ring_claim_partitions["claim_id"]].reset_index())
    # Only date-valid ring activity is used for the leakage audit; inactive member periods are ordinary care.
    active = ring_claim_partitions[
        (pd.to_datetime(ring_claim_partitions["claim_start_date"]) >= pd.to_datetime(ring_claim_partitions["active_from"]))
        & (pd.to_datetime(ring_claim_partitions["claim_start_date"]) <= pd.to_datetime(ring_claim_partitions["active_to"]))
    ]
    ring_partitions = active.groupby("ring_id")["partition"].nunique()
    ring_cross = int((ring_partitions > 1).sum())
    if ring_cross:
        raise ValueError(f"{ring_cross} time-bounded ring groups cross chronological partitions")
    rows: list[dict[str, Any]] = []
    for partition in PARTITIONS:
        rows.append({
            "dataset": profile_path.name, "split_method": "chronological", "partition": partition,
            "claims": int((chron_claims["partition"] == partition).sum()),
            "claim_lines": int((chron_lines["partition"] == partition).sum()),
            "providers": int(claims.loc[chron == partition, "provider_id"].nunique()),
            "boundary": "train through 2025-05-31; validation through 2025-09-30; test after 2025-09-30",
        })
        rows.append({
            "dataset": profile_path.name, "split_method": "provider_group_holdout", "partition": partition,
            "claims": int((holdout_claims["provider_group_partition"] == partition).sum()),
            "claim_lines": int((holdout_lines["provider_group_partition"] == partition).sum()),
            "providers": int((provider_split["partition"] == partition).sum()),
            "boundary": "Provider groups are exclusive; ring members are assigned as one group.",
        })
    pd.DataFrame(rows).to_csv(split_root / f"{profile_path.name}_split_summary.csv", index=False)
    return rows


def build_d01_splits(interim_root: Path, split_root: Path, seed: int = 42, label_root: Path | None = None) -> pd.DataFrame:
    labels = pd.read_parquet((label_root or interim_root.parent / "labels") / "D01" / "provider_labels_train.parquet")
    providers = stratified_provider_split(labels, seed)
    split_root.mkdir(parents=True, exist_ok=True)
    providers.to_csv(split_root / "D01_labeled_provider_splits.csv", index=False)
    parts = sorted((interim_root / "D01" / "train" / "claims").glob("*.parquet"))
    claims = pd.concat([pd.read_parquet(part) for part in parts], ignore_index=True)
    claim_manifest = claims[["source", "cohort", "claim_id", "provider_id"]].merge(
        providers[["provider_id", "partition"]], on="provider_id", how="left", validate="many_to_one"
    )
    if claim_manifest["partition"].isna().any():
        raise ValueError("D01 train claim provider missing from provider-level label split")
    claim_manifest.to_csv(split_root / "D01_labeled_claim_splits.csv", index=False)
    # Original unlabeled test data gets an explicit isolated marker, never a legitimate label.
    test_parts = sorted((interim_root / "D01" / "test" / "claims").glob("*.parquet"))
    test = pd.concat([pd.read_parquet(part) for part in test_parts], ignore_index=True)
    test_manifest = test[["source", "cohort", "claim_id", "provider_id"]].copy()
    test_manifest["partition"] = "original_unlabeled_test"
    test_manifest["potential_fraud"] = pd.NA
    test_manifest.to_csv(split_root / "D01_unlabeled_test_claims.csv", index=False)
    return providers
