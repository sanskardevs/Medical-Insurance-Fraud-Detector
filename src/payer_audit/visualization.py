"""Readable phase-specific figures built from measured project outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")


def plot_peer_z_histogram(profile: str, project_root: Path, output: Path) -> bool:
    source = project_root / "data/processed/unit3" / profile / "divergence_scores/historical_claim_lines_validation_test.parquet"
    if not source.is_file():
        return False
    frame = pd.read_parquet(source, columns=["peer_z_score", "evaluation_status", "partition"])
    supported = frame.loc[frame["evaluation_status"].eq("EVALUABLE"), "peer_z_score"].to_numpy(dtype=np.float64)
    supported = supported[np.isfinite(supported)]
    if supported.size == 0:
        return False
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.histplot(x=supported, bins=45, color="#347f93", edgecolor="white", ax=ax)
    ax.set(title=f"{profile.title()} synthetic supported peer z-scores", xlabel="Signed leave-one-provider-out z-score", ylabel="Supported claim lines")
    ax.text(0.99, 0.97, f"n = {supported.size:,}\nUnsupported lines excluded", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return True


def plot_provider_claim_volume(features: pd.DataFrame, profile: str, output: Path) -> None:
    ordered = features.sort_values(["claim_line_count", "graph_degree"], ascending=[False, False]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(np.arange(1, len(ordered) + 1), ordered["claim_line_count"], c=ordered["graph_degree"], cmap="viridis", alpha=0.8, s=28)
    colorbar = fig.colorbar(ax.collections[0], ax=ax)
    colorbar.set_label("Unique patient neighbors")
    ax.set(title=f"{profile.title()} synthetic provider claim volume", xlabel="Provider rank by claim-line count (IDs suppressed)", ylabel="Claim lines")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_specialty_service_heatmap(lines: pd.DataFrame, profile: str, output: Path) -> None:
    counts = lines.groupby(["specialty", "setting"], observed=True).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 6.2))
    sns.heatmap(counts, cmap="Blues", annot=counts.shape[0] <= 12 and counts.shape[1] <= 6, fmt=",d", linewidths=0.25, ax=ax)
    ax.set(title=f"{profile.title()} synthetic claim-line counts by specialty and setting", xlabel="Service setting", ylabel="Provider specialty")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_component_distribution(sizes: np.ndarray, profile: str, output: Path) -> None:
    sizes = np.asarray(sizes, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    if sizes.size:
        ranked = np.sort(sizes)[::-1]
        ax.scatter(np.arange(1, len(ranked) + 1), ranked, color="#b86d46", s=18, alpha=0.8)
        ax.set_yscale("log")
    ax.set(title=f"{profile.title()} synthetic graph connected-component sizes", xlabel="Component rank (largest first)", ylabel="Component nodes (log scale)")
    ax.text(0.99, 0.97, "Components describe shared-patient connectivity; they are not fraud rings.", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_bipartite_example(edges: pd.DataFrame, profile: str, output: Path, max_nodes_per_side: int = 8) -> None:
    if edges.empty:
        return
    ordered = edges.sort_values(["provider_id", "patient_id"], kind="stable")
    p_ids = list(dict.fromkeys(ordered["provider_id"].astype(str)))[:max_nodes_per_side]
    selected = ordered.loc[ordered["provider_id"].astype(str).isin(p_ids)].copy()
    patient_counts = selected["patient_id"].astype(str).value_counts()
    b_ids = list(patient_counts.index[:max_nodes_per_side])
    selected = selected.loc[selected["patient_id"].astype(str).isin(b_ids)]
    p_ids = sorted(selected["provider_id"].astype(str).unique().tolist())
    b_ids = sorted(selected["patient_id"].astype(str).unique().tolist())
    p_pos = {value: (0.0, float(len(p_ids) - idx)) for idx, value in enumerate(p_ids)}
    b_pos = {value: (1.0, float(len(b_ids) - idx)) for idx, value in enumerate(b_ids)}
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for row in selected.itertuples(index=False):
        left, right = p_pos[str(row.provider_id)], b_pos[str(row.patient_id)]
        ax.plot([left[0], right[0]], [left[1], right[1]], color="#a8c9d0", linewidth=1.4, alpha=0.85, zorder=1)
    ax.scatter([p_pos[v][0] for v in p_ids], [p_pos[v][1] for v in p_ids], s=420, color="#147d78", edgecolor="white", zorder=2)
    ax.scatter([b_pos[v][0] for v in b_ids], [b_pos[v][1] for v in b_ids], s=420, color="#d8e7eb", edgecolor="#7b9da6", zorder=2)
    for idx, value in enumerate(p_ids, 1):
        ax.text(0, p_pos[value][1], f"P{idx}", color="white", ha="center", va="center", fontsize=8, zorder=3)
    for idx, value in enumerate(b_ids, 1):
        ax.text(1, b_pos[value][1], f"B{idx}", color="#25414a", ha="center", va="center", fontsize=8, zorder=3)
    ax.set(xlim=(-0.3, 1.3), ylim=(0, max(len(p_ids), len(b_ids)) + 1), title=f"{profile.title()} synthetic provider–patient bipartite sample", xticks=[0, 1], xticklabels=["Providers", "Patients"])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_storage_comparison(rows: pd.DataFrame, output: Path) -> None:
    subset = rows.loc[rows["workload_type"].eq("benchmark") & rows["operation"].isin(["memmap_write", "hdf5_write", "memmap_sequential_read", "hdf5_sequential_read"])].copy()
    if subset.empty:
        return
    subset["label"] = subset["record_count"].map(lambda value: f"{int(value):,}")
    subset["operation_label"] = subset["operation"].str.replace("_", " ", regex=False)
    chart = subset.pivot_table(index="label", columns="operation_label", values="seconds", aggfunc="first").sort_index(key=lambda x: x.map(lambda v: int(v.replace(",", ""))))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    chart.plot(kind="bar", ax=ax, color=["#387f91", "#74aab3", "#bb704d", "#d3a17c"][:len(chart.columns)])
    ax.set(title="Synthetic benchmark storage timings", xlabel="Generated records", ylabel="Seconds", xticklabels=chart.index, yscale="log")
    ax.legend(title="Operation", fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_storage_size_comparison(rows: pd.DataFrame, output: Path) -> None:
    subset = rows.loc[
        rows["workload_type"].eq("benchmark")
        & rows["operation"].isin(["memmap_write", "hdf5_write"])
        & rows["file_bytes"].notna()
    ].copy()
    if subset.empty:
        return
    subset["label"] = subset["record_count"].map(lambda value: f"{int(value):,}")
    subset["format"] = subset["storage_format"].str.upper()
    chart = subset.pivot_table(index="label", columns="format", values="file_bytes", aggfunc="first")
    chart = chart.sort_index(key=lambda values: values.map(lambda value: int(value.replace(",", ""))))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    chart.plot(kind="bar", ax=ax, color=["#74aab3", "#d3a17c"][:len(chart.columns)])
    ax.set(title="Synthetic benchmark storage size", xlabel="Generated records", ylabel="File bytes (log scale)", yscale="log")
    ax.legend(title="Format")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_graph_parallel_benchmark(rows: pd.DataFrame, output: Path) -> None:
    subset = rows.loc[rows["operation"].isin(["provider_summaries_python", "provider_summaries_numba_serial", "provider_summaries_numba_parallel"])].copy()
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=subset, x="profile", y="warm_median_seconds", hue="operation", ax=ax)
    ax.set(title="Equivalent synthetic graph provider-summary timings", xlabel="Track C profile", ylabel="Warm median seconds (log scale)", yscale="log")
    ax.legend(title="Implementation", fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_storage_summary(rows: pd.DataFrame, output: Path) -> bool:
    needed = {"workload_type", "operation", "record_count", "seconds"}
    if not needed.issubset(rows.columns):
        return False
    plot_storage_comparison(rows, output)
    return True

