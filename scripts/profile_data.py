#!/usr/bin/env python3
"""Create source-separated descriptive EDA and figures; no model fitting occurs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _sample_d01_claims() -> pd.DataFrame:
    parts = sorted((ROOT / "data" / "interim" / "D01").glob("*/claims/*.parquet"))
    chunks = []
    for path in parts:
        df = pd.read_parquet(path, columns=["cohort", "setting", "reimbursed_amt", "claim_start_date", "provider_id"])
        if len(df) > 5000:
            df = df.sample(5000, random_state=42)
        chunks.append(df)
    return pd.concat(chunks, ignore_index=True)


def main() -> int:
    reports = ROOT / "reports" / "phase2"
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    d01 = _sample_d01_claims()
    d07 = pd.read_parquet(ROOT / "data" / "interim" / "D07" / "claim_lines.parquet")
    d08 = pd.read_parquet(ROOT / "data" / "interim" / "D08" / "claim_lines.parquet")
    synthetic = pd.read_parquet(ROOT / "data" / "synthetic" / "main" / "claim_lines.parquet")
    d01_labels = pd.read_parquet(ROOT / "data" / "labels" / "D01" / "provider_labels_train.parquet")
    d07_labels = pd.read_parquet(ROOT / "data" / "labels" / "D07" / "claim_labels.parquet")
    d08_labels = pd.read_parquet(ROOT / "data" / "labels" / "D08" / "claim_labels.parquet")
    synth_labels = pd.read_parquet(ROOT / "data" / "labels" / "SYNTH_MAIN" / "claim_labels.parquet")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    sns.histplot(data=d01.dropna(subset=["reimbursed_amt"]), x="reimbursed_amt", log_scale=(True, False), bins=50, ax=axes[0, 0], color="#6a8caf")
    axes[0, 0].set_title("D01 reimbursement (not billed charge)")
    for axis, frame, field, title, color in [
        (axes[0, 1], d07, "billed_amt", "D07 synthetic billed amount", "#6c9f77"),
        (axes[1, 0], d08, "billed_amt", "D08 synthetic billed amount", "#d49b4b"),
        (axes[1, 1], synthetic, "billed_amt", "Track C synthetic submitted amount", "#9e7aa5"),
    ]:
        sns.histplot(data=frame, x=field, log_scale=(True, False), bins=50, ax=axis, color=color)
        axis.set_title(title)
    fig.suptitle("Source-separated amount distributions (USD; log-scaled x-axis)")
    fig.savefig(figures / "amount_distributions.png", dpi=150)
    plt.close(fig)

    label_frames = [
        ("D01 provider label", d01_labels["potential_fraud"].map({0: "No", 1: "Yes"}).value_counts().rename_axis("class").reset_index(name="count")),
        ("D07 synthetic claim label", d07_labels["is_fraud"].map({0: "sample_negative", 1: "sample_positive"}).value_counts().rename_axis("class").reset_index(name="count")),
        ("D08 statistical synthetic label", d08_labels["is_fraud"].map({0: "sample_negative", 1: "sample_positive"}).value_counts().rename_axis("class").reset_index(name="count")),
        ("Track C generated claim label", synth_labels["primary_scenario"].value_counts().rename_axis("class").reset_index(name="count")),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for axis, (title, counts) in zip(axes.flat, label_frames):
        sns.barplot(data=counts, x="class", y="count", ax=axis, color="#638ca6")
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=25)
        axis.set_xlabel("")
    fig.suptitle("Label counts by source and granularity; source samples are not combined")
    fig.savefig(figures / "label_distributions.png", dpi=150)
    plt.close(fig)

    synthetic["service_month"] = pd.to_datetime(synthetic["service_date"]).dt.to_period("M").astype(str)
    d08["service_month"] = pd.to_datetime(d08["service_date"]).dt.to_period("M").astype(str)
    synth_month = synthetic.groupby("service_month").size().rename("line_count").reset_index()
    d08_month = d08.groupby("service_month").size().rename("line_count").reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    sns.lineplot(data=synth_month, x="service_month", y="line_count", marker="o", ax=axes[0], color="#8a6da8")
    axes[0].set_title("Track C monthly claim lines")
    axes[0].tick_params(axis="x", rotation=60)
    sns.lineplot(data=d08_month, x="service_month", y="line_count", marker="o", ax=axes[1], color="#c48143")
    axes[1].set_title("D08 monthly synthetic claim lines")
    axes[1].tick_params(axis="x", rotation=60)
    fig.savefig(figures / "monthly_claim_lines.png", dpi=150)
    plt.close(fig)

    provider_counts = synthetic.groupby("provider_id").size().rename("claim_lines").reset_index()
    specialty_counts = synthetic["specialty"].value_counts().rename_axis("specialty").reset_index(name="claim_lines")
    complexity_counts = synthetic["patient_complexity"].value_counts().sort_index().rename_axis("patient_complexity").reset_index(name="claim_lines")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    sns.histplot(data=provider_counts, x="claim_lines", bins=30, ax=axes[0], color="#487a7e")
    axes[0].set_title("Track C lines per provider")
    sns.barplot(data=specialty_counts, x="specialty", y="claim_lines", ax=axes[1], color="#7b9b65")
    axes[1].set_title("Track C specialty volume")
    axes[1].tick_params(axis="x", rotation=70)
    sns.barplot(data=complexity_counts, x="patient_complexity", y="claim_lines", ax=axes[2], color="#be8751")
    axes[2].set_title("Pre-service complexity")
    fig.savefig(figures / "utilization_and_complexity.png", dpi=150)
    plt.close(fig)

    edges = pd.read_parquet(ROOT / "data" / "synthetic" / "main" / "provider_patient_edges.parquet")
    provider_degree = edges.groupby("provider_id")["patient_id"].nunique().rename("unique_patients").reset_index()
    patient_degree = edges.groupby("patient_id")["provider_id"].nunique().rename("unique_providers").reset_index()
    labels = pd.read_parquet(ROOT / "data" / "labels" / "SYNTH_MAIN" / "claim_labels.parquet")
    overlaps = labels[["is_upcoding", "is_phantom_billing", "is_duplicate_billing", "is_ring_related"]].sum().rename_axis("flag").reset_index(name="claim_count")
    docs = pd.read_parquet(ROOT / "data" / "synthetic" / "main" / "service_documentation_demo.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    sns.histplot(data=provider_degree, x="unique_patients", bins=25, ax=axes[0], color="#7395ae")
    axes[0].set_title("Provider graph degree")
    sns.histplot(data=patient_degree, x="unique_providers", bins=15, ax=axes[1], color="#78a278")
    axes[1].set_title("Patient graph degree")
    sns.barplot(data=overlaps, x="flag", y="claim_count", ax=axes[2], color="#a07aa2")
    axes[2].set_title("Track C claim flags (can overlap)")
    axes[2].tick_params(axis="x", rotation=65)
    fig.savefig(figures / "graph_and_flag_summaries.png", dpi=150)
    plt.close(fig)

    summary = [
        {"source": "D01", "table": "train+test sampled claim headers", "rows_in_eda_sample": len(d01), "amount_field": "reimbursed_amt", "currency": "USD", "note": "Not submitted billed charge."},
        {"source": "D07", "table": "claim lines", "rows": len(d07), "amount_field": "billed_amt", "currency": "USD", "note": "Synthetic category codes; no phantom positives in raw sample."},
        {"source": "D08", "table": "medical claim lines", "rows": len(d08), "amount_field": "billed_amt", "currency": "USD", "note": "Synthetic, statistical labels; feature as-of unavailable."},
        {"source": "SYNTH_MAIN", "table": "claim lines", "rows": len(synthetic), "amount_field": "billed_amt", "currency": "USD", "note": "Generated simulation; configured rates are not industry prevalence."},
    ]
    pd.DataFrame(summary).to_csv(reports / "source_profile_summary.csv", index=False)
    findings = f"""# Phase 2 descriptive EDA

All figures are descriptive and source-separated. Amounts use USD in the acquired U.S. sources and in Track C; D01 amounts are reimbursements, not submitted charges. D07 and D08 are independently licensed synthetic samples; Track C is a controlled simulation. No industry prevalence or model-performance claim is made.

- D01 EDA sample rows: {len(d01):,}; provider labels: {int((d01_labels['potential_fraud'] == 1).sum()):,} positive of {len(d01_labels):,} labeled providers.
- D07 claim rows: {len(d07):,}; positive sample labels: {int(d07_labels['is_fraud'].sum()):,}; phantom positive labels: {int((d07_labels.get('fraud_scheme') == 'phantom_billing').sum()) if 'fraud_scheme' in d07_labels else 0}.
- D08 medical lines: {len(d08):,}; statistically assigned positive sample labels: {int(d08_labels['is_fraud'].sum()):,}.
- Track C main lines: {len(synthetic):,}; distinct providers: {synthetic['provider_id'].nunique():,}; distinct patient complexities: {synthetic['patient_complexity'].nunique()}.
- Track C provider-patient graph edges: {len(edges):,}; provider nodes: {edges['provider_id'].nunique():,}; patient nodes: {edges['patient_id'].nunique():,}.
- Track C documentation status counts: {json.dumps(docs['documentation_status'].value_counts().to_dict(), sort_keys=True)}.

Figures: `figures/amount_distributions.png`, `figures/label_distributions.png`, `figures/monthly_claim_lines.png`, `figures/utilization_and_complexity.png`, and `figures/graph_and_flag_summaries.png`.
"""
    (reports / "eda_findings.md").write_text(findings, encoding="utf-8")
    print(f"Wrote descriptive EDA figures to {figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
