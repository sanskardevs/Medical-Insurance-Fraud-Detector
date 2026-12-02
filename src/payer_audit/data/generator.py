"""Reproducible Track C generator; all procedure identifiers are fictional."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .contracts import assert_no_truth_leakage


SCENARIOS = ("upcoding", "phantom_billing", "duplicate_billing", "billing_ring_related")
SPECIALTIES = (
    "Family Medicine", "Internal Medicine", "Cardiology", "Orthopedics", "Neurology",
    "Dermatology", "Radiology", "General Surgery", "Emergency Medicine", "Pediatrics",
)
CATEGORIES = ("evaluation", "diagnostic", "therapeutic")
START_DATE = pd.Timestamp("2024-01-01")
END_DATE = pd.Timestamp("2025-12-31")


def _proportional_counts(total: int, weights: dict[str, float]) -> dict[str, int]:
    names = list(weights)
    values = np.asarray([float(weights[n]) for n in names], dtype=np.float64)
    if (values < 0).any() or not np.isclose(values.sum(), 1.0):
        raise ValueError("Fraud scenario weights must be non-negative and sum to 1.0")
    raw = values * total
    counts = np.floor(raw).astype(int)
    remainder = total - int(counts.sum())
    order = np.argsort(-(raw - counts), kind="stable")
    for idx in order[:remainder]:
        counts[idx] += 1
    return dict(zip(names, counts.tolist()))


def _write(frame: pd.DataFrame, root: Path, name: str) -> None:
    path = root / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")


def _base_tables(settings: dict[str, Any]) -> dict[str, pd.DataFrame]:
    seed = int(settings["seed"])
    rng = np.random.default_rng(seed)
    n_providers = int(settings["providers"])
    n_patients = int(settings["patients"])
    n_claims = int(settings["claims"])
    n_specialties = int(settings["specialties"])
    n_rings = int(settings["billing_rings"])
    dataset_id = str(settings.get("dataset_id", "SYNTH_CUSTOM")).upper()
    if n_rings != 10:
        raise ValueError("The Phase 2 ring schedule currently requires the configured 10 ring groups")
    if n_specialties != len(SPECIALTIES):
        raise ValueError(f"This Phase 2 code catalog currently expects {len(SPECIALTIES)} specialties")
    if n_providers < n_rings * 10:
        raise ValueError("At least 10 providers per ring are required")

    specialty_values = np.asarray(SPECIALTIES, dtype=object)
    provider_ids = np.asarray([f"{dataset_id}-P{ix:06d}" for ix in range(1, n_providers + 1)], dtype=object)
    provider_specialty = specialty_values[np.arange(n_providers) % len(specialty_values)]
    provider_factor = np.exp(rng.normal(0.0, 0.16, n_providers)).clip(0.65, 1.65)
    providers = pd.DataFrame({
        "source": "SYNTH", "provider_id": provider_ids, "specialty": provider_specialty,
        "facility_type": rng.choice(["clinic", "hospital", "independent practice"], n_providers, p=[0.55, 0.25, 0.20]),
        "region": rng.choice(["Northeast", "Midwest", "South", "West"], n_providers),
        "network_status": rng.choice(["in_network", "out_of_network"], n_providers, p=[0.86, 0.14]),
        "effective_from": pd.Timestamp("2023-01-01"), "effective_to": pd.Timestamp("2025-12-31"),
        "provider_charge_factor": provider_factor,
    })

    patients = pd.DataFrame({
        "source": "SYNTH", "patient_id": [f"{dataset_id}-B{ix:07d}" for ix in range(1, n_patients + 1)],
        "birth_year": rng.integers(1935, 2007, n_patients, dtype=np.int16),
        "enrollment_start": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, n_patients), unit="D"),
        "enrollment_end": pd.Timestamp("2025-12-31"),
        "patient_utilization_weight": np.exp(rng.normal(0.0, 0.60, n_patients)).clip(0.25, 5.0),
    })
    home_provider_idx = rng.integers(0, n_providers, n_patients)
    home_specialty = provider_specialty[home_provider_idx]

    # Every code appears with every specialty so the requested interaction is estimable.
    code_records: list[dict[str, Any]] = []
    code_by_key: dict[tuple[str, str, int], str] = {}
    base_charge_cents_by_code: dict[str, int] = {}
    code_index = 0
    for category_index, category in enumerate(CATEGORIES):
        for family_index in range(10):
            for level in (1, 2):
                code_index += 1
                code = f"DEMO-{code_index:03d}"
                code_by_key[(category, f"F{family_index:02d}", level)] = code
                reference_cents = int((8500 + category_index * 6200 + family_index * 1800 + (level - 1) * 10500) * (1 + rng.uniform(-0.10, 0.10)))
                base_charge_cents_by_code[code] = reference_cents
                code_records.append({
                    "procedure_code": code, "code_system": "DEMO",
                    "procedure_category": category, "procedure_family": f"F{family_index:02d}",
                    "complexity_level": level, "reference_charge": reference_cents / 100,
                    "reference_charge_cents": reference_cents, "expected_service_units": 1,
                    "compatible_specialties": "|".join(SPECIALTIES),
                    "code_provenance": "Fictional generated identifier; not CPT/HCPCS and not a licensed code list.",
                })
    catalog = pd.DataFrame(code_records)
    codes = catalog["procedure_code"].to_numpy(dtype=object)
    code_family = dict(zip(catalog["procedure_code"], catalog["procedure_family"]))
    code_category = dict(zip(catalog["procedure_code"], catalog["procedure_category"]))
    code_level = dict(zip(catalog["procedure_code"], catalog["complexity_level"]))

    # Monthly pre-service feature snapshots: every claim joins to the prior month-end row.
    periods = pd.period_range("2024-01", "2025-12", freq="M")
    counts = rng.poisson(2.4, size=(n_patients, len(periods))).clip(0, 10).astype(np.int8)
    scores = (counts * 0.32 + rng.normal(0.35, 0.22, size=counts.shape)).clip(0.0, 5.0).astype(np.float32)
    complexity = np.digitize(scores, [0.55, 1.25, 2.0, 2.85, 3.75]).astype(np.int8)
    patient_complexity_history = pd.DataFrame({
        "source": "SYNTH",
        "patient_id": np.repeat(patients["patient_id"].to_numpy(), len(periods)),
        "feature_asof": np.tile([period.start_time - pd.Timedelta(days=1) for period in periods], n_patients),
        "chronic_condition_count": counts.ravel(), "complexity_score": scores.ravel(),
        "patient_complexity": complexity.ravel(),
        "feature_provenance": "Generated monthly feature snapshot, recorded before the service month.",
    })

    # Seasonality weights raise winter and early-year volume modestly.
    month_weights = np.asarray([1.12, 1.08, 1.00, 0.96, 0.98, 0.98, 0.97, 0.98, 1.00, 1.02, 1.05, 1.10] * 2, dtype=float)
    month_weights /= month_weights.sum()
    period_idx = rng.choice(len(periods), n_claims, p=month_weights)
    days = np.asarray([period.days_in_month for period in periods])
    day_in_month = np.asarray([rng.integers(0, days[p]) for p in period_idx])
    service_dates = np.asarray(
        [periods[p].start_time + pd.Timedelta(days=int(day)) for p, day in zip(period_idx, day_in_month)],
        dtype="datetime64[ns]",
    )

    patient_prob = patients["patient_utilization_weight"].to_numpy(dtype=float)
    patient_prob /= patient_prob.sum()
    patient_idx = rng.choice(n_patients, n_claims, p=patient_prob)
    provider_idx = home_provider_idx[patient_idx].copy()
    for i in range(n_claims):
        draw = rng.random()
        if draw < 0.72:
            continue
        specialty_pool = np.flatnonzero(provider_specialty == home_specialty[patient_idx[i]])
        if draw < 0.92:
            provider_idx[i] = rng.choice(specialty_pool)
        else:
            provider_idx[i] = rng.integers(0, n_providers)
    provider_prob = np.exp(rng.normal(0.0, 0.35, n_providers))
    provider_prob /= provider_prob.sum()
    for i in range(n_claims):
        if rng.random() < 0.18:
            provider_idx[i] = rng.choice(n_providers, p=provider_prob)

    claim_ids = np.asarray([f"{dataset_id}-CLM{ix:08d}" for ix in range(1, n_claims + 1)], dtype=object)
    line_count = rng.choice([1, 2], size=n_claims, p=[0.78, 0.22])
    claim_idx = np.repeat(np.arange(n_claims), line_count)
    line_ids = np.concatenate([np.arange(1, count + 1) for count in line_count]).astype(np.int8)
    line_provider_idx = provider_idx[claim_idx]
    line_patient_idx = patient_idx[claim_idx]
    specialty = provider_specialty[line_provider_idx]
    line_period_idx = period_idx[claim_idx]
    line_dates = service_dates[claim_idx]
    patient_complexity = complexity[line_patient_idx, line_period_idx]
    asof_dates = pd.to_datetime([periods[p].start_time - pd.Timedelta(days=1) for p in line_period_idx])

    category_idx = rng.integers(0, len(CATEGORIES), len(claim_idx))
    family_idx = rng.integers(0, 10, len(claim_idx))
    complexity_level = rng.choice([1, 2], size=len(claim_idx), p=[0.68, 0.32])
    line_codes = np.asarray([
        code_by_key[(CATEGORIES[cat], f"F{family:02d}", int(level))]
        for cat, family, level in zip(category_idx, family_idx, complexity_level)
    ], dtype=object)
    units = rng.choice([1, 2, 3], len(claim_idx), p=[0.76, 0.20, 0.04]).astype(np.int16)
    setting = rng.choice(["office", "outpatient_hospital", "inpatient"], n_claims, p=[0.65, 0.25, 0.10])
    submission_dates = np.asarray(
        service_dates + pd.to_timedelta(rng.integers(2, 46, n_claims), unit="D"),
        dtype="datetime64[ns]",
    )
    place_of_service = np.select([setting == "office", setting == "outpatient_hospital"], ["11", "22"], default="21")
    line_setting = setting[claim_idx]
    line_pos = place_of_service[claim_idx]
    modifier = rng.choice(["", "DM1", "DM2"], len(claim_idx), p=[0.88, 0.08, 0.04])

    claim_labels = np.full(n_claims, "", dtype=object)
    fraud_count = int(round(n_claims * float(settings["fraud_prevalence"])))
    scenario_counts = _proportional_counts(fraud_count, settings["fraud_scenario_distribution"])
    fraud_indices = rng.choice(n_claims, fraud_count, replace=False)
    shuffled_fraud = rng.permutation(fraud_indices)
    cursor = 0
    for scenario in SCENARIOS:
        count = scenario_counts[scenario]
        claim_labels[shuffled_fraud[cursor:cursor + count]] = scenario
        cursor += count

    # Ring membership is an independent provider target; every ring has a time window.
    n_members_each = int(settings.get("providers_per_ring", 10))
    available = rng.permutation(n_providers)
    needed = n_rings * n_members_each
    if needed > n_providers:
        raise ValueError("billing ring membership exceeds provider count")
    ring_membership: dict[int, tuple[int, str]] = {}
    ring_active_window_by_provider: dict[int, tuple[pd.Timestamp, pd.Timestamp]] = {}
    ring_rows = []
    for ix in range(needed):
        ring_no = ix // n_members_each + 1
        provider_no = int(available[ix])
        ring_id = f"{dataset_id}-RING{ring_no:03d}"
        if ring_no <= 7:
            active_from, active_to = "2024-01-01", "2025-05-31"
        elif ring_no <= 9:
            active_from, active_to = "2025-06-01", "2025-09-30"
        else:
            active_from, active_to = "2025-10-01", "2025-12-31"
        ring_membership[provider_no] = (ring_no, ring_id)
        ring_active_window_by_provider[provider_no] = (pd.Timestamp(active_from), pd.Timestamp(active_to))
        ring_rows.append({
            "ring_id": ring_id, "provider_id": provider_ids[provider_no],
            "active_from": active_from, "active_to": active_to, "is_ring_member": 1,
            "label_provenance": "Explicit synthetic ring membership; separate target table.",
        })
    billing_ring_labels = pd.DataFrame(ring_rows)
    ring_patient_idx = rng.integers(0, n_patients, n_rings)
    claim_ring_id = np.full(n_claims, "", dtype=object)
    for claim_no in np.flatnonzero(claim_labels == "billing_ring_related"):
        claim_date = pd.Timestamp(service_dates[claim_no])
        if claim_date <= pd.Timestamp("2025-05-31"):
            eligible_rings = np.arange(1, 8)
        elif claim_date <= pd.Timestamp("2025-09-30"):
            eligible_rings = np.arange(8, 10)
        else:
            eligible_rings = np.asarray([10])
        ring_no = int(rng.choice(eligible_rings))
        ring_id = f"{dataset_id}-RING{ring_no:03d}"
        ring_provider_indices = [i for i, (group, _) in ring_membership.items() if group == ring_no]
        provider_idx[claim_no] = int(rng.choice(ring_provider_indices))
        patient_idx[claim_no] = int(ring_patient_idx[ring_no - 1])
        claim_ring_id[claim_no] = ring_id
    # Propagate provider/patient overrides to flattened line rows.
    line_provider_idx = provider_idx[claim_idx]
    line_patient_idx = patient_idx[claim_idx]
    specialty = provider_specialty[line_provider_idx]
    patient_complexity = complexity[line_patient_idx, line_period_idx]

    first_line_pos = np.cumsum(np.r_[0, line_count[:-1]]).astype(int)
    performed_codes = line_codes.copy()
    performed_units = units.copy()
    line_upcoding = np.zeros(len(claim_idx), dtype=np.int8)
    line_phantom = np.zeros(len(claim_idx), dtype=np.int8)
    line_duplicate = np.zeros(len(claim_idx), dtype=np.int8)
    for claim_no in np.flatnonzero(claim_labels == "upcoding"):
        pos = first_line_pos[claim_no]
        cat, family, _ = code_category[line_codes[pos]], code_family[line_codes[pos]], code_level[line_codes[pos]]
        billed = code_by_key[(cat, family, 2)]
        performed = code_by_key[(cat, family, 1)]
        line_codes[pos] = billed
        performed_codes[pos] = performed
        line_upcoding[pos] = 1
    for claim_no in np.flatnonzero(claim_labels == "phantom_billing"):
        line_phantom[first_line_pos[claim_no]] = 1

    # Calculate submitted line amounts after code selection; exact cents reconcile to claim headers.
    base_by_code = np.asarray([base_charge_cents_by_code[str(code)] for code in line_codes], dtype=np.float64)
    factor_by_provider = provider_factor[line_provider_idx]
    complexity_factor = 1.0 + 0.055 * (patient_complexity.astype(float) - 2.0)
    variation = np.exp(rng.normal(0.0, 0.20, len(claim_idx))).clip(0.48, 2.3)
    legitimate_high = rng.random(len(claim_idx)) < 0.035
    high_factor = np.where(legitimate_high, rng.uniform(1.4, 2.8, len(claim_idx)), 1.0)
    billed_cents = np.maximum(1, np.rint(base_by_code * factor_by_provider * complexity_factor * variation * high_factor * units)).astype(np.int64)

    duplicate_pairs: list[dict[str, Any]] = []
    safe_source_claims = np.flatnonzero(claim_labels == "")
    fraud_set = set(np.flatnonzero(claim_labels != "").tolist())
    for claim_no in np.flatnonzero(claim_labels == "duplicate_billing"):
        candidates = safe_source_claims[(safe_source_claims != claim_no) & (period_idx[safe_source_claims] == period_idx[claim_no])]
        if not len(candidates):
            raise ValueError("No legitimate source claim in the same service month is available for duplicate scenario")
        source_claim = int(rng.choice(candidates))
        source_pos = int(first_line_pos[source_claim])
        target_pos = int(first_line_pos[claim_no])
        # Clone observable service identifiers/amounts and date. Both records remain in one time split.
        provider_idx[claim_no] = provider_idx[source_claim]
        patient_idx[claim_no] = patient_idx[source_claim]
        service_dates[claim_no] = service_dates[source_claim]
        submission_dates[claim_no] = service_dates[claim_no] + pd.Timedelta(days=int(rng.integers(2, 46)))
        claim_ring_id[claim_no] = ""
        line_positions = np.arange(first_line_pos[claim_no], first_line_pos[claim_no] + line_count[claim_no])
        line_provider_idx[line_positions] = provider_idx[source_claim]
        line_patient_idx[line_positions] = patient_idx[source_claim]
        specialty[line_positions] = provider_specialty[provider_idx[source_claim]]
        line_dates[line_positions] = service_dates[claim_no]
        patient_complexity[line_positions] = complexity[patient_idx[claim_no], line_period_idx[line_positions]]
        setting[claim_no] = line_setting[source_pos]
        line_setting[line_positions] = setting[claim_no]
        line_pos[line_positions] = line_pos[source_pos]
        # Ensure the cloned procedure is valid for the target specialty and the first line is exact.
        line_codes[target_pos] = line_codes[source_pos]
        performed_codes[target_pos] = performed_codes[source_pos]
        performed_units[target_pos] = performed_units[source_pos]
        units[target_pos] = units[source_pos]
        billed_cents[target_pos] = billed_cents[source_pos]
        modifier[target_pos] = modifier[source_pos]
        patient_complexity[target_pos] = patient_complexity[source_pos]
        line_duplicate[target_pos] = 1
        duplicate_pairs.append({
            "duplicate_group_id": f"SYN-DUP{len(duplicate_pairs)+1:07d}",
            "source_claim_id": claim_ids[source_claim], "duplicate_claim_id": claim_ids[claim_no],
            "source_line_id": int(line_ids[source_pos]), "duplicate_line_id": int(line_ids[target_pos]),
            "label_provenance": "Controlled synthetic duplicate clone; audit-only truth.",
        })
    # Keep date fields coherent after duplicate date cloning.
    line_dates = service_dates[claim_idx]
    line_submission = submission_dates[claim_idx]
    line_asof = pd.to_datetime([periods[p].start_time - pd.Timedelta(days=1) for p in line_period_idx])

    line_id_strings = line_ids.astype(str)
    line_frame = pd.DataFrame({
        "source": "SYNTH", "claim_id": claim_ids[claim_idx], "line_id": line_id_strings,
        "provider_id": provider_ids[line_provider_idx], "patient_id": patients["patient_id"].to_numpy()[line_patient_idx],
        "service_date": line_dates, "submission_date": line_submission,
        "specialty": specialty, "code_system": "DEMO", "cpt_code": line_codes,
        "procedure_category": [code_category[str(code)] for code in line_codes], "units": units,
        "billed_cents": billed_cents, "billed_amt": billed_cents / 100.0, "currency": "USD",
        "modifier": modifier, "place_of_service": line_pos, "setting": line_setting,
        "patient_complexity": patient_complexity, "complexity_feature_asof": line_asof,
        "code_provenance": "DEMO fictional code; not CPT/HCPCS.",
    })
    assert_no_truth_leakage(list(line_frame.columns))
    model_feature_frame = line_frame.drop(columns=["provider_id", "patient_id"]).copy()

    claims = pd.DataFrame({
        "source": "SYNTH", "claim_id": claim_ids,
        "provider_id": provider_ids[provider_idx], "patient_id": patients["patient_id"].to_numpy()[patient_idx],
        "claim_start_date": service_dates, "claim_end_date": service_dates,
        "submission_date": submission_dates, "setting": setting, "currency": "USD",
        "reimbursed_amt": pd.Series(pd.NA, index=np.arange(n_claims), dtype="Float64"),
        "billed_amt": np.bincount(claim_idx, weights=billed_cents, minlength=n_claims) / 100.0,
        "billed_cents": np.bincount(claim_idx, weights=billed_cents, minlength=n_claims).astype(np.int64),
    })

    # The latent service truth ledger is kept out of observable/model inputs.
    truth_occurred = np.ones(len(claim_idx), dtype=np.int8)
    truth_occurred[line_phantom == 1] = 0
    event_ids = np.asarray([f"{dataset_id}-EVT-{ix:09d}" for ix in range(1, len(claim_idx) + 1)], dtype=object)
    duplicate_source_by_claim = {row["duplicate_claim_id"]: row["source_claim_id"] for row in duplicate_pairs}
    id_to_claim_pos = {str(claim_id): i for i, claim_id in enumerate(claim_ids)}
    source_event_id_by_claim: dict[str, str] = {}
    for dup_id, source_id in duplicate_source_by_claim.items():
        source_event_id_by_claim[dup_id] = str(event_ids[first_line_pos[id_to_claim_pos[source_id]]])
    for claim_no, claim_id in enumerate(claim_ids):
        if claim_labels[claim_no] == "duplicate_billing":
            truth_occurred[first_line_pos[claim_no]] = 1
            event_ids[first_line_pos[claim_no]] = source_event_id_by_claim[str(claim_id)]
    truth = pd.DataFrame({
        "source": "SYNTH", "claim_id": claim_ids[claim_idx], "line_id": line_id_strings,
        "service_occurred": truth_occurred, "performed_code": np.where(truth_occurred == 1, performed_codes, None),
        "performed_units": np.where(truth_occurred == 1, performed_units, 0), "event_id": np.where(truth_occurred == 1, event_ids, None),
        "duplicate_group_id": pd.NA, "truth_provenance": "Independent generator latent service occurrence; audit-only truth.",
    })
    for row in duplicate_pairs:
        mask = (truth["claim_id"] == row["duplicate_claim_id"]) & (truth["line_id"].astype(str) == str(row["duplicate_line_id"]))
        truth.loc[mask, "duplicate_group_id"] = row["duplicate_group_id"]
        mask_source = (truth["claim_id"] == row["source_claim_id"]) & (truth["line_id"].astype(str) == str(row["source_line_id"]))
        truth.loc[mask_source, "duplicate_group_id"] = row["duplicate_group_id"]

    # Noisy observable documentation: legitimate services may be missing/delayed; false-positive records occur rarely.
    doc_rng = np.random.default_rng(seed + 1009)
    statuses: list[str] = []
    docs = []
    service_rows = []
    line_days = pd.to_datetime(line_frame["service_date"])
    claim_id_values = line_frame["claim_id"].to_numpy()
    line_id_values = line_frame["line_id"].to_numpy()
    line_patient_values = line_frame["patient_id"].to_numpy()
    line_provider_values = line_frame["provider_id"].to_numpy()
    line_code_values = line_frame["cpt_code"].to_numpy()
    line_unit_values = line_frame["units"].to_numpy()
    for i in range(len(line_frame)):
        occurs = bool(truth_occurred[i])
        if occurs:
            draw = doc_rng.random()
            status = "missing" if draw < 0.10 else "delayed" if draw < 0.30 else "observed"
            has_doc = status != "missing"
        else:
            has_doc = doc_rng.random() < 0.06
            # The observable table records the document, not the generator's knowledge that it is false.
            status = "observed" if has_doc else "missing"
        statuses.append(status)
        observed = pd.NaT
        doc_code: str | None = None
        doc_units: int | None = None
        evidence_source: str | None = None
        if has_doc:
            delay = int(doc_rng.integers(8, 32)) if status == "delayed" else int(doc_rng.integers(0, 8))
            observed = line_days.iloc[i] + pd.Timedelta(days=delay)
            doc_code = str(performed_codes[i]) if occurs else str(line_code_values[i])
            if doc_rng.random() < 0.035:
                doc_code = str(line_code_values[i])
            doc_units = int(performed_units[i]) if occurs else int(line_unit_values[i])
            evidence_source = str(doc_rng.choice(["synthetic encounter note", "synthetic facility log", "synthetic referral record"]))
            service_rows.append({
                "event_id": f"{dataset_id}-OBS-{i+1:09d}", "patient_id": line_patient_values[i],
                "provider_id": line_provider_values[i], "service_date": line_days.iloc[i],
                "observed_at": observed, "performed_code": doc_code, "performed_units": doc_units,
                "documentation_status": status, "evidence_source": evidence_source,
                "claim_id": claim_id_values[i], "line_id": line_id_values[i],
            })
        docs.append({
            "source": "SYNTH", "claim_id": claim_id_values[i], "line_id": line_id_values[i],
            "documentation_status": status, "observed_at": observed,
            "documented_code": doc_code, "documented_units": doc_units,
            "evidence_source": evidence_source,
        })
    service_events = pd.DataFrame(service_rows)
    service_documentation = pd.DataFrame(docs)

    line_labels = pd.DataFrame({
        "source": "SYNTH", "claim_id": claim_ids[claim_idx], "line_id": line_id_strings,
        "is_upcoding": line_upcoding, "is_phantom_billing": line_phantom,
        "is_duplicate_billing": line_duplicate,
        "simulated_truth_provenance": "Controlled scenario labels from hidden generator truth; never model input.",
    })
    scenario_by_claim = pd.Series(claim_labels, index=np.arange(n_claims))
    ring_relation = np.asarray([
        (claim_labels[i] == "billing_ring_related")
        or (
            claim_labels[i] != "" and provider_idx[i] in ring_active_window_by_provider
            and ring_active_window_by_provider[provider_idx[i]][0] <= pd.Timestamp(service_dates[i]) <= ring_active_window_by_provider[provider_idx[i]][1]
            and rng.random() < 0.20
        )
        for i in range(n_claims)
    ], dtype=np.int8)
    claim_label_frame = pd.DataFrame({
        "source": "SYNTH", "claim_id": claim_ids, "is_fraud": (claim_labels != "").astype(np.int8),
        "is_upcoding": (claim_labels == "upcoding").astype(np.int8),
        "is_phantom_billing": (claim_labels == "phantom_billing").astype(np.int8),
        "is_duplicate_billing": (claim_labels == "duplicate_billing").astype(np.int8),
        "is_ring_related": ring_relation,
        "primary_scenario": np.where(claim_labels == "", "legitimate", claim_labels),
        "label_provenance": "Synthetic ground truth generated from distinct scenario state; no claim label in feature table.",
    })
    duplicate_truth = pd.DataFrame(duplicate_pairs)

    peer_rows = []
    for code in codes:
        for spec in SPECIALTIES:
            spec_index = SPECIALTIES.index(spec)
            base = base_charge_cents_by_code[str(code)] * (1.0 + spec_index * 0.018)
            for place in ("office", "outpatient_hospital", "inpatient"):
                setting_factor = {"office": 1.0, "outpatient_hospital": 1.16, "inpatient": 1.38}[place]
                peer_rows.append({
                    "source": "SYNTH", "reference_year": 2024, "specialty": spec, "cpt_code": code,
                    "setting": place, "service_count": int(rng.integers(30, 300)),
                    "reference_charge": round(base * setting_factor / 100.0, 2),
                    "reference_origin": "Synthetic peer reference; not a CMS or market charge benchmark.",
                    "currency": "USD",
                })
    peer_reference = pd.DataFrame(peer_rows)

    # Fictional pair conflicts are fixture data only and do not reproduce CMS edits.
    rule_rows = []
    for ix in range(min(20, len(codes) // 2)):
        rule_rows.append({
            "rule_id": f"{dataset_id}-DEMO-EDIT-{ix+1:03d}", "code1": codes[ix], "code2": codes[(ix + 20) % len(codes)],
            "setting": str(rng.choice(["office", "outpatient_hospital", "inpatient"])),
            "effective_date": "2024-01-01", "deletion_date": "2025-12-31", "modifier_indicator": int(ix % 2),
            "rule_origin": "Fictional academic test fixture; unofficial and not CMS NCCI.",
        })
    coding_rules = pd.DataFrame(rule_rows)

    provider_claim = pd.DataFrame({"provider_id": line_frame["provider_id"], "cpt_code": line_frame["cpt_code"],
                                   "billed_amt": line_frame["billed_amt"], "units": line_frame["units"],
                                   "setting": line_frame["setting"]})
    provider_matrix = provider_claim.groupby(["provider_id", "cpt_code"], as_index=False, observed=True).agg(
        service_count=("billed_amt", "size"), total_billed_amt=("billed_amt", "sum"),
        mean_billed_amt=("billed_amt", "mean"), variance_billed_amt=("billed_amt", "var"), total_units=("units", "sum"),
    )
    provider_matrix["matrix_origin"] = "Synthetic source-local sparse provider-by-procedure aggregation."
    group_keys = line_frame[["specialty", "cpt_code", "setting"]].drop_duplicates().sort_values(["specialty", "cpt_code", "setting"]).reset_index(drop=True)
    group_keys["group_id"] = np.arange(len(group_keys), dtype=np.int32)
    group_keys["peer_group"] = group_keys["specialty"] + "|" + group_keys["cpt_code"] + "|" + group_keys["setting"]
    monthly = line_frame.assign(service_month=pd.to_datetime(line_frame["service_date"]).dt.to_period("M").astype(str)).groupby(
        ["specialty", "cpt_code", "setting", "service_month"], as_index=False, observed=True
    ).agg(service_count=("billed_amt", "size"), mean_billed_amt=("billed_amt", "mean"), total_billed_amt=("billed_amt", "sum"))
    monthly["window_note"] = "Monthly historical input for future sliding-window demonstrations; no model fitted."

    # Claim-level graph edges contain observable counts/times only, no ring identifiers.
    edge_work = pd.DataFrame({
        "provider_id": line_frame["provider_id"], "patient_id": line_frame["patient_id"],
        "service_date": line_frame["service_date"], "claim_id": line_frame["claim_id"],
    })
    edges = edge_work.groupby(["provider_id", "patient_id"], as_index=False, observed=True).agg(
        service_count=("claim_id", "size"), first_service_date=("service_date", "min"),
        last_service_date=("service_date", "max"),
    )
    edges.insert(0, "source", "SYNTH")
    patient_degree = edges.groupby("patient_id")["provider_id"].nunique()
    provider_degree = edges.groupby("provider_id")["patient_id"].nunique()

    results = {
        "providers": providers.drop(columns=["provider_charge_factor"]),
        "provider_charge_factors_audit": pd.DataFrame({"provider_id": provider_ids, "provider_charge_factor": provider_factor}),
        "beneficiaries": patients.drop(columns=["patient_utilization_weight"]),
        "patient_complexity_history": patient_complexity_history,
        "claims": claims,
        "claim_lines": line_frame,
        "model_features": model_feature_frame,
        "procedure_catalog": catalog,
        "peer_reference": peer_reference,
        "coding_rules_demo": coding_rules,
        "claim_labels": claim_label_frame,
        "line_labels": line_labels,
        "service_occurrence_truth": truth,
        "service_events_demo": service_events,
        "service_documentation_demo": service_documentation,
        "billing_ring_labels": billing_ring_labels,
        "duplicate_truth": duplicate_truth,
        "provider_procedure_matrix": provider_matrix,
        "peer_group_ids": group_keys,
        "historical_peer_windows": monthly,
        "provider_patient_edges": edges,
        "scenario_counts": pd.DataFrame([{"scenario": scenario, "claim_count": scenario_counts[scenario]} for scenario in SCENARIOS]),
    }
    # graph summaries are descriptive only and deliberately exclude ring identifiers.
    graph_summary = {
        "provider_nodes": int(edges["provider_id"].nunique()),
        "patient_nodes": int(edges["patient_id"].nunique()),
        "unique_edges": int(len(edges)),
        "repeated_edge_groups": int((edges["service_count"] > 1).sum()),
        "provider_degree_mean": float(provider_degree.mean()) if len(provider_degree) else 0.0,
        "provider_degree_max": int(provider_degree.max()) if len(provider_degree) else 0,
        "patient_degree_mean": float(patient_degree.mean()) if len(patient_degree) else 0.0,
        "patient_degree_max": int(patient_degree.max()) if len(patient_degree) else 0,
    }
    metadata = {
        "dataset_id": dataset_id, "seed": seed, "claims": n_claims,
        "claim_lines": len(line_frame), "patients": n_patients, "providers": n_providers,
        "fraud_claims": fraud_count, "fraud_prevalence": fraud_count / n_claims,
        "scenario_counts": scenario_counts, "scenario_distribution": settings["fraud_scenario_distribution"],
        "billing_ring_count": n_rings, "ring_member_provider_count": len(billing_ring_labels),
        "service_event_truth_rows": len(truth), "service_event_occurred_rows": int(truth["service_occurred"].sum()),
        "service_documentation_rows": len(service_documentation),
        "service_documented_rows": int(service_documentation["documentation_status"].ne("missing").sum()),
        "legitimate_missing_documentation_rows": int(((service_documentation["documentation_status"] == "missing") & (truth["service_occurred"] == 1)).sum()),
        "phantom_false_positive_documentation_rows": int(((truth_occurred == 0) & service_documentation["documentation_status"].ne("missing").to_numpy()).sum()),
        "patient_complexity_rows": len(patient_complexity_history),
        "patient_complexity_asof_rule": "Month-end before service month; all line feature timestamps precede service dates.",
        "synthetic_only": True, "currency": "USD", "graph": graph_summary,
        "duplicate_pair_count": len(duplicate_pairs), "intentional_anomalies": [
            "Controlled upcoding code mismatch", "Controlled phantom non-occurrence", "Controlled duplicate clones",
            "Legitimate missing/delayed documentation", "Rare false-positive documentation",
            "Legitimate high-value charges", "Repeated provider-patient edges and normal referrals",
        ],
    }
    return {"tables": results, "metadata": metadata}


def _write_profile(data: dict[str, Any], destination: Path, label_destination: Path) -> dict[str, Any]:
    tables: dict[str, pd.DataFrame] = data["tables"]
    destination.mkdir(parents=True, exist_ok=True)
    label_destination.mkdir(parents=True, exist_ok=True)
    labels = {"claim_labels", "line_labels", "service_occurrence_truth", "duplicate_truth", "billing_ring_labels", "provider_charge_factors_audit"}
    for name, frame in tables.items():
        if name in {"scenario_counts"}:
            _write(frame, label_destination, name)
        elif name in labels:
            _write(frame, label_destination, name)
        else:
            _write(frame, destination, name)
    summary = data["metadata"]
    (destination / "generation_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def generate_profile(settings: dict[str, Any], destination: Path, label_destination: Path | None = None) -> dict[str, Any]:
    """Generate and write one deterministic profile; hidden truth is placed in audit_labels."""
    if settings.get("profile_kind") == "performance" or settings.get("profile_kind") == "full_scale":
        raise ValueError("Performance/full-scale profiles are configuration only; generation is disabled in Phase 2")
    data = _base_tables(settings)
    return _write_profile(data, destination, label_destination or (destination / "_labels_not_for_model"))


def generate_from_config(config: dict[str, Any], output_root: Path, label_root: Path | None = None) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for profile_name in ("pilot", "main", "external_validation"):
        profile = dict(config["profiles"][profile_name])
        profile["dataset_id"] = f"SYNTH_{profile_name.upper()}"
        summaries[profile_name] = generate_profile(
            profile, output_root / profile_name,
            (label_root or (output_root.parent / "labels")) / f"SYNTH_{profile_name.upper()}",
        )
    return summaries
