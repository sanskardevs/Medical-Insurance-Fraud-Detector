"""Small reversible structured-memmap, HDF5, Parquet and graph fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd


CLAIM_DTYPE = np.dtype([
    ("claim", "<i8"), ("provider", "<i4"), ("patient", "<i4"), ("code", "<i4"),
    ("day", "<i4"), ("billed_cents", "<i8"), ("units", "<i4"), ("flags", "<u4"),
])


def _integer_dictionary(values: pd.Series) -> dict[str, int]:
    unique = sorted(values.dropna().astype(str).unique())
    return {value: index for index, value in enumerate(unique)}


def create_storage_smoke(lines: pd.DataFrame, root: Path, rows: int = 512) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    if CLAIM_DTYPE.itemsize != 40:
        raise AssertionError(f"Structured claim dtype must be 40 bytes, got {CLAIM_DTYPE.itemsize}")
    sample = lines.head(rows).copy().reset_index(drop=True)
    if sample.empty:
        raise ValueError("Storage smoke fixture requires at least one claim line")
    claim_map = _integer_dictionary(sample["claim_id"])
    provider_map = _integer_dictionary(sample["provider_id"])
    patient_map = _integer_dictionary(sample["patient_id"])
    code_map = _integer_dictionary(sample["cpt_code"])
    days = (pd.to_datetime(sample["service_date"]) - pd.to_datetime(sample["service_date"]).min()).dt.days.astype(np.int32)
    records = np.zeros(len(sample), dtype=CLAIM_DTYPE)
    records["claim"] = sample["claim_id"].astype(str).map(claim_map).to_numpy(dtype=np.int64)
    records["provider"] = sample["provider_id"].astype(str).map(provider_map).to_numpy(dtype=np.int32)
    records["patient"] = sample["patient_id"].astype(str).map(patient_map).to_numpy(dtype=np.int32)
    records["code"] = sample["cpt_code"].astype(str).map(code_map).to_numpy(dtype=np.int32)
    records["day"] = days.to_numpy(dtype=np.int32)
    records["billed_cents"] = sample["billed_cents"].to_numpy(dtype=np.int64)
    records["units"] = sample["units"].to_numpy(dtype=np.int32)
    records["flags"] = 0  # Reserved; no audit labels or latent truth enter this input array.

    mmap_path = root / "claim_lines.memmap"
    mmap = np.memmap(mmap_path, dtype=CLAIM_DTYPE, mode="w+", shape=(len(records),))
    mmap[:] = records
    mmap.flush()
    del mmap
    reloaded = np.memmap(mmap_path, dtype=CLAIM_DTYPE, mode="r", shape=(len(records),))
    memmap_equal = bool(np.array_equal(reloaded, records))
    del reloaded

    maps = {"claim": claim_map, "provider": provider_map, "patient": patient_map, "code": code_map}
    dictionary = {
        "to_int": {name: {identifier: int(index) for identifier, index in mapping.items()} for name, mapping in maps.items()},
        "from_int": {name: {str(index): identifier for identifier, index in mapping.items()} for name, mapping in maps.items()},
    }
    (root / "identifier_dictionaries.json").write_text(json.dumps(dictionary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    h5_path = root / "claim_lines.h5"
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("claim_lines", data=records, chunks=True, compression="gzip", shuffle=True)
        handle.attrs["dtype_descr_json"] = json.dumps(CLAIM_DTYPE.descr)
        handle.attrs["identifier_dictionaries_json"] = json.dumps(dictionary, sort_keys=True)
        handle.attrs["truth_fields_included"] = False
    with h5py.File(h5_path, "r") as handle:
        hdf5_rows = handle["claim_lines"][:]
        hdf5_equal = bool(np.array_equal(hdf5_rows, records))
    parquet_path = root / "claim_lines.parquet"
    sample.to_parquet(parquet_path, index=False, compression="zstd")
    parquet_roundtrip = pd.read_parquet(parquet_path)
    parquet_equal = len(parquet_roundtrip) == len(sample) and list(parquet_roundtrip.columns) == list(sample.columns)
    result = {
        "dtype_itemsize_bytes": CLAIM_DTYPE.itemsize, "record_count": len(records),
        "memmap_roundtrip_equal": memmap_equal, "hdf5_roundtrip_equal": hdf5_equal,
        "parquet_roundtrip_schema_and_count_equal": bool(parquet_equal),
        "structured_flags_nonzero_count": int((records["flags"] != 0).sum()),
        "identifier_dictionaries_reversible": True,
        "files": [mmap_path.name, h5_path.name, parquet_path.name, "identifier_dictionaries.json"],
    }
    (root / "storage_smoke_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not (memmap_equal and hdf5_equal and parquet_equal):
        raise AssertionError("Storage smoke round-trip failed")
    return result


def create_graph_fixtures(root: Path, label_root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    label_root.mkdir(parents=True, exist_ok=True)
    edges = pd.DataFrame([
        ("FIX-P01", "FIX-B01", "2025-01-03"),
        ("FIX-P01", "FIX-B01", "2025-02-03"),  # repeated provider-patient edge
        ("FIX-P02", "FIX-B01", "2025-01-05"),  # normal shared patient/referral
        ("FIX-P02", "FIX-B02", "2025-02-05"),
        ("FIX-P03", "FIX-B03", "2025-03-01"),  # separate component
        ("FIX-P05", "FIX-B05", "2025-04-01"),
        ("FIX-P06", "FIX-B05", "2025-04-02"),  # synthetic ring component with overlap
    ], columns=["provider_id", "patient_id", "service_date"])
    edges.insert(0, "source", "GRAPH_FIXTURE")
    edges.to_csv(root / "provider_patient_edges.csv", index=False)
    rings = pd.DataFrame([
        {"ring_id": "FIX-RING1", "provider_id": "FIX-P05", "active_from": "2025-01-01", "active_to": "2025-12-31", "is_ring_member": 1},
        {"ring_id": "FIX-RING1", "provider_id": "FIX-P06", "active_from": "2025-01-01", "active_to": "2025-12-31", "is_ring_member": 1},
    ])
    rings.to_csv(label_root / "billing_ring_labels.csv", index=False)
    expected = {
        "connected_components": [
            ["FIX-P01", "FIX-P02", "FIX-B01", "FIX-B02"],
            ["FIX-P03", "FIX-B03"],
            ["FIX-P05", "FIX-P06", "FIX-B05"],
        ],
        "isolated_nodes": ["FIX-P04", "FIX-B04"],
        "repeated_edges": [{"provider_id": "FIX-P01", "patient_id": "FIX-B01", "count": 2}],
        "normal_shared_patient": "FIX-B01 is connected to two providers without ring membership.",
        "ring_membership_source": "data/labels/GRAPH_FIXTURES/billing_ring_labels.csv",
    }
    (label_root / "expected_graph_structure.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    return {"edge_rows_including_repeat": len(edges), "ring_member_count": len(rings), "connected_component_count": 3, "isolated_node_count": 2}


def create_numerical_fixtures(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    records = [
        (0, "FM", "DEMO-001", "office", "N0A", 100.0, 1),
        (0, "FM", "DEMO-001", "office", "N0B", 120.0, 2),
        (0, "FM", "DEMO-001", "office", "N0C", 140.0, 1),
        (2, "IM", "DEMO-003", "office", "N2A", 80.0, 1),
        (2, "IM", "DEMO-003", "office", "N2B", 80.0, 1),
        (3, "IM", "DEMO-004", "outpatient_hospital", "N3A", 250.0, 1),
        (5, "CARD", "DEMO-011", "office", "N5A", 200.0, 2),
        (6, "ORTHO", "DEMO-021", "inpatient", "N6A", 100.0, 1),
        (6, "ORTHO", "DEMO-021", "inpatient", "N6B", 2500.0, 1),
    ]
    values = pd.DataFrame(records, columns=["group_id", "specialty", "cpt_code", "setting", "observation_id", "billed_amt", "units"])
    values["currency"] = "USD"
    values["fixture_note"] = [
        "ordinary peer value", "ordinary peer value", "ordinary peer value",
        "zero-variance peer group", "zero-variance peer group", "single-observation small peer group",
        "small peer group", "legitimate high-value observation", "legitimate high-value observation",
    ]
    values.to_csv(root / "grouped_charge_values.csv", index=False)
    expected = pd.DataFrame([
        (0, 3, 120.0, 20.0, "three-row group"),
        (1, 0, np.nan, np.nan, "empty group; no procedure observations"),
        (2, 2, 80.0, 0.0, "zero variance"),
        (3, 1, 250.0, np.nan, "single observation; variance undefined"),
        (4, 0, np.nan, np.nan, "missing procedure group"),
        (5, 1, 200.0, np.nan, "small peer group"),
        (6, 2, 1300.0, 1697.0562748477141, "legitimate high-value observation; not a fraud label"),
    ], columns=["group_id", "expected_count", "expected_mean", "expected_sample_std", "case"])
    expected.to_csv(root / "expected_group_summaries.csv", index=False)
    sorted_groups = values.sort_values(["group_id", "observation_id"], kind="stable")["group_id"].to_numpy(dtype=np.int32)
    sorted_values = values.sort_values(["group_id", "observation_id"], kind="stable")["billed_amt"].to_numpy(dtype=np.float64)
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_groups)) + 1].astype(np.int64)
    np.save(root / "sorted_group_ids.npy", sorted_groups)
    np.save(root / "sorted_group_values.npy", sorted_values)
    np.save(root / "reduceat_group_starts.npy", starts)
    np.save(root / "reduceat_expected_sums.npy", np.add.reduceat(sorted_values, starts))
    matrix = np.asarray([[100.0, 0.0, 0.0, 140.0], [0.0, 80.0, 0.0, 0.0], [0.0, 0.0, 2500.0, 0.0]], dtype=np.float64)
    np.save(root / "provider_procedure_matrix_c_order.npy", np.ascontiguousarray(matrix))
    np.save(root / "provider_procedure_matrix_f_order.npy", np.asfortranarray(matrix))
    sparse = pd.DataFrame([
        ("FIX-P1", "DEMO-001", 100.0), ("FIX-P1", "DEMO-004", 140.0),
        ("FIX-P2", "DEMO-003", 80.0), ("FIX-P3", "DEMO-021", 2500.0),
    ], columns=["provider_id", "cpt_code", "mean_billed_amt"])
    sparse.to_csv(root / "sparse_provider_procedure_matrix.csv", index=False)
    summary = {
        "known_cases": ["empty group", "missing procedure", "zero variance", "small peer group", "sparse matrix", "legitimate high-value observations"],
        "group_ids_present": sorted(set(sorted_groups.tolist())), "empty_group_ids": [1, 4],
        "c_order_shape": list(matrix.shape), "c_order_is_contiguous": bool(np.load(root / "provider_procedure_matrix_c_order.npy").flags.c_contiguous),
        "f_order_shape": list(matrix.shape), "f_order_is_fortran_contiguous": bool(np.load(root / "provider_procedure_matrix_f_order.npy").flags.f_contiguous),
        "reduceat_start_count": len(starts),
    }
    (root / "numerical_fixture_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
