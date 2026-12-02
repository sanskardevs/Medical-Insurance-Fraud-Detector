"""NumPy and Numba building blocks for source-specific peer benchmarking.

The public functions in this module keep money in integer cents through group
aggregation, use NaN for unobserved matrix cells, and treat unsupported peer
references as not evaluable. All standard deviations are population standard
deviations over provider-level charge-per-service observations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numba import float64, guvectorize

EPSILON = 1e-9
DEFAULT_MIN_PEERS = 5
INT64_MAX = np.iinfo(np.int64).max


@guvectorize(
    [(float64[:], float64[:], float64[:], float64[:])],
    "(n),(n),(n)->(n)",
    nopython=True,
)
def upcoding_divergence(values: np.ndarray, means: np.ndarray, stds: np.ndarray, out: np.ndarray) -> None:
    """Return standardized charge divergence for each core-dimension cell."""
    for i in range(values.size):
        if (
            np.isfinite(values[i])
            and np.isfinite(means[i])
            and np.isfinite(stds[i])
            and stds[i] > EPSILON
        ):
            out[i] = (values[i] - means[i]) / stds[i]
        else:
            out[i] = np.nan


def _finite_numeric(values: Any) -> np.ndarray:
    array = np.asarray(values)
    try:
        numeric = array.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise TypeError("Values must be numeric or nullable numeric values.") from exc
    return numeric


def _safe_int64(values: np.ndarray, *, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Convert integral, nonnegative values to int64 and return a valid mask."""
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    if raw.dtype.kind in "iu":
        if raw.dtype.kind == "u":
            valid = raw <= np.uint64(INT64_MAX)
        else:
            valid = raw >= 0
        converted = np.zeros(len(raw), dtype=np.int64)
        converted[valid] = raw[valid].astype(np.int64)
        return converted, valid
    numeric = _finite_numeric(raw)
    # Use a strict 2**63 bound because float(INT64_MAX) rounds up to 2**63.
    valid = np.isfinite(numeric) & (numeric >= 0) & (numeric < float(2**63))
    valid &= np.equal(numeric, np.floor(np.where(np.isfinite(numeric), numeric, 0.0)))
    if valid.any():
        converted = np.zeros(len(numeric), dtype=np.int64)
        converted[valid] = numeric[valid].astype(np.int64)
    else:
        converted = np.zeros(len(numeric), dtype=np.int64)
    return converted, valid


def _reduce_nonnegative_int64(values: np.ndarray, starts: np.ndarray, counts: np.ndarray, *, name: str) -> np.ndarray:
    """Reduce int64 groups, using Python integers only if overflow is possible."""
    group_max = np.maximum.reduceat(values, starts)
    could_overflow = counts > (INT64_MAX // np.maximum(group_max, 1))
    if not could_overflow.any():
        return np.add.reduceat(values, starts)
    exact = np.add.reduceat(values.astype(object), starts)
    if any(int(value) > INT64_MAX for value in exact):
        raise OverflowError(f"{name} group total exceeds signed int64 capacity.")
    return np.asarray(exact, dtype=np.int64)


def segmented_charge_aggregate(
    group_id: Any,
    billed_cents: Any,
    service_units: Any,
    *,
    valid_mask: Any | None = None,
) -> pd.DataFrame:
    """Aggregate line amounts and service units by arbitrary integer group IDs.

    Invalid or missing amounts, missing/nonpositive/nonintegral units, negative
    group IDs, and rows rejected by ``valid_mask`` are excluded. Empty inputs
    return a correctly typed empty frame. For nonempty inputs this performs a
    stable sort followed by ``np.add.reduceat``.
    """
    groups = np.asarray(group_id)
    if groups.ndim != 1:
        raise ValueError("group_id must be one-dimensional.")
    amounts, amount_valid = _safe_int64(billed_cents, name="billed_cents")
    units, units_valid = _safe_int64(service_units, name="service_units")
    if len(groups) != len(amounts) or len(groups) != len(units):
        raise ValueError("group_id, billed_cents, and service_units must have equal lengths.")
    try:
        group_numeric = groups.astype(np.int64, copy=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise TypeError("group_id must contain integer IDs.") from exc
    valid = (group_numeric >= 0) & amount_valid & units_valid & (units > 0)
    if valid_mask is not None:
        extra = np.asarray(valid_mask, dtype=bool)
        if extra.ndim != 1 or len(extra) != len(valid):
            raise ValueError("valid_mask must be one-dimensional and match the input length.")
        valid &= extra
    if not valid.any():
        return pd.DataFrame({
            "group_id": pd.Series(dtype="int64"),
            "total_billed_cents": pd.Series(dtype="int64"),
            "service_units": pd.Series(dtype="int64"),
            "line_count": pd.Series(dtype="int64"),
            "charge_per_service": pd.Series(dtype="float64"),
        })

    selected_groups = group_numeric[valid]
    selected_amounts = amounts[valid]
    selected_units = units[valid]
    order = np.argsort(selected_groups, kind="stable")
    sorted_groups = selected_groups[order]
    sorted_amounts = selected_amounts[order]
    sorted_units = selected_units[order]
    starts = np.r_[0, 1 + np.flatnonzero(sorted_groups[1:] != sorted_groups[:-1])].astype(np.int64)
    counts = np.diff(np.r_[starts, len(sorted_groups)]).astype(np.int64)
    unique_groups = sorted_groups[starts]
    amount_sums = _reduce_nonnegative_int64(sorted_amounts, starts, counts, name="billed_cents")
    unit_sums = _reduce_nonnegative_int64(sorted_units, starts, counts, name="service_units")
    charge_per_service = amount_sums.astype(np.float64) / (100.0 * unit_sums.astype(np.float64))
    return pd.DataFrame({
        "group_id": unique_groups.astype(np.int64, copy=False),
        "total_billed_cents": amount_sums,
        "service_units": unit_sums,
        "line_count": counts,
        "charge_per_service": charge_per_service,
    })


def provider_procedure_matrices(aggregates: pd.DataFrame) -> list[dict[str, Any]]:
    """Build sparse-aware dense matrices, one per specialty/year/setting stratum."""
    required = {
        "provider_id", "specialty", "service_year", "setting", "cpt_code",
        "total_billed_cents", "service_units", "line_count", "charge_per_service",
    }
    missing = sorted(required - set(aggregates.columns))
    if missing:
        raise ValueError(f"Provider/procedure aggregates are missing columns: {missing}")
    matrices: list[dict[str, Any]] = []
    strata = ["specialty", "service_year", "setting"]
    for stratum_values, group in aggregates.groupby(strata, sort=True, dropna=False):
        if not isinstance(stratum_values, tuple):
            stratum_values = (stratum_values,)
        provider_ids = np.asarray(sorted(group["provider_id"].astype(str).unique()), dtype="U")
        procedure_codes = np.asarray(sorted(group["cpt_code"].astype(str).unique()), dtype="U")
        row_index = {value: index for index, value in enumerate(provider_ids.tolist())}
        col_index = {value: index for index, value in enumerate(procedure_codes.tolist())}
        shape = (len(provider_ids), len(procedure_codes))
        charge = np.full(shape, np.nan, dtype=np.float64, order="C")
        total_amount = np.full(shape, np.nan, dtype=np.float64, order="C")
        service_units = np.full(shape, np.nan, dtype=np.float64, order="C")
        line_counts = np.full(shape, np.nan, dtype=np.float64, order="C")
        support = np.zeros(shape, dtype=bool, order="C")
        for row in group.itertuples(index=False):
            i = row_index[str(row.provider_id)]
            j = col_index[str(row.cpt_code)]
            support[i, j] = True
            charge[i, j] = float(row.charge_per_service)
            total_amount[i, j] = float(row.total_billed_cents) / 100.0
            service_units[i, j] = float(row.service_units)
            line_counts[i, j] = float(row.line_count)
        n_cells = int(charge.size)
        observed_cells = int(support.sum())
        matrices.append({
            "specialty": stratum_values[0],
            "service_year": int(stratum_values[1]),
            "setting": stratum_values[2],
            "provider_ids": provider_ids,
            "procedure_codes": procedure_codes,
            "provider_index": row_index,
            "procedure_index": col_index,
            "charge_per_service": charge,
            "total_billed_amount": total_amount,
            "service_units": service_units,
            "line_counts": line_counts,
            "support_mask": support,
            "shape": list(shape),
            "dtype": str(charge.dtype),
            "itemsize": int(charge.itemsize),
            "nbytes": int(charge.nbytes + total_amount.nbytes + service_units.nbytes + line_counts.nbytes + support.nbytes),
            "observed_cells": observed_cells,
            "missing_cells": n_cells - observed_cells,
            "density": float(observed_cells / n_cells) if n_cells else 0.0,
        })
    return matrices


def leave_one_provider_out_statistics(charge_matrix: Any) -> dict[str, np.ndarray]:
    """Calculate per-cell equal-weight leave-one-provider-out peer moments.

    Population variance is used. The centered-sum-of-squares update avoids
    subtracting two large raw second moments and remains stable for close peer
    values. A row without an observation does not remove a peer from the group.
    """
    values = np.asarray(charge_matrix, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("charge_matrix must be a two-dimensional array.")
    valid = np.isfinite(values)
    safe = np.where(valid, values, 0.0)
    total_count = valid.sum(axis=0).astype(np.int64)
    total_sum = safe.sum(axis=0, dtype=np.float64)
    mean_all = np.divide(total_sum, total_count, out=np.full(values.shape[1], np.nan), where=total_count > 0)
    centered = np.where(valid, values - mean_all[None, :], 0.0)
    m2_all = np.square(centered).sum(axis=0, dtype=np.float64)

    peer_count = total_count[None, :] - valid.astype(np.int64)
    peer_sum = total_sum[None, :] - safe
    peer_mean = np.divide(
        peer_sum,
        peer_count,
        out=np.full(values.shape, np.nan, dtype=np.float64),
        where=peer_count > 0,
    )
    delta = np.where(valid, values - mean_all[None, :], 0.0)
    n = total_count[None, :].astype(np.float64)
    denominator = np.maximum(n - 1.0, 1.0)
    removed_ss = np.square(delta) * np.divide(n, denominator, out=np.zeros_like(n), where=n > 1.0)
    m2_loo = np.where(valid, m2_all[None, :] - removed_ss, m2_all[None, :])
    variance = np.divide(
        np.maximum(m2_loo, 0.0),
        peer_count,
        out=np.full(values.shape, np.nan, dtype=np.float64),
        where=peer_count > 0,
    )
    std = np.sqrt(variance)
    return {
        "peer_count": peer_count,
        "peer_mean": peer_mean,
        "peer_variance": variance,
        "peer_std": std,
        "all_peer_count": np.broadcast_to(total_count, values.shape).copy(),
        "all_peer_mean": np.broadcast_to(mean_all, values.shape).copy(),
        "all_peer_variance": np.broadcast_to(
            np.divide(m2_all, total_count, out=np.full_like(m2_all, np.nan), where=total_count > 0),
            values.shape,
        ).copy(),
        "all_peer_std": np.broadcast_to(
            np.sqrt(np.divide(m2_all, total_count, out=np.full_like(m2_all, np.nan), where=total_count > 0)),
            values.shape,
        ).copy(),
    }


def numpy_divergence(values: Any, means: Any, stds: Any, *, supported: Any | None = None, epsilon: float = EPSILON) -> np.ndarray:
    """Broadcast standardized deviations using NumPy and return NaN if invalid."""
    value_array, mean_array, std_array = np.broadcast_arrays(
        _finite_numeric(values), _finite_numeric(means), _finite_numeric(stds)
    )
    valid = np.isfinite(value_array) & np.isfinite(mean_array) & np.isfinite(std_array) & (std_array > epsilon)
    if supported is not None:
        valid &= np.broadcast_to(np.asarray(supported, dtype=bool), valid.shape)
    result = np.full(valid.shape, np.nan, dtype=np.float64)
    np.divide(value_array - mean_array, std_array, out=result, where=valid)
    return result


def scalar_divergence(values: Any, means: Any, stds: Any, *, supported: Any | None = None, epsilon: float = EPSILON) -> np.ndarray:
    """Simple Python reference implementation for known-answer comparisons."""
    value_array, mean_array, std_array = np.broadcast_arrays(
        _finite_numeric(values), _finite_numeric(means), _finite_numeric(stds)
    )
    support_array = np.ones(value_array.shape, dtype=bool) if supported is None else np.broadcast_to(
        np.asarray(supported, dtype=bool), value_array.shape
    )
    result = np.full(value_array.shape, np.nan, dtype=np.float64)
    for index, (value, mean, std, allowed) in enumerate(zip(
        value_array.ravel(), mean_array.ravel(), std_array.ravel(), support_array.ravel()
    )):
        if allowed and np.isfinite(value) and np.isfinite(mean) and np.isfinite(std) and std > epsilon:
            result.ravel()[index] = (value - mean) / std
    return result


def numba_divergence(
    values: Any,
    means: Any,
    stds: Any,
    *,
    supported: Any | None = None,
    epsilon: float = EPSILON,
) -> np.ndarray:
    """Call the required generalized ufunc after masking unsupported cells."""
    if epsilon != EPSILON:
        raise ValueError(f"The compiled kernel uses the shared epsilon {EPSILON}; received {epsilon}.")
    value_array, mean_array, std_array = np.broadcast_arrays(
        _finite_numeric(values), _finite_numeric(means), _finite_numeric(stds)
    )
    valid = np.isfinite(value_array) & np.isfinite(mean_array) & np.isfinite(std_array) & (std_array > EPSILON)
    if supported is not None:
        valid &= np.broadcast_to(np.asarray(supported, dtype=bool), valid.shape)
    safe_values = np.ascontiguousarray(np.where(valid, value_array, np.nan), dtype=np.float64)
    safe_means = np.ascontiguousarray(np.where(valid, mean_array, np.nan), dtype=np.float64)
    safe_stds = np.ascontiguousarray(np.where(valid, std_array, np.nan), dtype=np.float64)
    return np.asarray(upcoding_divergence(safe_values, safe_means, safe_stds), dtype=np.float64)


def assert_reference_precedes_observation(reference_end: Any, observation_start: Any) -> None:
    """Raise if historical peer data reaches or passes the scored period."""
    reference = pd.Timestamp(reference_end)
    observation = pd.Timestamp(observation_start)
    if pd.isna(reference) or pd.isna(observation):
        raise ValueError("Reference end and observation start must both be known.")
    if reference >= observation:
        raise ValueError("Historical peer reference must end strictly before the observation period starts.")


def score_status(
    charge: Any,
    peer_count: Any,
    peer_mean: Any,
    peer_std: Any,
    *,
    supported: Any | None = None,
    min_peers: int = DEFAULT_MIN_PEERS,
    epsilon: float = EPSILON,
) -> dict[str, np.ndarray]:
    """Return z-scores, positive/absolute deviations, status and reason codes."""
    value_array, count_array, mean_array, std_array = np.broadcast_arrays(
        _finite_numeric(charge),
        np.asarray(peer_count, dtype=np.float64),
        _finite_numeric(peer_mean),
        _finite_numeric(peer_std),
    )
    valid_charge = np.isfinite(value_array)
    valid_ref = np.isfinite(count_array) & np.isfinite(mean_array) & np.isfinite(std_array)
    if supported is not None:
        valid_ref &= np.broadcast_to(np.asarray(supported, dtype=bool), valid_ref.shape)
    enough = count_array >= min_peers
    nonzero = std_array > epsilon
    evaluable = valid_charge & valid_ref & enough & nonzero
    z = numpy_divergence(value_array, mean_array, std_array, supported=evaluable, epsilon=epsilon)
    status = np.full(z.shape, "NO_OBSERVATION", dtype="U32")
    reason = np.full(z.shape, "MISSING_OR_INVALID_CHARGE", dtype="U32")
    status[valid_charge] = "NOT_EVALUABLE"
    reason[valid_charge & ~valid_ref] = "NO_PEER_REFERENCE"
    reason[valid_charge & valid_ref & ~enough] = "INSUFFICIENT_PEERS"
    reason[valid_charge & valid_ref & enough & ~nonzero] = "ZERO_OR_NEAR_ZERO_VARIANCE"
    reason[evaluable] = "SUPPORTED_REFERENCE"
    status[evaluable] = "EVALUABLE"
    return {
        "z_score": z,
        "positive_divergence_score": np.maximum(z, 0.0),
        "absolute_deviation_score": np.abs(z),
        "evaluation_status": status,
        "reason_code": reason,
        "evaluable_mask": evaluable,
    }


def scalar_reduceat_reference(group_id: Any, billed_cents: Any, service_units: Any) -> pd.DataFrame:
    """Small clear Python implementation used to verify the segmented kernel."""
    groups = np.asarray(group_id)
    amounts = _finite_numeric(billed_cents)
    units = _finite_numeric(service_units)
    rows: list[dict[str, float | int]] = []
    for key in sorted({int(value) for value in groups if int(value) >= 0}):
        selected = (groups == key) & np.isfinite(amounts) & np.isfinite(units) & (amounts >= 0) & (units > 0)
        selected &= np.equal(amounts, np.floor(np.where(np.isfinite(amounts), amounts, 0.0)))
        selected &= np.equal(units, np.floor(np.where(np.isfinite(units), units, 0.0)))
        if not selected.any():
            continue
        amount_total = sum(int(value) for value in amounts[selected])
        unit_total = sum(int(value) for value in units[selected])
        rows.append({
            "group_id": key,
            "total_billed_cents": amount_total,
            "service_units": unit_total,
            "line_count": int(selected.sum()),
            "charge_per_service": amount_total / (100.0 * unit_total),
        })
    return pd.DataFrame(rows, columns=[
        "group_id", "total_billed_cents", "service_units", "line_count", "charge_per_service"
    ])

