"""Known-answer tests for the Unit III NumPy and Numba primitives."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from payer_audit.vectorized import (  # noqa: E402
    DEFAULT_MIN_PEERS,
    EPSILON,
    assert_reference_precedes_observation,
    leave_one_provider_out_statistics,
    numba_divergence,
    numpy_divergence,
    scalar_divergence,
    score_status,
    segmented_charge_aggregate,
)


class SegmentedAggregationTests(unittest.TestCase):
    def test_empty_input_returns_typed_empty_result(self) -> None:
        result = segmented_charge_aggregate([], [], [])
        self.assertTrue(result.empty)
        self.assertEqual(str(result["total_billed_cents"].dtype), "int64")
        self.assertEqual(str(result["charge_per_service"].dtype), "float64")

    def test_unsorted_ids_repeated_groups_and_units_are_reduced_exactly(self) -> None:
        result = segmented_charge_aggregate(
            [2, 0, 2, 1, 0, 1],
            np.array([100, 200, 300, 400, 500, 600], dtype=np.int64),
            np.array([1, 2, 3, 1, 1, 2], dtype=np.int16),
        ).set_index("group_id")
        self.assertEqual(result.loc[0, "total_billed_cents"], 700)
        self.assertEqual(result.loc[0, "service_units"], 3)
        self.assertEqual(result.loc[0, "line_count"], 2)
        self.assertAlmostEqual(result.loc[0, "charge_per_service"], 700 / 300)
        self.assertEqual(result.loc[1, "total_billed_cents"], 1000)
        self.assertEqual(result.loc[2, "total_billed_cents"], 400)

    def test_missing_amounts_invalid_denominators_and_negative_group_ids_are_excluded(self) -> None:
        result = segmented_charge_aggregate(
            [0, 0, 1, 2, -1],
            np.array([100, np.nan, 200, 300, 999], dtype=np.float64),
            np.array([1, 2, 0, np.nan, 1], dtype=np.float64),
        )
        self.assertEqual(result.to_dict(orient="records"), [{
            "group_id": 0, "total_billed_cents": 100, "service_units": 1,
            "line_count": 1, "charge_per_service": 1.0,
        }])

    def test_explicit_valid_mask_excludes_missing_value_rows(self) -> None:
        result = segmented_charge_aggregate([0, 0], [100, 200], [1, 1], valid_mask=[True, False])
        self.assertEqual(int(result.loc[0, "total_billed_cents"]), 100)

    def test_int64_overflow_is_detected_instead_of_wrapping(self) -> None:
        with self.assertRaisesRegex(OverflowError, "exceeds signed int64"):
            segmented_charge_aggregate(
                [0, 0], np.array([np.iinfo(np.int64).max, 1], dtype=np.int64), [1, 1]
            )

    def test_reduceat_aggregates_match_pandas_groupby(self) -> None:
        groups = np.array([3, 0, 3, 1, 0, 1, 3, 1], dtype=np.int64)
        cents = np.array([900, 100, 300, 250, 200, 750, 600, 100], dtype=np.int64)
        units = np.array([3, 1, 1, 2, 2, 3, 2, 1], dtype=np.int64)
        actual = segmented_charge_aggregate(groups, cents, units).set_index("group_id")
        expected = pd.DataFrame({"group_id": groups, "cents": cents, "units": units}).groupby(
            "group_id", sort=True
        ).agg(total_billed_cents=("cents", "sum"), service_units=("units", "sum"), line_count=("cents", "size"))
        expected["charge_per_service"] = expected["total_billed_cents"] / (100 * expected["service_units"])
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, atol=1e-12, rtol=0)


class PeerStatisticTests(unittest.TestCase):
    def test_leave_one_out_excludes_audited_provider_and_keeps_missing_cell(self) -> None:
        matrix = np.array([
            [10.0, 20.0], [20.0, 30.0], [30.0, 40.0],
            [np.nan, 50.0], [40.0, 60.0], [50.0, 70.0],
        ])
        stats = leave_one_provider_out_statistics(matrix)
        self.assertEqual(stats["peer_count"][0, 0], 4)
        self.assertAlmostEqual(stats["peer_mean"][0, 0], 35.0)
        self.assertAlmostEqual(stats["peer_std"][0, 0], np.sqrt(125.0))
        self.assertEqual(stats["peer_count"][3, 0], 5)
        self.assertAlmostEqual(stats["peer_mean"][3, 0], 30.0)
        self.assertFalse(np.isnan(stats["peer_mean"][0, 1]))

    def test_minimum_peer_support_and_zero_variance_return_not_evaluable(self) -> None:
        scores = score_status(
            np.array([120.0, 120.0, np.nan]),
            np.array([4, 5, 8]),
            np.array([100.0, 100.0, 100.0]),
            np.array([10.0, 0.0, 10.0]),
            min_peers=DEFAULT_MIN_PEERS,
        )
        self.assertEqual(scores["evaluation_status"].tolist(), ["NOT_EVALUABLE", "NOT_EVALUABLE", "NO_OBSERVATION"])
        self.assertEqual(scores["reason_code"].tolist(), ["INSUFFICIENT_PEERS", "ZERO_OR_NEAR_ZERO_VARIANCE", "MISSING_OR_INVALID_CHARGE"])
        self.assertTrue(np.isnan(scores["z_score"]).all())

    def test_reference_cutoff_must_strictly_precede_observation(self) -> None:
        assert_reference_precedes_observation("2025-05-31", "2025-06-01")
        with self.assertRaisesRegex(ValueError, "strictly before"):
            assert_reference_precedes_observation("2025-06-01", "2025-06-01")
        with self.assertRaisesRegex(ValueError, "strictly before"):
            assert_reference_precedes_observation("2025-07-01", "2025-06-01")
        with self.assertRaisesRegex(ValueError, "must both be known"):
            assert_reference_precedes_observation(None, "2025-06-01")


class DivergenceKernelTests(unittest.TestCase):
    def test_scalar_numpy_and_numba_match_with_masks_nans_and_zero_variance(self) -> None:
        values = np.array([[3.0, 5.0, np.nan], [7.0, 9.0, 4.0]])
        means = np.array([[1.0, 1.0, 2.0]])
        stds = np.array([[2.0, 0.0, 1.0]])
        supported = np.array([[True, True, False], [True, True, True]])
        scalar = scalar_divergence(values, means, stds, supported=supported)
        numpy = numpy_divergence(values, means, stds, supported=supported)
        numba = numba_divergence(values, means, stds, supported=supported)
        self.assertEqual(numba.shape, values.shape)
        np.testing.assert_allclose(scalar, numpy, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(numba, numpy, rtol=1e-12, atol=1e-12, equal_nan=True)
        self.assertTrue(np.isnan(numba[0, 1]))
        self.assertTrue(np.isnan(numba[0, 2]))
        self.assertEqual(numba[1, 0], 3.0)

    def test_broadcasting_shape_dtype_and_memory_layout(self) -> None:
        values = np.arange(12, dtype=np.float64).reshape(3, 4)
        means = np.arange(4, dtype=np.float64)[None, :]
        stds = np.full((1, 4), 2.0, dtype=np.float64)
        c_order = np.ascontiguousarray(values)
        f_order = np.asfortranarray(values)
        c_result = numba_divergence(c_order, means, stds)
        f_result = numba_divergence(f_order, means, stds)
        self.assertEqual(c_result.shape, (3, 4))
        self.assertEqual(c_order.dtype, np.dtype("float64"))
        self.assertEqual(c_order.itemsize, 8)
        self.assertTrue(c_order.flags.c_contiguous)
        self.assertTrue(f_order.flags.f_contiguous)
        self.assertNotEqual(c_order.strides, f_order.strides)
        np.testing.assert_array_equal(c_result, f_result)
        self.assertEqual(EPSILON, 1e-9)

    def test_safe_rolling_view_shares_memory_and_excludes_target_period(self) -> None:
        from numpy.lib.stride_tricks import sliding_window_view

        counts = np.array([1, 3, 5, 100, 7], dtype=np.int64)
        windows = sliding_window_view(counts, 4)
        prior = windows[:, :-1]
        np.testing.assert_array_equal(prior[1], [3, 5, 100])
        np.testing.assert_array_equal(windows[:, -1], [100, 7])
        self.assertTrue(np.shares_memory(windows, counts))
        self.assertFalse(windows.flags.writeable)


if __name__ == "__main__":
    unittest.main()
