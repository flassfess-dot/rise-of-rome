"""Contract tests for tools/ror_reconstruction/strata_gate.py (unittest, stdlib only).

Run with:  python -m unittest discover -s tools/ror_reconstruction
"""

import json
import math
import unittest

from strata_gate import assess

VIEWS = 32
REQUIRED_CHECKS = ("source", "export", "replay", "topology", "contacts", "timing", "rig")
RESULT_KEYS = {"accepted", "mean", "minimum", "worst", "below_views", "below_frames", "failed", "views"}


def checks_ok(**overrides):
    """All required gates true, plus any overrides."""
    checks = {name: True for name in REQUIRED_CHECKS}
    checks.update(overrides)
    return checks


def matrix_of(value, phases=4, rows=VIEWS):
    return [[float(value)] * phases for _ in range(rows)]


class AcceptedShapeTests(unittest.TestCase):
    def test_uniform_matrix_is_accepted(self):
        result = assess(matrix_of(1.0), 4, checks_ok())
        self.assertIsInstance(result, dict)
        self.assertTrue(RESULT_KEYS.issubset(result.keys()))
        self.assertIs(result["accepted"], True)
        self.assertEqual(result["failed"], [])
        self.assertIsInstance(result["mean"], float)
        self.assertIsInstance(result["minimum"], float)
        self.assertAlmostEqual(result["mean"], 1.0, places=12)
        self.assertAlmostEqual(result["minimum"], 1.0, places=12)
        self.assertEqual(result["worst"], [0, 0])
        self.assertEqual(result["below_views"], 0)
        self.assertEqual(result["below_frames"], 0)
        self.assertEqual(len(result["views"]), VIEWS)
        self.assertTrue(all(abs(view - 1.0) < 1e-12 for view in result["views"]))

    def test_tuple_matrix_and_tuple_rows_are_accepted(self):
        matrix = tuple(tuple([1.0] * 3) for _ in range(VIEWS))
        result = assess(matrix, 3, checks_ok())
        self.assertIs(result["accepted"], True)
        self.assertAlmostEqual(result["mean"], 1.0, places=12)

    def test_mixed_int_and_float_scores_are_accepted(self):
        rows = [[1, 1.0] for _ in range(VIEWS)]
        result = assess(rows, 2, checks_ok())
        self.assertIs(result["accepted"], True)
        self.assertAlmostEqual(result["mean"], 1.0, places=12)
        self.assertEqual(result["views"][0], result["views"][-1])

    def test_input_matrix_is_not_mutated(self):
        matrix = matrix_of(0.95, phases=4)
        snapshot = [list(row) for row in matrix]
        assess(matrix, 4, checks_ok())
        self.assertEqual(matrix, snapshot)


class ThresholdPrecisionTests(unittest.TestCase):
    def test_mean_exactly_at_threshold_is_stable(self):
        result = assess(matrix_of(0.95), 4, checks_ok(), threshold=0.95)
        self.assertGreaterEqual(result["mean"], 0.95)
        self.assertIs(result["accepted"], True)
        self.assertEqual(result["below_frames"], 0)
        self.assertEqual(result["below_views"], 0)

    def test_threshold_one_accepts_uniform_ones(self):
        result = assess(matrix_of(1.0), 4, checks_ok(), threshold=1.0)
        self.assertIs(result["accepted"], True)
        self.assertAlmostEqual(result["mean"], 1.0, places=12)

    def test_mean_just_below_threshold_is_rejected_without_rounding(self):
        matrix = matrix_of(0.94, phases=2)
        result = assess(matrix, 2, checks_ok(), threshold=0.95)
        self.assertAlmostEqual(result["mean"], 0.94, places=12)
        self.assertIs(result["accepted"], False)
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["below_frames"], VIEWS * 2)
        self.assertEqual(result["below_views"], VIEWS)

    def test_threshold_one_rejects_a_single_short_frame(self):
        rows = matrix_of(1.0, phases=4)
        rows[7] = [1.0, 1.0, 0.99, 1.0]
        result = assess(rows, 4, checks_ok(), threshold=1.0)
        self.assertIs(result["accepted"], False)
        self.assertEqual(result["below_frames"], 1)
        self.assertEqual(result["below_views"], 1)
        self.assertAlmostEqual(result["minimum"], 0.99, places=12)
        self.assertEqual(result["worst"], [7, 2])

    def test_weakened_or_out_of_range_thresholds_raise(self):
        matrix = matrix_of(1.0)
        bad_thresholds = [
            0.94,
            0.9,
            0.5,
            0.0,
            -0.1,
            -1.0,
            1.0000001,
            1.5,
            100.0,
            math.nan,
            math.inf,
            -math.inf,
            "0.95",
            None,
            [0.95],
        ]
        for threshold in bad_thresholds:
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    assess(matrix, 4, checks_ok(), threshold=threshold)


class CheckGateTests(unittest.TestCase):
    def test_all_checks_true_with_sufficient_mean_is_accepted(self):
        result = assess(matrix_of(0.96), 4, checks_ok())
        self.assertIs(result["accepted"], True)
        self.assertEqual(result["failed"], [])

    def test_false_check_rejects_and_lists_only_failed_names_sorted(self):
        result = assess(matrix_of(1.0), 4, checks_ok(replay=False, contacts=False))
        self.assertIs(result["accepted"], False)
        self.assertEqual(result["failed"], ["contacts", "replay"])
        self.assertAlmostEqual(result["mean"], 1.0, places=12)
        self.assertEqual(result["below_frames"], 0)

    def test_every_required_name_can_fail(self):
        for name in REQUIRED_CHECKS:
            with self.subTest(name=name):
                result = assess(matrix_of(1.0), 4, checks_ok(**{name: False}))
                self.assertIs(result["accepted"], False)
                self.assertEqual(result["failed"], [name])

    def test_low_mean_with_all_checks_true_is_rejected(self):
        rows = matrix_of(1.0, phases=4)
        rows[0] = [0.0] * 4
        result = assess(rows, 4, checks_ok(), threshold=0.98)
        self.assertAlmostEqual(result["mean"], 124.0 / 128.0, places=12)
        self.assertIs(result["accepted"], False)
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["below_frames"], 4)
        self.assertEqual(result["below_views"], 1)

    def test_missing_required_check_raises(self):
        matrix = matrix_of(1.0)
        for name in REQUIRED_CHECKS:
            with self.subTest(missing=name):
                checks = checks_ok()
                del checks[name]
                with self.assertRaises(ValueError):
                    assess(matrix, 4, checks)

    def test_non_boolean_check_values_raise(self):
        matrix = matrix_of(1.0)
        bad_values = [1, 0, "true", "false", None, [], {}, 0.0]
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    assess(matrix, 4, checks_ok(source=value))

    def test_non_dict_checks_raise(self):
        matrix = matrix_of(1.0)
        for checks in [None, [], "source", (), 4, {name: True for name in REQUIRED_CHECKS[:3]}]:
            with self.subTest(checks=checks):
                with self.assertRaises(ValueError):
                    assess(matrix, 4, checks)

    def test_extra_keys_are_allowed_and_never_listed_as_failed(self):
        result = assess(matrix_of(1.0), 4, checks_ok(debug=False, notes=None, extra=0))
        self.assertIs(result["accepted"], True)
        self.assertEqual(result["failed"], [])
        result = assess(matrix_of(1.0), 4, checks_ok(rig=False, debug=False))
        self.assertEqual(result["failed"], ["rig"])
        self.assertIs(result["accepted"], False)


class OutlierTests(unittest.TestCase):
    def test_single_outlier_is_counted_and_located(self):
        rows = matrix_of(1.0, phases=4)
        rows[5] = [1.0, 0.2, 1.0, 1.0]
        result = assess(rows, 4, checks_ok())
        self.assertEqual(result["below_frames"], 1)
        self.assertEqual(result["below_views"], 1)
        self.assertEqual(result["worst"], [5, 1])
        self.assertAlmostEqual(result["minimum"], 0.2, places=12)
        self.assertAlmostEqual(result["views"][5], 0.8, places=12)
        self.assertAlmostEqual(result["mean"], (128.0 - 0.8) / 128.0, places=12)
        self.assertIs(result["accepted"], True)

    def test_two_outliers_in_one_direction_count_once_as_a_view(self):
        rows = matrix_of(1.0, phases=4)
        rows[31] = [0.5, 0.5, 1.0, 1.0]
        result = assess(rows, 4, checks_ok())
        self.assertEqual(result["below_frames"], 2)
        self.assertEqual(result["below_views"], 1)
        self.assertEqual(result["worst"], [31, 0])
        self.assertAlmostEqual(result["views"][31], 0.75, places=12)

    def test_worst_prefers_first_row_major_minimum(self):
        rows = matrix_of(1.0, phases=3)
        rows[3] = [0.5, 1.0, 1.0]
        rows[10] = [0.5, 1.0, 1.0]
        result = assess(rows, 3, checks_ok())
        self.assertEqual(result["worst"], [3, 0])
        self.assertEqual(result["below_views"], 2)
        self.assertEqual(result["below_frames"], 2)

    def test_worst_reports_direction_and_phase_indices(self):
        rows = matrix_of(1.0, phases=6)
        rows[17] = [1.0, 1.0, 1.0, 1.0, 0.1, 1.0]
        result = assess(rows, 6, checks_ok())
        self.assertEqual(result["worst"], [17, 4])
        self.assertEqual(len(result["worst"]), 2)
        self.assertTrue(all(isinstance(index, int) for index in result["worst"]))

    def test_scores_equal_to_threshold_are_not_below(self):
        result = assess(matrix_of(0.95, phases=2), 2, checks_ok(), threshold=0.95)
        self.assertEqual(result["below_frames"], 0)
        self.assertEqual(result["below_views"], 0)
        self.assertEqual(result["minimum"], 0.95)


class MalformedInputTests(unittest.TestCase):
    def test_wrong_row_count_raises(self):
        for rows in (0, 1, 31, 33, 64):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    assess(matrix_of(1.0, phases=4, rows=rows), 4, checks_ok())

    def test_ragged_rows_raise(self):
        rows = matrix_of(1.0, phases=4)
        rows[4] = [1.0, 1.0, 1.0]
        with self.assertRaises(ValueError):
            assess(rows, 4, checks_ok())
        rows = matrix_of(1.0, phases=4)
        rows[9] = [1.0, 1.0, 1.0, 1.0, 1.0]
        with self.assertRaises(ValueError):
            assess(rows, 4, checks_ok())
        rows = [[], [], []] + matrix_of(1.0, phases=4, rows=29)
        with self.assertRaises(ValueError):
            assess(rows, 4, checks_ok())

    def test_non_sequence_matrix_raises(self):
        for matrix in [None, "matrix", 4, 4.0, {"0": [1.0]}, (row for row in matrix_of(1.0)), b"abc"]:
            with self.subTest(matrix=type(matrix).__name__):
                with self.assertRaises(ValueError):
                    assess(matrix, 4, checks_ok())

    def test_non_sequence_row_raises(self):
        for bad_row in [None, 1.0, "1.0", {"a": 1.0}, (1.0,)]:
            with self.subTest(bad_row=bad_row):
                rows = matrix_of(1.0, phases=4)
                rows[0] = bad_row
                with self.assertRaises(ValueError):
                    assess(rows, 4, checks_ok())

    def test_non_numeric_scores_raise(self):
        for bad_score in ["1.0", None, [], {}, object()]:
            with self.subTest(bad_score=bad_score):
                rows = matrix_of(1.0, phases=4)
                rows[2][1] = bad_score
                with self.assertRaises(ValueError):
                    assess(rows, 4, checks_ok())

    def test_bool_scores_raise(self):
        for bad_score in [True, False]:
            with self.subTest(bad_score=bad_score):
                rows = matrix_of(1.0, phases=4)
                rows[6][0] = bad_score
                with self.assertRaises(ValueError):
                    assess(rows, 4, checks_ok())

    def test_out_of_range_scores_raise(self):
        for bad_score in [-0.0001, -1.0, 1.0001, 1.5, 2.0, 100.0]:
            with self.subTest(bad_score=bad_score):
                rows = matrix_of(1.0, phases=4)
                rows[1][0] = bad_score
                with self.assertRaises(ValueError):
                    assess(rows, 4, checks_ok())

    def test_nonfinite_scores_raise(self):
        for bad_score in [math.nan, math.inf, -math.inf]:
            with self.subTest(bad_score=bad_score):
                rows = matrix_of(1.0, phases=4)
                rows[3][3] = bad_score
                with self.assertRaises(ValueError):
                    assess(rows, 4, checks_ok())

    def test_invalid_phases_raise(self):
        for phases in [0, -1, -4, 4.0, 2.5, "4", True, False, None, math.nan, math.inf, [], 32]:
            with self.subTest(phases=phases):
                with self.assertRaises(ValueError):
                    assess(matrix_of(1.0, phases=4), phases, checks_ok())

    def test_phases_mismatching_row_width_raises(self):
        with self.assertRaises(ValueError):
            assess(matrix_of(1.0, phases=4), 2, checks_ok())
        with self.assertRaises(ValueError):
            assess(matrix_of(1.0, phases=4), 6, checks_ok())

    def test_single_phase_matrix_is_supported(self):
        rows = [[0.95] for _ in range(VIEWS)]
        result = assess(rows, 1, checks_ok(), threshold=0.95)
        self.assertIs(result["accepted"], True)
        self.assertEqual(len(result["views"]), VIEWS)
        self.assertEqual(result["worst"], [0, 0])
        self.assertEqual(result["below_frames"], 0)

    def test_json_serializable_result(self):
        rows = matrix_of(0.95, phases=3)
        rows[0][1] = 0.4
        result = assess(rows, 3, checks_ok(replay=False, extra_key=1))
        text = json.dumps(result, sort_keys=True)
        self.assertEqual(json.loads(text), result)
        self.assertIsInstance(result["accepted"], bool)
        self.assertIsInstance(result["failed"], list)
        self.assertTrue(all(isinstance(name, str) for name in result["failed"]))
        self.assertEqual(len(result["views"]), VIEWS)
        self.assertTrue(all(isinstance(view, float) for view in result["views"]))


if __name__ == "__main__":
    unittest.main()
