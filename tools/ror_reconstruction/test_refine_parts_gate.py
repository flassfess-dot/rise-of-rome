"""Contract tests for refine_parts_gate.gate_masks (inspection-only gate)."""

import unittest
from unittest import mock

import numpy as np

import refine_parts_gate
from refine_parts_gate import gate_masks


def make_counts(ious, active=10, ref=100.0):
    """Build (tp, fp, fn) of shape (C, 32, 1); ref area identical across C."""
    tp = np.zeros((len(ious), 32, 1))
    fn = np.zeros_like(tp)
    tp[:, :active, 0] = ref * np.asarray(ious)
    fn[:, :active, 0] = ref - tp[:, :active, 0]
    return tp, np.zeros_like(tp), fn


class GateMasksTests(unittest.TestCase):
    def test_positive_is_eligible(self):
        out = gate_masks(*make_counts([[1.0] * 10, [0.5] * 10]))
        self.assertEqual(set(out), {"winner", "score", "margin", "views", "stable", "eligible"})
        self.assertEqual(out["winner"], 0)
        self.assertAlmostEqual(out["score"], 1.0)
        self.assertAlmostEqual(out["margin"], 0.5)
        self.assertEqual(out["views"], 10)
        self.assertTrue(out["stable"] and out["eligible"])
        self.assertEqual(
            [type(out[k]) for k in ("winner", "score", "margin", "views", "stable", "eligible")],
            [int, float, float, int, bool, bool],
        )

    def test_tie_has_zero_margin_and_is_ineligible(self):
        out = gate_masks(*make_counts([[1.0] * 10, [1.0] * 10]))
        self.assertEqual(out["winner"], 0)
        self.assertAlmostEqual(out["margin"], 0.0)
        self.assertTrue(out["stable"])
        self.assertFalse(out["eligible"])

    def test_unstable_is_excluded(self):
        ious = [[1.0] + [0.75] * 8 + [0.625], [0.75] * 10]
        out = gate_masks(*make_counts(ious))
        self.assertEqual(out["winner"], 0)
        self.assertAlmostEqual(out["score"], 0.7625)
        self.assertGreater(out["margin"], 1e-8)
        self.assertFalse(out["stable"])
        self.assertFalse(out["eligible"])

    def test_too_few_active_views_is_excluded(self):
        out = gate_masks(*make_counts([[1.0] * 10, [0.5] * 10]), min_views=11)
        self.assertEqual(out["views"], 10)
        self.assertTrue(out["stable"])
        self.assertFalse(out["eligible"])

    def test_threshold_boundary(self):
        tp, fp, fn = make_counts([[0.625] * 10, [0.5] * 10])
        self.assertTrue(gate_masks(tp, fp, fn, threshold=0.6)["eligible"])
        self.assertFalse(gate_masks(tp, fp, fn, threshold=0.7)["eligible"])

    def test_rank_masks_errors_propagate(self):
        tp, fp, fn = make_counts([[1.0] * 10, [0.5] * 10])
        with self.assertRaises(ValueError):
            gate_masks(tp, fp[:, :1, :], fn)
        with self.assertRaises(ValueError):
            gate_masks(tp[:1], fp[:1], fn[:1])

    def test_delegates_to_rank_masks(self):
        fake = {"winner": 1, "scores": [0.2, 0.9], "per_view": [[0.0] * 32] * 2,
                "leave_one_out": [1] * 32}
        args = make_counts([[1.0] * 10, [0.5] * 10])
        with mock.patch.object(refine_parts_gate, "rank_masks", return_value=fake):
            out = gate_masks(*args)
        self.assertEqual(out["winner"], 1)
        self.assertAlmostEqual(out["score"], 0.9)
        self.assertAlmostEqual(out["margin"], 0.7)
        self.assertTrue(out["stable"] and out["eligible"])
        with mock.patch.object(refine_parts_gate, "rank_masks", side_effect=ValueError("boom")):
            with self.assertRaises(ValueError):
                gate_masks(*args)

    def test_invalid_params_rejected(self):
        tp, fp, fn = make_counts([[1.0] * 10, [0.5] * 10])
        cases = [{"min_views": 0}, {"min_views": 33}, {"min_views": True}, {"threshold": -0.1},
                 {"threshold": 1.1}, {"threshold": float("nan")}, {"threshold": float("inf")}]
        for kwargs in cases:
            with self.assertRaises(ValueError):
                gate_masks(tp, fp, fn, **kwargs)
