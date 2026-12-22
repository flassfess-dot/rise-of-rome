import json
import unittest

import numpy as np

from strata_batch.pose_priors import key_phases, match_tail

VIEWS = 32


def painted(*pixels):
    m = np.zeros((4, 4), dtype=bool)
    for r, c in pixels:
        m[r, c] = True
    return m


def dot():
    return painted((2, 2))


class MatchTailTests(unittest.TestCase):
    def test_identical_views_are_reusable(self):
        m = dot()
        out = match_tail(np.stack([m] * VIEWS), np.stack([m] * VIEWS))
        self.assertEqual(set(out), {"views", "minimum", "mean", "reusable"})
        self.assertEqual(len(out["views"]), VIEWS)
        self.assertTrue(all(isinstance(v, float) for v in out["views"]))
        self.assertEqual(out["minimum"], 1.0)
        self.assertEqual(out["mean"], 1.0)
        self.assertTrue(out["reusable"])
        json.dumps(out)

    def test_single_weak_view_forces_reusable_false(self):
        ref = np.stack([painted((0, 0), (0, 1))] + [dot()] * (VIEWS - 1))
        rem = np.stack([painted((0, 1), (1, 1))] + [dot()] * (VIEWS - 1))
        out = match_tail(ref, rem)
        self.assertAlmostEqual(out["views"][0], 1.0 / 3.0)
        self.assertEqual(out["minimum"], 1.0 / 3.0)
        self.assertGreaterEqual(out["mean"], 0.95)
        self.assertFalse(out["reusable"])

    def test_low_mean_forces_reusable_false(self):
        a = painted((0, 0), (0, 1))
        b = painted((0, 0), (0, 1), (1, 0), (1, 1))
        out = match_tail(np.stack([a] * VIEWS), np.stack([b] * VIEWS))
        self.assertAlmostEqual(out["mean"], 0.5)
        self.assertLess(out["mean"], 0.95)
        self.assertFalse(out["reusable"])

    def test_empty_view_raises(self):
        empty = np.zeros((4, 4), dtype=bool)
        ref = np.stack([empty] + [dot()] * (VIEWS - 1))
        rem = np.stack([empty] + [dot()] * (VIEWS - 1))
        with self.assertRaises(ValueError):
            match_tail(ref, rem)

    def test_invalid_shapes_types_and_view_count(self):
        good = np.stack([dot()] * VIEWS)
        thin = np.stack([dot()] * (VIEWS - 1))
        cases = [(good, thin), (thin, thin), (good, good[:, :3]),
                 (good, good.astype(np.float32)), (good.astype(np.float32), good)]
        for ref, rem in cases:
            with self.assertRaises(ValueError):
                match_tail(ref, rem)


class KeyPhasesTests(unittest.TestCase):
    def phases(self):
        return np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [1.0, 0.0], [2.0, 0.0]])

    def test_single_frame(self):
        self.assertEqual(key_phases(np.zeros((1, 3))), [0])

    def test_peak_and_budget(self):
        self.assertEqual(key_phases(self.phases(), budget=3), [0, 2, 4])
        out = key_phases(self.phases())
        self.assertEqual(out, sorted(set(out)))
        self.assertEqual((out[0], out[-1], 2 in out, len(out)), (0, 4, True, 5))

    def test_truncates_to_budget(self):
        sig = np.linspace(0.0, 1.0, 20).reshape(10, 2)
        out = key_phases(sig, budget=4)
        self.assertEqual((len(out), out[0], out[-1]), (4, 0, 9))

    def test_deterministic(self):
        sig = np.array([[0.0, 3.0], [1.0, 0.0], [2.0, 1.0], [9.0, 9.0], [0.5, 0.5],
                        [4.0, 2.0], [3.0, 7.0], [1.5, 1.5], [8.0, 0.0], [2.5, 5.0]])
        self.assertEqual(key_phases(sig, budget=6), key_phases(sig, budget=6))

    def test_invalid_inputs(self):
        sig = np.zeros((4, 2))
        bad = [(sig, {"budget": 2}), (sig, {"budget": 3.5}), (sig, {"budget": True}),
               (np.zeros((0, 2)), {}), (np.zeros((4, 0)), {}),
               (np.array([[0.0, np.nan], [1.0, 2.0]]), {}),
               (np.array([[True, False], [True, True]]), {})]
        for arr, kw in bad:
            with self.assertRaises(ValueError):
                key_phases(arr, **kw)
