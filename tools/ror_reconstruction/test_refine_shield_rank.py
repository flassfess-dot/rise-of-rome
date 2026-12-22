"""Unit tests for refine_shield_rank.rank_masks (contract-level, no file IO)."""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from refine_shield_rank import rank_masks

VIEWS = 32


def make(C, F, entries):
    """Build (tp, fp, fn) of shape (C, 32, F); entries: (cand, view, frame, tp, fp, fn)."""
    tp = np.zeros((C, VIEWS, F))
    fp = np.zeros((C, VIEWS, F))
    fn = np.zeros((C, VIEWS, F))
    for c, v, f, t, p, n in entries:
        tp[c, v, f] = t
        fp[c, v, f] = p
        fn[c, v, f] = n
    return tp, fp, fn


class RankMasksTests(unittest.TestCase):
    def test_valid_scores_winner_per_view_and_jackknife(self):
        # Counts split across frames must be summed per view first.
        # cand0: view0 ref=10 iou=6/12=0.5; view1 ref=20 iou=0; view2 ref=0 ignored (fp>0).
        # cand1: view0 iou=5/13; view1 iou=1; view2 ignored.
        tp, fp, fn = make(2, 2, [
            (0, 0, 0, 3, 1, 2), (0, 0, 1, 3, 1, 2),
            (0, 1, 0, 0, 5, 10), (0, 1, 1, 0, 5, 10),
            (0, 2, 0, 0, 5, 0), (0, 2, 1, 0, 5, 0),
            (1, 0, 0, 3, 1, 2), (1, 0, 1, 2, 2, 3),
            (1, 1, 0, 10, 0, 0), (1, 1, 1, 10, 0, 0),
            (1, 2, 0, 0, 7, 0),
        ])
        out = rank_masks(tp, fp, fn)
        self.assertEqual(set(out.keys()), {"winner", "scores", "per_view", "leave_one_out"})
        self.assertIsInstance(out["scores"], list)
        self.assertIsInstance(out["per_view"], list)
        self.assertIsInstance(out["leave_one_out"], list)
        self.assertIs(type(out["winner"]), int)
        self.assertEqual(out["winner"], 1)
        self.assertEqual(len(out["scores"]), 2)
        self.assertAlmostEqual(out["scores"][0], 0.25)  # fp on ignored view must not count
        self.assertAlmostEqual(out["scores"][1], (5.0 / 13.0 + 1.0) / 2.0)
        self.assertEqual(len(out["per_view"]), 2)
        self.assertEqual(len(out["per_view"][0]), VIEWS)
        self.assertAlmostEqual(out["per_view"][0][0], 0.5)
        self.assertEqual(out["per_view"][0][1], 0.0)
        self.assertEqual(out["per_view"][0][2], 0.0)
        self.assertAlmostEqual(out["per_view"][1][0], 5.0 / 13.0)
        self.assertEqual(out["per_view"][1][1], 1.0)
        self.assertEqual(len(out["leave_one_out"]), VIEWS)
        self.assertIs(type(out["leave_one_out"][0]), int)
        # drop view0 -> cand1 wins; drop view1 -> cand0 wins (jackknife flips winner);
        # dropping ignored views keeps the full winner.
        self.assertEqual(out["leave_one_out"][:3], [1, 0, 1])
        self.assertEqual(out["leave_one_out"][3:], [1] * (VIEWS - 3))
        self.assertEqual(json.loads(json.dumps(out))["winner"], 1)

    def test_equal_weight_mean_of_views_not_pooled_counts(self):
        # Big-ref view0: cand0 iou 0.1, cand1 iou 0.05. Small-ref view1: cand0 0.0, cand1 1.0.
        # Mean of view IoUs -> cand1 (0.525) wins; pooled counts would pick cand0.
        tp, fp, fn = make(2, 1, [
            (0, 0, 0, 100, 0, 900), (0, 1, 0, 0, 0, 1),
            (1, 0, 0, 50, 0, 950), (1, 1, 0, 1, 0, 0),
        ])
        out = rank_masks(tp, fp, fn)
        self.assertEqual(out["winner"], 1)
        self.assertAlmostEqual(out["scores"][0], 0.05)
        self.assertAlmostEqual(out["scores"][1], 0.525)

    def test_tie_prefers_first_and_empty_active_set_keeps_winner(self):
        tp, fp, fn = make(2, 1, [(0, 0, 0, 5, 5, 5), (1, 0, 0, 5, 5, 5)])
        out = rank_masks(tp, fp, fn)
        self.assertEqual(out["winner"], 0)
        self.assertAlmostEqual(out["scores"][0], out["scores"][1])
        self.assertEqual(out["scores"][0], 5.0 / 15.0)
        # Excluding the only active view leaves nothing -> original winner.
        self.assertEqual(out["leave_one_out"], [0] * VIEWS)

    def test_single_candidate(self):
        tp, fp, fn = make(1, 1, [(0, 0, 0, 2, 1, 1)])
        out = rank_masks(tp, fp, fn)
        self.assertEqual(out["winner"], 0)
        self.assertAlmostEqual(out["scores"][0], 0.5)
        self.assertEqual(out["per_view"][0][0], 0.5)
        self.assertEqual(out["leave_one_out"], [0] * VIEWS)

    def test_reference_mismatch_across_candidates_rejected(self):
        tp, fp, fn = make(2, 1, [(0, 0, 0, 5, 1, 5), (1, 0, 0, 5, 1, 6)])
        with self.assertRaises(ValueError):
            rank_masks(tp, fp, fn)

    def test_invalid_shapes_rejected(self):
        good = make(2, 2, [(0, 0, 0, 1, 0, 1)])
        cases = [
            make(0, 2, []),                      # C < 1
            make(2, 0, []),                      # F < 1
            (np.zeros((2, 31, 2)),) * 3,         # views != 32
            (np.zeros((2, 32)),) * 3,            # not 3-D
            (good[0], np.zeros((3, 32, 2)), good[2]),  # shape mismatch among arrays
        ]
        for tp, fp, fn in cases:
            with self.assertRaises(ValueError):
                rank_masks(tp, fp, fn)

    def test_invalid_counts_rejected(self):
        for bad in (-1.0, np.nan, np.inf):
            tp, fp, fn = make(1, 1, [(0, 0, 0, bad, 0, 0)])
            with self.assertRaises(ValueError):
                rank_masks(tp, fp, fn)

    def test_no_reference_anywhere_rejected(self):
        tp, fp, fn = make(1, 2, [(0, 0, 0, 0, 5, 0), (0, 0, 1, 0, 5, 0)])
        with self.assertRaises(ValueError):
            rank_masks(tp, fp, fn)


if __name__ == "__main__":
    unittest.main()
