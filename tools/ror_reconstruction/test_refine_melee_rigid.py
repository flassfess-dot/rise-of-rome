"""Contract tests for the pure-numpy rigid motion validator.

Covers: exact rigid fits (row-vector convention), coplanar noncollinear
point sets, a scaled tetrahedron with analytically known residuals,
orientation-reversing (mirrored) frames, and malformed input rejection.
Only numpy is used; no I/O, no external dependencies.
"""

import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from refine_melee_rigid import motion_report

TOL = 1e-9


def rot_z_90():
    return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def apply_rigid(points, rotation, translation):
    """Row-vector convention: p' = p @ R + t."""
    return np.asarray(points, dtype=np.float64) @ np.asarray(rotation, dtype=np.float64) \
        + np.asarray(translation, dtype=np.float64)


class TestExactRigidFits(unittest.TestCase):
    def test_pure_rigid_motion_gives_zero_residuals(self):
        rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        frame = apply_rigid(rest, rot_z_90(), [5.0, -2.0, 7.0])
        poses = np.stack([frame, frame])
        report = motion_report(rest, poses)
        self.assertIsInstance(report, dict)
        self.assertLess(report["max_error"], TOL)
        self.assertLess(report["rms_error"], TOL)
        self.assertGreaterEqual(report["max_error"], report["rms_error"])
        self.assertEqual(report["worst_frame"], 0)
        self.assertIsInstance(report["worst_vertex"], int)

    def test_report_fields_are_json_serializable(self):
        rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        frame = apply_rigid(rest, rot_z_90(), [1.0, 2.0, 3.0])
        poses = np.stack([frame, frame])
        report = motion_report(rest, poses)
        for key in ("max_error", "rms_error", "worst_frame", "worst_vertex"):
            self.assertIn(key, report)
        self.assertIsInstance(report["max_error"], float)
        self.assertIsInstance(report["rms_error"], float)
        self.assertIsInstance(report["worst_frame"], int)
        self.assertIsInstance(report["worst_vertex"], int)
        json.loads(json.dumps(report))

    def test_coplanar_noncollinear_points_fit(self):
        rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 1.0, 0.0]])
        frame = apply_rigid(rest, rot_z_90(), [4.0, -3.0, 0.0])
        poses = np.stack([frame, frame])
        report = motion_report(rest, poses)
        self.assertLess(report["max_error"], TOL)
        self.assertLess(report["rms_error"], TOL)


class TestScaledTetrahedronKnownError(unittest.TestCase):
    def test_uniform_scale_produces_exact_analytic_residuals(self):
        rest = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 12.0]])
        frame0 = apply_rigid(rest, rot_z_90(), [10.0, 0.0, -1.0])
        scale = 2.0
        frame1 = scale * rest  # pure dilation about the origin
        poses = np.stack([frame0, frame1])
        report = motion_report(rest, poses)

        centered = rest - rest.mean(axis=0)
        norms = np.linalg.norm(centered, axis=1)
        expected_max = (scale - 1.0) * norms.max()
        expected_rms = np.sqrt(((scale - 1.0) ** 2 * (norms ** 2).sum()) / (2 * len(rest)))

        self.assertAlmostEqual(report["max_error"], expected_max, delta=1e-6)
        self.assertAlmostEqual(report["rms_error"], expected_rms, delta=1e-6)
        self.assertEqual(report["worst_frame"], 1)
        self.assertEqual(report["worst_vertex"], int(np.argmax(norms)))
        self.assertGreater(report["max_error"], 1.0)


class TestReflectedFrames(unittest.TestCase):
    def test_mirror_of_asymmetric_points_is_not_orientation_preserving(self):
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0],
                           [1.5, 0.5, -1.0]])
        mirror = apply_rigid(points, np.diag([-1.0, 1.0, 1.0]), np.zeros(3))
        poses = np.stack([mirror, mirror])
        report = motion_report(points, poses)
        self.assertGreater(report["max_error"], 1e-6)
        self.assertGreater(report["rms_error"], 0.0)
        self.assertGreaterEqual(report["max_error"], report["rms_error"])
        self.assertEqual(report["worst_frame"], 0)
        self.assertTrue(0 <= report["worst_vertex"] < len(points))


class TestMalformedInputs(unittest.TestCase):
    def test_rejects_bad_shapes_and_non_finite_values(self):
        good_rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        good_frame = apply_rigid(good_rest, rot_z_90(), [1.0, 1.0, 1.0])

        cases = [
            ("rest too few points", np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
             np.stack([good_frame, good_frame])),
            ("rest not 2-D", np.zeros((3,)), np.stack([good_frame, good_frame])),
            ("rest too many dims", np.zeros((2, 3, 3)), np.stack([good_frame, good_frame])),
            ("poses missing frame axis", np.zeros((4, 3)), np.zeros((4, 3))),
            ("poses too many dims", np.zeros((3, 3)), np.zeros((2, 3, 3, 3))),
            ("N mismatch between rest and poses", np.zeros((3, 3)), np.zeros((2, 4, 3))),
        ]
        for name, rest, poses in cases:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    motion_report(rest, poses)

    def test_rejects_non_finite_values(self):
        good_rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        good_frame = apply_rigid(good_rest, rot_z_90(), [1.0, 1.0, 1.0])
        poses = np.stack([good_frame, good_frame])

        nan_rest = good_rest.copy()
        nan_rest[1, 0] = np.nan
        with self.assertRaises(ValueError):
            motion_report(nan_rest, poses)

        inf_poses = poses.copy()
        inf_poses[0, 2, 1] = np.inf
        with self.assertRaises(ValueError):
            motion_report(good_rest, inf_poses)

    def test_rejects_collinear_rest(self):
        rest = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        frame = apply_rigid(rest, rot_z_90(), [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            motion_report(rest, np.stack([frame, frame]))

    def test_rejects_any_collinear_pose(self):
        rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        good_frame = apply_rigid(rest, rot_z_90(), [2.0, 2.0, 2.0])
        collinear = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]])
        poses = np.stack([good_frame, collinear])
        with self.assertRaises(ValueError):
            motion_report(rest, poses)


if __name__ == "__main__":
    unittest.main()
