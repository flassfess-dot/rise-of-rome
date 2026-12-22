"""Focused unittest checks for event-motion helpers: rigid rotation recovery,
signature shape, phase selection and fall-path rotations."""
import unittest

import numpy as np

import strata_batch.events as events
import strata_batch.weapon as weapon


def cloud(rng, n=240, stretch=(1., 1., 1.)):
    return rng.uniform(-1., 1., (n, 3)) * np.asarray(stretch)


def proper_rotation(rng):
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1.
    return q


class TestEventMotion(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.points = cloud(self.rng)

    def test_rotation_fit_recovers_row_vector_rigid_motion(self):
        q = proper_rotation(self.rng)
        dst = self.points @ q + self.rng.uniform(-4., 4., 3)
        fit = weapon.rotation_fit(self.points, dst)
        self.assertTrue(np.allclose(fit.T @ fit, np.eye(3), atol=1e-9))
        self.assertAlmostEqual(np.linalg.det(fit), 1., places=9)
        moved = (self.points - self.points.mean(0)) @ fit + dst.mean(0)
        self.assertLess(float(np.abs(moved - dst).max()), 1e-7)
        self.assertTrue(np.allclose(fit, q, atol=1e-7))

    def test_signature_shape_is_not_hardcoded(self):
        clouds = [cloud(self.rng) for _ in range(3)]
        sigs = events.signatures(clouds)
        self.assertEqual(sigs.shape[0], len(clouds))
        self.assertEqual(sigs.shape[1], events.signatures([clouds[0]]).shape[1])
        self.assertTrue(np.isfinite(sigs).all())

    def test_key_phases_picks_biggest_extension(self):
        clouds = [cloud(self.rng) for _ in range(5)]
        clouds[3] *= 20.  # far largest extent in every direction
        keys = list(events.key_phases(events.signatures(clouds), 3))
        self.assertIn(3, keys)
        self.assertTrue(all(0 <= int(k) < len(clouds) for k in keys))

    def test_fall_path_endpoints_stay_in_so3(self):
        clouds = [cloud(self.rng, stretch=(1., 1., z)) for z in (3., 1.5, .6, .12)]
        keys = list(range(len(clouds)))  # full endpoints: vertical start, horizontal end
        rots = events.fall_path(clouds[0], clouds, keys, 'tumble')
        self.assertEqual(rots.shape, (len(clouds), 3, 3))
        for r in rots:
            self.assertTrue(np.isfinite(r).all())
            self.assertTrue(np.allclose(r.T @ r, np.eye(3), atol=1e-9))
            self.assertAlmostEqual(np.linalg.det(r), 1., places=9)


if __name__ == '__main__':
    unittest.main()
