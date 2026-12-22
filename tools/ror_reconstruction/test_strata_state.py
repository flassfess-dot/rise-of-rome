"""Unit tests for strata_batch.state: transitions, best clip, guards. No GPU, no assets."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import strata_batch.state as state
from strata_batch.sources import ACCEPTABLE

GOOD = next(s for s in ACCEPTABLE if s != 'auxiliary')


def row(status='bad', timing=False, id='i1'):
    return dict(name='n', action='a', file='f', id=id, state=status, unknown_timing=timing)


def result(mean=.96, accepted=False, failed=(), geometry=True):
    return dict(mean=mean, accepted=accepted, minimum=mean, worst=mean, below_views=0,
                below_frames=0, failed=list(failed), pairs=1, geometry_checked=geometry, sha='s')


class Initial(unittest.TestCase):
    def test_statuses(self):
        self.assertEqual(state.initial(row(GOOD))['status'], 'queued')
        self.assertEqual(state.initial(row('auxiliary'))['status'], 'auxiliary')
        self.assertEqual(state.initial(row('bad'))['status'], 'blocked')
        job = state.initial(row(GOOD))
        self.assertEqual(job['attempts'], 0)
        self.assertEqual(job['history'], [])


class Accept(unittest.TestCase):
    def attempt(self, res, budget=3, unknown=False):
        job = state.initial(row(GOOD))
        job['unknown_timing'] = unknown
        state.accept_attempt(job, res, 'p1', 'out/x', budget)
        return job

    def test_accept_sets_status_and_path(self):
        job = self.attempt(result(.99, accepted=True))
        self.assertEqual(job['status'], 'accepted')
        self.assertEqual((job['path'], job['sha'], job['attempts']), ('out/x', 's', 1))
        self.assertIn('Проверены GLB', job['note'])

    def test_keeps_best_clip(self):
        job = self.attempt(result(.96))
        state.accept_attempt(job, result(.90), 'p2', 'out/y', 3)
        self.assertEqual((job['mean'], job['path'], job['best_profile']), (.96, 'out/x', 'p1'))
        self.assertEqual(job['attempts'], 2)
        self.assertEqual(job['status'], 'retry')

    def test_retry_below_rejected(self):
        self.assertEqual(self.attempt(result(.90), budget=3)['status'], 'retry')
        self.assertEqual(self.attempt(result(.90), budget=1)['status'], 'below')
        self.assertEqual(self.attempt(result(.97), budget=1)['status'], 'rejected')

    def test_unknown_timing_blocks_retry(self):
        job = self.attempt(result(.99, failed=['timing']), budget=3, unknown=True)
        self.assertEqual(job['status'], 'rejected')
        self.assertIn('Нет достоверной длительности кадра', job['note'])
        self.assertEqual(self.attempt(result(.99, failed=['timing']), budget=3)['status'], 'retry')


class Verified(unittest.TestCase):
    def test_unknown_timing_not_approved(self):
        res = result(.99, accepted=True)
        res.update(source='src', frames=[], checks={})
        with tempfile.TemporaryDirectory() as d, mock.patch.object(state, 'read', lambda p: res), \
                mock.patch.object(state, 'sha', lambda p: 's'), \
                mock.patch.object(state, 'assess', lambda *a: {'frames': [], 'checks': {}}), \
                mock.patch('numpy.load', lambda *a, **k: mock.Mock(tolist=lambda: [])):
            folder = Path(d)
            (folder / 'geometry.json').write_text('{}')
            (folder / 'khronos.json').write_text('{}')
            with self.assertRaises(ValueError):
                state.verified_result(folder, dict(row(GOOD, timing=True), sha256='src'))
            self.assertEqual(state.verified_result(folder, dict(row(GOOD), sha256='src'))['sha'], 's')


class Files(unittest.TestCase):
    def test_snapshot_restore(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(state, 'OUT', Path(d)), \
                mock.patch.object(state, 'report', lambda rows: 'html'):
            jobs = {'i1': state.initial(row(GOOD)), 'i2': state.initial(row('bad', id='i2')),
                    'i3': state.initial(row(GOOD, id='i3'))}
            stats = state.snapshot(jobs, 'run')
            self.assertEqual(stats['counts'], {'queued': 2, 'blocked': 1})
            self.assertFalse(stats['complete'])
            jobs['i1'].update(status='running', attempts=2)
            jobs['i2']['status'] = 'blocked'
            state.snapshot(jobs, 'run')
            restored = state.restore([row(GOOD), row('bad', id='i2'), row(GOOD, timing=True, id='i3')])
            self.assertEqual(restored['i1']['status'], 'retry')
            self.assertEqual(restored['i2']['status'], 'blocked')
            self.assertTrue(restored['i3']['unknown_timing'])
            self.assertTrue((Path(d) / 'status.json').is_file())


if __name__ == '__main__':
    unittest.main()
