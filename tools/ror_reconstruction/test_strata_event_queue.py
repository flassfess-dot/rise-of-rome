"""Queue-only tests: mocked donor links, artificial rows, no disk or server."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

from strata_batch import run


def row(key, action, name='hero'):
    return dict(id=key, name=name, model_sha='mesh-1', variant='', action=action, state='registered')


def job(status='retry', attempts=1, sha='a1'):
    return dict(status=status, attempts=attempts, history=[], sha=sha)


DEAD, REMAINS = row('d1', 'death'), row('r1', 'decay')
DONOR = dict(id='d1', action='death', confidence=0.8, accepted=True)


class EventQueueTest(unittest.TestCase):
    def refresh(self, rows, jobs, shas=('s1',)):
        links = [dict(DONOR, sha=sha) for sha in shas]
        with patch('strata_batch.links.source_link', side_effect=links):
            run.update_dependencies(rows, jobs)

    def test_decay_cannot_run_before_a_death_source(self):
        jobs = {'r1': job()}
        self.refresh([dict(REMAINS, name='lonely')], jobs)
        self.assertEqual(jobs['r1']['status'], 'blocked')
        self.assertFalse(run.schedulable(REMAINS, jobs['r1']))

    def test_obsolete_pending_plan_is_superseded(self):
        jobs = {'d1': job(), 'r1': job()}
        jobs['r1']['pending'] = {'profile': 'replay', 'stale': True}
        self.refresh([DEAD, REMAINS], jobs)
        self.assertTrue(jobs['r1']['events_v2'])
        self.assertEqual(jobs['r1']['superseded'][0]['stale'], True)
        self.assertEqual(jobs['r1']['pending']['profile'], 'terminal')

    def test_automatic_terminal_when_donor_present(self):
        jobs = {'d1': job(), 'r1': job()}
        self.refresh([DEAD, REMAINS], jobs)
        self.assertEqual(jobs['r1']['status'], 'retry')
        self.assertEqual(jobs['r1']['pending']['profile'], 'terminal')
        self.assertEqual(jobs['r1']['prior']['sha'], 's1')
        self.assertTrue(run.schedulable(REMAINS, jobs['r1']))

    def test_no_second_terminal_when_tail_sha_matches(self):
        jobs = {'d1': job(), 'r1': job()}
        jobs['r1']['tail_sha'] = 's1'
        self.refresh([DEAD, REMAINS], jobs)
        self.assertNotIn('pending', jobs['r1'])
        self.assertEqual(jobs['r1']['prior']['sha'], 's1')

    def test_new_version_when_donor_attempts_and_sha_change(self):
        jobs = {'d1': job(), 'r1': job()}
        jobs['r1']['tail_sha'] = 's1'
        self.refresh([DEAD, REMAINS], jobs, shas=('s1',))
        jobs['d1'].update(attempts=2, sha='s2')
        self.refresh([DEAD, REMAINS], jobs, shas=('s2',))
        self.assertEqual(jobs['r1']['parent_version'], ['d1', 2, 's2'])
        self.assertEqual(jobs['r1']['prior']['sha'], 's2')
        self.assertEqual(jobs['r1']['pending']['death']['sha'], 's2')

    def test_accepted_job_is_never_touched(self):
        jobs = {'d1': job(), 'r1': job('accepted')}
        before = dict(jobs['r1'])
        self.refresh([DEAD, REMAINS], jobs)
        self.assertEqual(jobs['r1'], before)
        self.assertNotIn('pending', jobs['r1'])


if __name__ == '__main__':
    unittest.main()
