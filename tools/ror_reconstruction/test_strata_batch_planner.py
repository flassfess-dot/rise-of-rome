import unittest
from unittest import mock

import strata_batch.planner as planner


def row(**over):
    base = dict(name='u', action='walk', group='g', mode='m', frames=2, count=32, ms=10, original=False)
    base.update(over)
    return base


class Options(unittest.TestCase):
    def test_base_set(self):
        self.assertEqual(planner.options(row(), []), ['neutral', 'rigid', 'track', 'reach', 'guard'])

    def test_original_set(self):
        self.assertEqual(planner.options(row(original=True), []), ['precision', 'detail', 'guard'])

    def test_death_action_fronts_fall(self):
        self.assertEqual(planner.options(row(action='death'), [])[0], 'fall')

    def test_single_frame_fronts_anchor_then_fall(self):
        self.assertEqual(planner.options(row(action='decay', frames=1), [])[:2], ['anchor', 'fall'])

    def test_history_never_repeated(self):
        self.assertEqual(planner.options(row(), [{'profile': 'track'}, {'profile': 'guard'}]),
                         ['neutral', 'rigid', 'reach'])

    def test_mean_history_adds_detail_precision(self):
        self.assertEqual(planner.options(row(), [{'profile': 'run-mean', 'mean': .84}]),
                         ['neutral', 'rigid', 'track', 'reach', 'guard', 'detail', 'precision'])


class Propose(unittest.TestCase):
    def test_first_pass_is_planner_without_critic(self):
        with mock.patch.object(planner, 'choose', return_value={'profile': 'track'}) as choose:
            reply = planner.propose((row(), [], {'iou': .4}))
        self.assertFalse(choose.call_args.kwargs['critic'])
        self.assertEqual(reply['role'], 'planner')
        self.assertEqual(reply['source'], 'strata-local-team')

    def test_retry_is_critic_with_last_six_summary_only(self):
        history = [{'profile': 'p%d' % i, 'mean': .5} for i in range(7)]
        with mock.patch.object(planner, 'choose', return_value={'profile': 'guard'}) as choose:
            planner.propose((row(), history, {'iou': .8}))
        args, kwargs = choose.call_args
        summary, names = args
        self.assertTrue(kwargs['critic'])
        self.assertIs(kwargs['send'], planner.local_send)
        self.assertEqual(names, ['neutral', 'rigid', 'track', 'reach', 'guard', 'detail', 'precision'])
        self.assertEqual(summary['previous'], history[-6:])
        self.assertEqual(set(summary), {'assignment', 'unit', 'action', 'family', 'mode', 'phases',
                                        'captures', 'timing_ms', 'source_walk', 'evidence', 'previous', 'profiles'})

    def test_exhausted_history_raises_before_calling_local(self):
        tried = ('neutral', 'rigid', 'track', 'reach', 'guard')
        with mock.patch.object(planner, 'choose') as choose:
            with self.assertRaises(ValueError):
                planner.propose((row(), [{'profile': n} for n in tried], {}))
        choose.assert_not_called()


if __name__ == '__main__':
    unittest.main()
