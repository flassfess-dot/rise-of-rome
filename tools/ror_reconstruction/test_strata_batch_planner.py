import unittest
from unittest import mock

import strata_batch.planner as planner


def row(**over):
    base = dict(name='u', action='walk', group='g', mode='m', frames=2, count=32, ms=10, original=False)
    base.update(over)
    return base


FORBIDDEN = ('anchor', 'fall', 'neutral', 'track')


class Options(unittest.TestCase):
    def test_base_set(self):
        self.assertEqual(planner.options(row(), []), ['neutral', 'rigid', 'track', 'reach', 'guard'])

    def test_original_set(self):
        self.assertEqual(planner.options(row(original=True), []), ['precision', 'detail', 'guard'])

    def test_static_decay_set(self):
        self.assertEqual(planner.options(row(action='decay'), []), ['settle', 'drape', 'surface'])

    def test_static_decay_drops_attempted(self):
        self.assertEqual(planner.options(row(action='decay'), [{'profile': 'settle'}, {'profile': 'drape'}]),
                         ['surface'])

    def test_static_decay_never_offers_invalid(self):
        opts = planner.options(row(action='decay'), [])
        for name in FORBIDDEN:
            self.assertNotIn(name, opts)

    def test_death_fronts_collapse_tumble(self):
        opts = planner.options(row(action='death'), [])
        self.assertEqual(opts[:2], ['collapse', 'tumble'])
        for name in FORBIDDEN:
            self.assertNotIn(name, opts)

    def test_attack_fronts_strike_swing(self):
        opts = planner.options(row(action='attack'), [])
        self.assertEqual(opts[:2], ['strike', 'swing'])
        for name in FORBIDDEN:
            self.assertNotIn(name, opts)

    def test_death_never_repeats_attempted(self):
        opts = planner.options(row(action='death'), [{'profile': 'tumble'}])
        self.assertNotIn('tumble', opts)

    def test_attack_never_repeats_attempted(self):
        opts = planner.options(row(action='attack'), [{'profile': 'strike'}])
        self.assertNotIn('strike', opts)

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
