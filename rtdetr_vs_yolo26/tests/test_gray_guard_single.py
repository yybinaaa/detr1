from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_single as g


def inputs():
    labels = np.arange(20) % 5
    weights = np.ones((2, 20), dtype=np.int64)
    weights[1, :2] = [2, 0]
    # The strict views reject the entire .5 group. At .50 the second detection is a TP.
    streams = {(v, u): {i: ([(.8, 'tp', 1), (.5, 'fp' if u else 'tp', 1), (.5, 'fp', 1)], {})
                        for i in range(len(labels))} for v in range(2) for u in range(2)}
    return streams, labels, weights


class SingleTests(unittest.TestCase):
    def test_report_checks_all_pairs_and_logs_both_views(self):
        n = g.ap.DRAWS + 1
        data = {(a, s, t): np.zeros((n, 2, 2, 2, 2), dtype=int)
                for a in 'BF' for s in g.ap.SEEDS for t in g.triad.TAGS}
        tasks = [((a, s, v),) for a in 'BF' for s in g.ap.SEEDS for v in g.ap.VIEWS]
        inputs = [None, None, range(10), None, None, None, np.full(n, 50)]
        controls = g.reserve.summarize(data, inputs[6], 10)
        registration = ({'phase': 'p177'}, tasks, inputs, None, None, None, controls)

        def fake_pair(pair, *args):
            a, s, _ = pair[0][0]
            group = {k: x for k, x in data.items() if k[:2] == (a, s)}
            return group, group, dict(role=a, seed=s)

        log = StringIO()
        with patch.object(g, 'register', return_value=registration), patch.object(g, 'evaluate', fake_pair), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='sha'), \
                redirect_stdout(log):
            g.process('p177', 'report', False)
        lines = log.getvalue().splitlines()
        self.assertEqual(lines[:-1], [f'VERIFIED p177 {a} {s} {v}' for (a, s, v), in tasks])
        self.assertTrue(lines[-1].startswith('AUDITED p177 '))
        self.assertEqual(len(freeze.call_args.args[1]['runs']), 6)

    def test_only_strict_cutoff_used(self):
        streams, labels, weights = inputs()
        x, cuts = g.replay(streams, labels, weights, {0, 1})
        self.assertEqual(cuts, [[.8, .8]] * 5)
        np.testing.assert_array_equal(x[..., 0], 20)
        np.testing.assert_array_equal(x[..., 1], 0)
        old, _ = g.gr.fit(streams, labels, weights)
        np.testing.assert_array_equal(old[:, :, 0, 0], 40)
        np.testing.assert_array_equal(old[:, :, 1], x[:, :, 1, 0])

    def test_no_shifted_or_lenient_fitting(self):
        streams, labels, weights = inputs()
        for key in [(0, 0), (1, 0), (1, 1)]:
            streams[key] = {i: ([(.9, 'fp', 1)]*2, {}) for i in range(20)}
        values, cuts = g.replay(streams, labels, weights, {0, 1})
        self.assertEqual(cuts, [[.8, .8]] * 5)
        np.testing.assert_array_equal(values[:, 1, :, :, 1], 40)
        streams[0, 1][0] = ([(1., 'fp', 1)]*100, {})
        self.assertEqual(g.replay(streams, labels, weights, {0, 1})[1][0], cuts[0])

    def test_different_policies_and_empty_prefix(self):
        streams, labels, weights = inputs()
        streams[0, 1] = {i: ([(.9, 'fp', 1)], {}) for i in range(20)}
        x, cuts = g.replay(streams, labels, weights, {0, 1})
        self.assertEqual(cuts, [[.9, None]] * 5)
        np.testing.assert_array_equal(x[..., 1, :], 0)
        np.testing.assert_array_equal(x[:, 0, 1, 0, 1], 20)

    def test_weighted_refits_reproduce_strict_controls(self):
        rng = np.random.default_rng(560)
        streams, labels, _ = inputs()
        for view in streams.values():
            for items, _ in view.values():
                items.extend((rng.integers(1, 21)/20, rng.choice(['tp', 'fp']), 1)
                             for _ in range(rng.integers(6)))
        weights = rng.integers(1, 4, (19, 20))
        audit = set(range(len(weights)))
        shared, cuts = g.replay(streams, labels, weights, audit)
        old, a = g.gr.fit(streams, labels, weights)
        new, b = g.reserve.fit(streams, labels, weights, audit)
        self.assertEqual(cuts, [[x[1], y[1]] for x, y in zip(a, b)])
        np.testing.assert_array_equal(shared[:, :, 1], np.stack((old, new), axis=3)[:, :, 1])

    def test_invalid_inputs(self):
        streams, labels, weights = inputs()
        weights[1, labels == 2] = 0
        with self.assertRaises(ValueError):
            g.replay(streams, labels, weights, {0})
        del streams[0, 0][3]
        with self.assertRaises(ValueError):
            g.replay(streams, labels, weights[:1], {0})

    def test_joint_extremes_move_between_ious(self):
        p = np.zeros((2, 3, 2, 2, 3, 2, 2), dtype=int)
        p[0, 1, 0, 0, 2, 1, 1] = 22
        p[1, 2, 1, 1, 2, 1, 1] = 18
        p[0, 1, 1, 1, 1, 1, 0] = 1
        p[1, 2, 1, 0, 1, 1, 0] = 2
        r = g.pooled(p, np.array([50, 50]), 20)
        np.testing.assert_array_equal(r['mixed_max_fp'][:, 1], [1.1, .9])
        np.testing.assert_array_equal(r['shifted_min_gain'][:, 1], [-2., -4.])
        np.testing.assert_array_equal(r['native_min_gain'], 0.)

    def test_pair_transfer_and_original_intervals(self):
        n = g.ap.DRAWS + 1
        data = {(a, s, t): np.zeros((n, 2, 2, 2, 2), dtype=int)
                for a in 'BF' for s in g.ap.SEEDS for t in g.triad.TAGS}
        base = {k: v.copy() for k, v in data.items()}
        base['B', 42, 'mixed'][:, 1, 0, 1] = [6, 3]
        positives = np.full(n, 50)
        controls = g.reserve.summarize(base, positives, 10)
        out = g.summarize(data, base, positives, 10, controls)
        self.assertEqual(out['transfer']['B-F']['mixed_int8']['shifted'][1]['point'], [-4., -.1])
        with self.assertRaises(ValueError):
            g.summarize(data, base, positives, 10, ())


if __name__ == '__main__':
    unittest.main()
