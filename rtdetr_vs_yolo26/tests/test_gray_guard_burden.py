from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_burden as g


def inputs():
    labels = np.arange(20) % 5
    weights = np.ones((2, 20), dtype=np.int64)
    weights[1, :2] = [2, 0]
    # The strict views reject the entire .5 group. At .50 the second detection is a TP.
    streams = {(v, u): {i: ([(.8, 'tp', 1), (.5, 'fp' if u else 'tp', 1), (.5, 'fp', 1)], {})
                        for i in range(len(labels))} for v in range(2) for u in range(2)}
    return streams, labels, weights


class BurdenTests(unittest.TestCase):
    def test_report_checks_all_pairs_and_logs_both_views(self):
        n = g.ap.DRAWS + 1
        data = {(a, s, t): np.zeros((n, 2, 2, 2, 2), dtype=int)
                for a in 'BF' for s in g.ap.SEEDS for t in g.triad.TAGS}
        tasks = [((a, s, v),) for a in 'BF' for s in g.ap.SEEDS for v in g.ap.VIEWS]
        inputs = [None, None, range(10), None, None, None, np.full(n, 50)]
        controls = (None, {'baseline': True})
        registration = ({'phase': 'p181'}, tasks, inputs, None, None, None, controls)

        def fake_pair(pair, *args):
            a, s, _ = pair[0][0]
            group = {k: x for k, x in data.items() if k[:2] == (a, s)}
            details = {k: (np.zeros((n, 2, 2, 2, 3)), np.zeros((n, 2, 2, 5))) for k in group}
            if a == 'B' and s == 42:
                x, y = details[a, s, 'mixed']
                x[:, 1, 1, 0] = [4, 2, 5]
                x[:, 1, 1, 1] = [2, 1, 1]
                y[:, 1, 1] = [5, 1, 4, 3, 6]
            return group, group, details, dict(role=a, seed=s)

        log = StringIO()
        with patch.object(g, 'register', return_value=registration), patch.object(g, 'evaluate', fake_pair), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='sha'), \
                patch.object(g.single, 'summarize', return_value=controls[1]), redirect_stdout(log):
            g.process('p181', 'report', False)
        lines = log.getvalue().splitlines()
        self.assertEqual(lines[:-1], [f'VERIFIED p181 {a} {s} {v}' for (a, s, v), in tasks])
        self.assertTrue(lines[-1].startswith('AUDITED p181 '))
        self.assertEqual(len(freeze.call_args.args[1]['runs']), 6)
        fields = freeze.call_args.args[1]
        z = fields['image']['B-F']['mixed_int8']['shifted'][1][2]
        np.testing.assert_allclose(z['point'], [-20/3, -10/3, -4/30])
        y = fields['removal']['B']['mixed']['shifted'][1]
        np.testing.assert_allclose(y['percentile_95'], [[5/30, 1/30, 4/30, 2, 4]] * 2)

    def test_split_uses_pre_reserve_fp_and_counts_each_copy(self):
        counts = np.array([[[[2, 3], [1, 1]], [[5, 1], [2, 0]], [[3, 0], [2, 0]], [[1, 2], [0, 0]]]])
        levels, removed = g.summarize_images(counts, np.array([[2, 1, 1, 0]]))
        np.testing.assert_array_equal(levels, [[[3, 2, 4], [2, 0, 0]]])
        np.testing.assert_array_equal(removed, [[4, 1, 3, 2, 4]])
        counts[0, 0, 1, 0] = 3
        with self.assertRaises(ValueError):
            g.summarize_images(counts, np.ones((1, 4), dtype=int))

    def test_grid_ties_empty_prefix_and_duplicate_images(self):
        streams, labels, weights = inputs()
        streams[0, 1] = {i: ([(.9, 'fp', 1)], {}) for i in range(20)}
        streams[1, 1][0] = ([(.9, 'fp', 1)] * 3 + [(.91, 'tp', 1)], {})
        x, folds, grid = g.single.replay_with_cutoffs(streams, labels, weights, [0, 1])
        self.assertEqual(folds, [[.9, None]] * 5)
        np.testing.assert_array_equal(grid[:, :, 1], np.inf)
        rates, lost = g.analyze(streams, weights, labels, grid, x, [0, 1])
        np.testing.assert_array_equal(rates[:, 1, 1, 0], [[1, 1, 2], [2, 2, 4]])
        np.testing.assert_array_equal(lost[:, 1, 1], [[3, 0, 3, 1, 0], [6, 0, 6, 2, 0]])
        np.testing.assert_array_equal(lost[:, 0, 1], [[0, 20, -20, 0, 0]] * 2)
        with self.assertRaises(ValueError):
            g.analyze(streams, weights, labels, grid, x + 1, [])
        with self.assertRaises(ValueError):
            g.analyze(streams, weights, labels, grid[..., ::-1], x, [])
        del streams[1, 1][0]
        with self.assertRaises(ValueError):
            g.analyze(streams, weights, labels, grid, x, [])

    def test_random_foldwise_counts_match_literal_copies(self):
        rng = np.random.default_rng(560)
        streams, labels, _ = inputs()
        for view in streams.values():
            for items, _ in view.values():
                items.extend((rng.integers(1, 21)/20, rng.choice(['tp', 'fp']), 1)
                             for _ in range(rng.integers(6)))
        weights = rng.integers(1, 4, (19, 20))
        audit = range(len(weights))
        x, folds, grid = g.single.replay_with_cutoffs(streams, labels, weights, audit)
        self.assertEqual(folds, g.single.replay(streams, labels, weights, audit)[1])
        rates, lost = g.analyze(streams, weights, labels, grid, x, audit)
        np.testing.assert_array_equal(rates[..., 0] + rates[..., 2], x[..., 1])
        np.testing.assert_array_equal(lost[..., 3] + lost[..., 4], x[..., 0, 0] - x[..., 1, 0])


if __name__ == '__main__':
    unittest.main()
