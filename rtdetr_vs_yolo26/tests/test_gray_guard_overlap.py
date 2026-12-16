from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_overlap as g


class OverlapTests(unittest.TestCase):
    def test_all_cells_and_signed_changes(self):
        i = np.array([[[1, 1], [0, 3], [1, 0], [3, 2]]])
        m = np.array([[[0, 0], [1, 1], [2, 2], [2, 4]]])
        flags = np.zeros((4, 2), dtype=int)
        x = g.table(i, m, np.ones((1, 4), dtype=int), flags, [0])
        np.testing.assert_array_equal(x[0], [1, 1, 1, 1, -1, 1, 1, -1,
                                             -1, -2, 2, 2, 0, -2, 1, 2, 1, 0, 4])

    def test_excess_respects_margins_folds_and_object_count(self):
        x = np.array([[[0, 2], [0, 2], [0, 1], [0, 0]]])
        weights = np.array([[2, 0, 1, 1]])
        together = np.zeros((4, 2), dtype=int)
        np.testing.assert_array_equal(g.table(x, x, weights, together, [0])[0, 16:], [1, 1, 4])
        for column in (0, 1):
            groups = together.copy()
            groups[:2, column] = 1
            np.testing.assert_array_equal(g.table(x, x, weights, groups, [0])[0, 16:], [2, 0, 0])
        anti = x[:, ::-1]
        np.testing.assert_array_equal(g.table(x, anti, weights, together, [0])[0, 16:], [1, -1, 4])

    def test_random_duplicate_images_match_cyclic_pairing(self):
        rng = np.random.default_rng(560)
        x, y = rng.integers(0, 6, size=(2, 23, 68, 2), dtype=np.uint16)
        weights = rng.integers(0, 5, size=(23, 68))
        groups = rng.integers(0, 4, (68, 2))
        out = g.table(x, y, weights, groups, range(len(weights)))
        np.testing.assert_array_equal(out[:, 4:8].sum(1), ((y[..., 0].astype(int)-x[..., 0])*weights).sum(1))
        np.testing.assert_array_equal(out[:, 8:12].sum(1), ((y[..., 1].astype(int)-x[..., 1])*weights).sum(1))

    def test_invalid_counts_and_unpaired_weights(self):
        x = np.ones((1, 3, 2), dtype=int)
        w = np.ones((1, 3), dtype=int)
        groups = np.zeros((3, 2), dtype=int)
        for bad, weights in ((-x, w), (x[:, :2], w), (x, -w), (x, w*0), (x, w.astype(float))):
            with self.assertRaises(ValueError):
                g.table(x, bad, weights, groups, [])

    def test_burden_exposes_only_verified_counts(self):
        streams = {(v, u): {0: ([(.9, 'tp', 1), (.8, 'fp', 1)], {})}
                   for v in range(2) for u in range(2)}
        cuts = np.full((1, 5, 2), [.8, .9])
        totals = np.ones((1, 2, 2, 2, 2), dtype=int)
        totals[..., 1, 1] = 0
        seen = {}
        args = streams, np.ones((1, 1), dtype=int), np.array([2]), cuts
        with self.assertRaises(ValueError):
            g.burden.analyze(*args, totals + 1, [0], inspect_counts=lambda v, u, x: seen.update({(v, u): x}))
        self.assertFalse(seen)
        g.burden.analyze(*args, totals, [0], inspect_counts=lambda v, u, x: seen.update({(v, u): x}))
        self.assertEqual(set(seen), set(streams))
        for key, x in seen.items():
            np.testing.assert_array_equal(x[0, 0], [[1, 1], [1, 0]])

    def test_report_rechecks_controls_and_preserves_pairs(self):
        n = g.ap.DRAWS + 1
        tasks = [((a, s, v),) for a in 'BF' for s in g.ap.SEEDS for v in g.ap.VIEWS]
        inputs = [None, None, range(10), None, None, None, np.full(n, 50)]
        registration = ({'phase': 'p184'}, tasks, inputs, None, None, None, ((None, 1), 2))

        def fake(pair, *args):
            a, s, _ = pair[0][0]
            data = {(a, s, t): None for t in g.triad.TAGS}
            x = np.zeros((n, 2, 2, 2, len(g.METRICS)))
            if (a, s) == ('B', 42):
                x[:, 1, 1, 1, [4, 8, 17]] = [3, -3, 1.5]
            return data, data, data, x, dict(role=a, seed=s)

        log = StringIO()
        with patch.object(g, 'register', return_value=registration), patch.object(g, 'evaluate', fake), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='sha'), \
                patch.object(g.single, 'summarize', return_value=1), redirect_stdout(log), \
                patch.object(g.burden, 'summarize', return_value=2) as controls:
            g.process('p184', 'report', False)
            report = freeze.call_args.args[1]
            lines = log.getvalue().splitlines()
            self.assertEqual(lines[:-1], [f'VERIFIED p184 {a} {s} {v}' for (a, s, v), in tasks])
            self.assertTrue(lines[-1].startswith('AUDITED p184 '))
            self.assertEqual(len(report['runs']), 6)
            c = report['overlap']['B-F']['shifted'][1][2]
            np.testing.assert_allclose(np.array(c['point'])[[4, 8, 17]], [2, -.1, 5])
            np.testing.assert_allclose(c['percentile_95'], [c['point']] * 2)
            controls.return_value = 3
            with self.assertRaises(ValueError):
                g.process('p184', 'report', False)


if __name__ == '__main__':
    unittest.main()
