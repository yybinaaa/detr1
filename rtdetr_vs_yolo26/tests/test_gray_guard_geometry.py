from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_geometry as g


def record(x, w, score):
    return dict(image_id=7, category_id=2, bbox=[x, 2, w, 4], score=score)


class GuardGeometryTests(unittest.TestCase):
    def test_preserve_center_and_allow_border_crossings(self):
        a, b = [0, 2, 4, 4], [0, 0, 6, 6]
        self.assertEqual(g.combine(a, b), [-1, 1, 6, 6])
        self.assertEqual(g.combine(b, a), [1, 1, 4, 4])
        self.assertEqual(g.center(g.combine(a, b)), g.center(a))
        self.assertTrue(g.outside(g.combine(a, b), (10, 10)))
        self.assertFalse(g.outside([-1e-8, 0, 5, 3], (10, 10)))
        self.assertTrue(g.outside([4, 2, 6.01, 8], (10, 10)))

    def test_two_anchors_reuse_pairs_with_different_order_and_scores(self):
        a = [record(0, 4, .9), record(20, 5, .3)]
        b = [record(9, 3, .6), record(0, 6, .7), record(12, 4, .4)]
        saved = deepcopy((a, b))
        pairs = g.swap.reciprocal(a, b)
        self.assertEqual(pairs, {0: 1})
        expected = [(0, 4), (1, 4), (-1, 6), (0, 6)] * 2
        for h, mode in enumerate(g.MODES):
            rows, beyond = g.geometry(a, b, pairs, mode, {7: (32, 10)})
            base, k = (a, 0) if h < 4 else (b, 1)
            x, w = expected[h]
            full = deepcopy(base)
            full[k]['bbox'] = [x, 2, w, 4]
            self.assertEqual(rows, full)
            self.assertEqual(beyond, int(mode in 'WV'))
        self.assertEqual((a, b), saved)

    def test_empty_pairs_and_wrong_category(self):
        a = [record(2, 5, .8)]
        b = [dict(a[0], category_id=9)]
        self.assertEqual(g.geometry(a, b, {}, 'U', {}), (b, 0))
        with self.assertRaises(ValueError):
            g.geometry(a, b, {0: 0}, 'X', {7: (9, 10)})
        with self.assertRaises(ValueError):
            g.geometry(a, b, {}, 'bad', {})

    def test_five_fold_counts_both_panels_keep_the_same_int8_cut(self):
        streams = {(v, u, h): {i: ([(.8, 'fp', 1)] + [(.8, 'tp', 1)] * (1 + h)
                                      + [(.79, 'tp', 1), (.79, 'fp', 1)], {}) for i in range(5)}
                   for v in range(2) for u in range(2) for h in range(8)}
        weights = np.ones((2, 5), dtype=np.int64)
        out = g.paired_counts(streams, np.arange(5), weights, [[.8, .8]] * 5)
        self.assertEqual(out.shape, (2, 2, 2, 8, 2))
        self.assertTrue((out[..., 0] == 5 * np.arange(1, 9)).all())
        self.assertTrue((out[..., 1] == 5).all())

    def test_compare_geometry_at_fixed_scores_and_weights(self):
        n = g.ap.DRAWS + 1
        values = {(role, seed): np.zeros((n, 2, 2, 8, 2), dtype=np.int64)
                  for role in ('B', 'F') for seed in g.ap.SEEDS}
        values['B', 43][:, 1, 1, :, 0] = [6, 15, 3, 18, 9, 21, 12, 24]
        results = g.summarize(values, np.full(n, 100), 20)
        self.assertEqual(len(results['B']), 13)
        for key, expected in [('X_minus_W', 4), ('I_interaction', 2), ('M_interaction', 0),
                              ('U_minus_V', 3), ('geometry_difference', 1), ('D_minus_I', 1)]:
            self.assertEqual(results['B-F'][key]['shifted'][1]['point'], [expected, 0])
            self.assertEqual(results['F'][key]['shifted'][1]['point'], [0, 0])


if __name__ == '__main__':
    unittest.main()
