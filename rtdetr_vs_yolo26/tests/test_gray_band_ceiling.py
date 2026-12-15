import importlib.util
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_band_ceiling as c


def box(x, score=.9):
    return dict(bbox=[x, 0., 10., 10.], category_id=1, image_id=1, score=score)


class CeilingTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(c.PLANS, {'p96': 'p90', 'p97': 'p91', 'p98': 'p92'})
        self.assertEqual(c.IOUS, (.50, .75))

    def test_augment_and_empty(self):
        self.assertEqual(c.maximum([[0, 1], [0]]), 2)
        self.assertEqual(c.maximum([[], []]), 0)
        self.assertEqual(c.maximum([]), 0)

    def test_every_three_by_three_graph(self):
        for bits in product((0, 1), repeat=9):
            graph = [[j for j in range(3) if bits[3 * i + j]] for i in range(3)]
            best = max(len(set(v) - {-1}) for v in product(*[[-1] + row for row in graph]))
            self.assertEqual(c.maximum(graph), best)

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'requires SciPy')
    def test_disjoint_cardinalities(self):
        # First detection is closer to GT 0 but is the only option for GT 1.
        truth = [box(x) for x in [0, 4, 30, 30, 60, 90]]
        dets = [box(1), box(-1, .8), box(30, .7), box(60, .5)]
        self.assertEqual(c.decompose(truth, dets, .7, .5), [2, 1, 1, 1, 1, 1])
        self.assertEqual(c.decompose(truth, dets, None, .5), [0, 1, 1, 4, 0, 0])
        self.assertEqual(c.decompose(truth, [], None, .5), [0, 6, 0, 0, 0, 0])

    def test_empty_positive_set_still_counts_false_alarms(self):
        self.assertEqual(c.decompose([], [box(1), box(1, .2)], .9, .75), [0, 0, 0, 0, 0, 1])

    def test_whole_image_weights_and_field_order(self):
        counts = np.zeros((2, 2, 2, 6), dtype=int)
        counts[0] = [1, 0, 0, 1, 0, 1]
        counts[1] = [0, 1, 0, 0, 0, 0]
        w = np.array([[1, 1], [2, 0]])
        rates = c.rates(counts, w, np.array([3, 4]))
        np.testing.assert_allclose(rates[:, 1, 0, 0], [200 / 3, 100])
        np.testing.assert_allclose(rates[:, 1, 0, 1], [100 / 3, 50])
        with self.assertRaises(ValueError):
            c.rates(counts, w, np.array([3, 3]))

    def test_nonadditive_components_rejected(self):
        data = np.zeros((c.ap.DRAWS + 1, len(c.METRICS)))
        data[-1, 0] = 1.
        with self.assertRaises(ValueError):
            c.describe(data)


if __name__ == '__main__':
    unittest.main()
