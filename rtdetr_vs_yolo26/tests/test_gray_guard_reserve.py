from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_reserve as g


def compare(images, train):
    ranked = g.br.cut.Ranked({i: (row, {}) for i, row in enumerate(images)})
    guess = g.Reserve(ranked).cutoff(np.array(train))
    direct = g.literal([im for im, n in zip(images, train) for _ in range(n)])
    if guess != direct:
        raise AssertionError((guess, direct))
    return guess


def events(n):
    return [(.8, 'fp', 1)] * n


class ReserveTests(unittest.TestCase):
    def test_equal_total_penalizes_concentration(self):
        self.assertEqual(compare([events(1)]*2 + [[]]*3, [1]*5), .8)
        self.assertIsNone(compare([events(2)] + [[]]*4, [1]*5))

    def test_copies_and_exact_equality(self):
        self.assertEqual(compare([events(1), []], [2, 3]), .8)
        self.assertEqual(compare([events(1), []], [1, 2]), .8)
        self.assertIsNone(compare([events(1), []], [1, 1]))

    def test_ties_and_held_scores(self):
        images = [[(.95, 'tp', 1), (.8, 'tp', 1)] + events(2), [(.9, 'tp', 1)], []]
        self.assertEqual(compare(images, [1, 0, 4]), .95)
        self.assertIsNone(compare(images, [0, 0, 4]))
        self.assertIsNone(compare([[], []], [1, 2]))

    def test_random_weighted_ranks(self):
        rng = np.random.default_rng(560)
        for _ in range(100):
            images = [[(rng.integers(1, 11)/10, rng.choice(['tp', 'fp']), 1)
                       for _ in range(rng.integers(10))] for _ in range(13)]
            train = rng.integers(0, 4, len(images))
            compare(images, train)

    def test_no_leakage_and_failed_folds(self):
        labels = np.arange(20) % 5
        streams = {(v, u): {i: ([(.7, 'tp', 1)], {}) for i in range(20)}
                   for v in range(2) for u in range(2)}
        weights = np.ones((2, 20), dtype=int)
        weights[1, :2] = [2, 0]
        x, cuts = g.fit(streams, labels, weights, {0, 1})
        np.testing.assert_array_equal(x[..., 0], 20)
        streams[1, 0] = {i: (events(5), {}) for i in range(20)}
        y, other = g.fit(streams, labels, weights, {0, 1})
        self.assertEqual(cuts, other)
        np.testing.assert_array_equal(y[:, 1, 0, 1], 100)
        streams[0, 0][0] = (events(40), {})
        self.assertEqual(g.fit(streams, labels, weights, {0, 1})[1][0], cuts[0])
        weights[1, labels == 4] = 0
        with self.assertRaises(ValueError):
            g.fit(streams, labels, weights, {1})

    def test_extremes_inside_draw(self):
        p = np.zeros((2, 3, 2, 2, 3, 2, 2), dtype=int)
        p[:, :, 1, 1, 2, 1, 0] = [[2, 3, 5], [6, 2, 8]]
        p[1, 1, 1, 1, 1, 1, 0] = 5
        p[0, 1, 0, 1, 2, 1, 1] = 22
        p[1, 0, 1, 1, 2, 1, 1] = 12
        limits = g.extremes(p, np.array([50, 60]), 20)
        np.testing.assert_array_equal(limits['mixed_max_fp'][:, 1, 1], [1.1, .6])
        np.testing.assert_array_equal(limits['shifted_min_gain'][:, 1, 1], [4., -5.])
        np.testing.assert_array_equal(limits['native_min_gain'], 0.)

    def test_costs_vs_precision_differences(self):
        n = g.ap.DRAWS + 1
        data = {(a, s, t): np.zeros((n, 2, 2, 2, 2), dtype=int)
                for a in 'BF' for s in g.ap.SEEDS for t in g.triad.TAGS}
        data['B', 42, 'mixed'][:, 1, 1, 0] = [6, 3]
        out, costs, lim = g.summarize(data, np.full(n, 50), 10)
        self.assertEqual(costs['B-F']['mixed']['shifted'][1]['point'], [-4., -.1])
        self.assertEqual(out['B']['mixed_int8']['shifted'][1][2]['point'], [-4., -.1])
        self.assertEqual(lim['B']['mixed_max_fp'][1][0]['point'], .3)


if __name__ == '__main__':
    unittest.main()
