from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_seed as g


class GuardSeedTests(unittest.TestCase):
    def test_weighted_tie_and_boundary_copies(self):
        scores = np.array([[1, 0, 0, -1], [1, 0, 0, -1], [1, 0, 0, -1]])
        copies = np.array([[1, 1, 1, 1], [0, 1, 3, 0], [4, 0, 0, 0]], dtype=np.uint16)
        (num, den), meta = g.tie_weights(scores, copies)
        self.assertEqual(meta, dict(boundary=0, tied=2, slots=1))
        np.testing.assert_allclose(num / den[:, None], [[1, .5, .5, 0], [0, .5, 1.5, 0], [2, 0, 0, 0]])

    def test_no_signal_matches_random_even_at_unequal_multiplicity(self):
        w = np.array([[2, 0, 1, 1], [1, 1, 1, 1]])
        d = np.arange(64).reshape(2, 2, 2, 4, 2) - 32
        ticket, _ = g.tie_weights(np.zeros_like(w), w)
        expected = g.expected_gain(d, g.combine([ticket, ticket]))
        np.testing.assert_allclose(expected, g.aggregate(d, w[:, None]) / 2)

    def test_invalid_panel(self):
        for scores, w in [([1, 1], [2, -1]), ([1, 1], [2, 1]), ([1, 0, 2], [1, 1, 1]),
                          ([1, 2], [.5, 1.5]), ([1, np.nan], [1, 1])]:
            with self.assertRaises(ValueError):
                g.tie_weights(np.array([scores]), np.array([w]))

    def test_mask_ignores_order_and_preserves_strict_priority(self):
        ids = np.array([7, 3, 9, 10])
        x = np.array([1, 0, 0, -1])
        first = g.point_mask(x, ids)
        self.assertTrue(first[0])
        self.assertFalse(first[-1])
        self.assertEqual(first.sum(), 2)
        np.testing.assert_array_equal(first, g.point_mask(x[::-1], ids[::-1])[::-1])

    def test_held_seed_fp_and_loose_iou_cannot_choose(self):
        w = np.ones((1, 4), dtype=int)
        gains = {s: np.zeros((1, 2, 2, 4, 2), dtype=int) for s in g.ap.SEEDS}
        gains[43][:, :, 1, :, 0] = [1, 0, 0, -1]
        gains[44][:, :, 1, :, 0] = [1, 1, 0, 0]
        first = g.allocate(gains, 42, w, range(4))[2]
        gains[42][:, :, 1, :, 0] = [-9, -9, 5, 8]
        gains[43][:, :, 0, :, 0] = [-8, 0, 10, 0]
        gains[44][:, :, 1, :, 1] = [100, 100, 0, 0]
        _, _, result, info = g.allocate(gains, 42, w, range(4))
        np.testing.assert_array_equal(result, first)
        self.assertEqual(result.tolist(), [[True, True, False, False]] * 2)
        self.assertEqual(info['native']['signs'], [[0, 0, 1], [0, 0, 1], [2, 0, 0]])
        del gains[43]
        with self.assertRaises(ValueError):
            g.excluded_score(gains, 42)

    def test_own_bound_matches_exhaustive_half_batch(self):
        from itertools import combinations
        scores = np.array([[5, 1, 1, -3], [-3, -1, -1, -1]])
        copies = np.array([[1, 1, 1, 1], [1, 2, 0, 1]])
        (num, den), _ = g.tie_weights(scores, copies)
        for i in range(2):
            best = max(map(sum, combinations(np.repeat(scores[i], copies[i]), 2)))
            self.assertEqual(np.dot(num[i], scores[i]) / den[i], best)

    def test_individual_counts_match_folds_and_totals(self):
        labels = np.arange(10) % 5
        weights = np.array([[1] * 10, [2, 1, 0, 1, 1, 0, 1, 2, 1, 1]])
        streams = {(v, u): {i: ([(.8, 'tp', 1), (.7, 'fp', 1), (.1, 'fp', 1)], {})
                             for i in range(10)} for u in range(2) for v in range(2)}
        streams[1, 1][0] = ([(.9, 'tp', 1)], {})
        panel, cuts = g.image_counts(streams, labels, weights)
        full, reference = g.gr.fit(streams, labels, weights)
        self.assertEqual(cuts, reference)
        np.testing.assert_array_equal(g.aggregate(panel, weights[:, None]), full)
        self.assertEqual(panel[1, 1, 1, 0].tolist(), [1, 0])
        self.assertEqual(full[1, 1, 1].tolist(), [10, 8])

    def test_paired_seed_means_and_direction(self):
        n = g.ap.DRAWS + 1
        data = {(a, s): np.zeros((n, 2, 2, 7, 2)) for a in 'BF' for s in g.ap.SEEDS}
        for s in g.ap.SEEDS:
            data['B', s][:, 1, 1, 5] = [s - 41, 2]
            data['B', s][:, 1, 1, 4] = [1, 3]
            data['F', s][:, 1, 1, 4] = [1, 0]
        z = g.summarize(data, np.full(n, 20), 4)
        np.testing.assert_allclose(z['B']['others_minus_random']['shifted'][1]['point'], [5., -.25])
        np.testing.assert_allclose(z['B-F']['others_minus_random']['shifted'][1]['point'], [10., -.25])
        self.assertEqual(sum(len(v) for a in z.values() for t in a.values() for v in t.values()), 84)


if __name__ == '__main__':
    unittest.main()
