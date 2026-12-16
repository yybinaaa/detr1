from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_rank as g


class GuardRankTests(unittest.TestCase):
    def test_horizontal_vertical_and_uint8(self):
        pixels = np.array([[255, 0, 0], [255, 255, 255]], dtype=np.uint8)
        self.assertAlmostEqual(g.local_rms(pixels), 255 * np.sqrt(3 / 7))
        self.assertAlmostEqual(g.local_rms(pixels.T), g.local_rms(pixels))
        self.assertEqual(g.local_rms(np.ones((1, 3))), 0.)

    def test_invalid_image(self):
        for x in ([[1]], [[np.nan, 1]], [1, 2]):
            with self.assertRaisesRegex(ValueError, 'grayscale'):
                g.local_rms(x)

    def test_ties_follow_ids_independent_of_input_order(self):
        ids = np.array([3, 1, 4, 2])
        for order in (np.arange(4), np.array([2, 1, 3, 0])):
            keep = g.quota(np.zeros(4), ids[order], np.ones((1, 4), dtype=int))
            np.testing.assert_array_equal(keep[0], ids[order] <= 2)

    def test_budget_reranked_with_split_boundary_copies(self):
        weights = np.array([[1, 1, 1, 1], [0, 1, 3, 0], [0, 0, 0, 4]])
        chosen = g.quota(np.arange(4), list(range(4)), weights)
        np.testing.assert_array_equal(chosen, [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 2]])

    def test_invalid_rank_inputs(self):
        for ids, scores, weights in [
            ([0, 0], [1, 2], [1, 1]), ([1, 2], [np.nan, 1], [1, 1]), ([0], [0], [1]),
            ([0, 1], [2, 1], [0, 0]), ([0, 1], [2, 1], [-1, 3]), ([0, 1], [2, 1], [.5, 1.5])
        ]:
            with self.assertRaises(ValueError):
                g.quota(np.array(scores), ids, np.array([weights]))

    def test_rank_only_controls_held_out_counts(self):
        labels = np.arange(10) % 5
        freq = np.array([[1] * 10, [2, 1, 0, 1, 1, 0, 1, 2, 1, 1]])
        streams = {(v, u): {i: ([(.8, 'tp', 1), (.7, 'fp', 1), (.1, 'fp', 1)], {})
                             for i in range(10)} for u in range(2) for v in range(2)}
        chosen = g.quota(np.arange(10), list(range(10)), freq)
        choices = np.stack([chosen, freq - chosen], axis=1)
        out, cuts = g.assignments(streams, labels, freq, np.stack([choices, choices], axis=1))
        full, reference = g.gr.fit(streams, labels, freq)
        self.assertEqual(cuts, reference)
        np.testing.assert_array_equal(full, out[..., 0, :])
        np.testing.assert_array_equal(full, out[..., 1, :] + out[..., 2, :])
        np.testing.assert_array_equal(out[..., 1, :], np.full_like(full, 5))

    def test_substitution_and_expected_counts(self):
        plain = np.zeros((1, 2, 2, 3, 2), dtype=int)
        mixed = np.zeros_like(plain)
        plain[:] = [[10, 5], [6, 1], [8, 3]]
        mixed[:] = [[13, 4], [7, 2], [8, 2]]
        counts = g.pool(plain, mixed)
        np.testing.assert_array_equal(counts[0, 0, 0], [[10, 5], [13, 4], [11, 6], [10, 4], [11.5, 4.5]])

    def test_signs_and_paired_seed_means(self):
        n = g.ap.DRAWS + 1
        x = {(a, s): np.zeros((n, 2, 2, 5, 2)) for a in 'BF' for s in g.ap.SEEDS}
        for s in g.ap.SEEDS:
            x['B', s][:, 1, 1, 3] = [s - 41, 2]
            x['B', s][:, 1, 1, 2] = [1, 3]
            x['F', s][:, 1, 1, 2] = [1, 0]
        z = g.summarize(x, np.full(n, 20), 4)
        np.testing.assert_allclose(z['B']['rms_minus_sigma']['shifted'][1]['point'], [5., -.25])
        np.testing.assert_allclose(z['B-F']['rms_minus_sigma']['shifted'][1]['point'], [10., -.25])
        self.assertEqual(sum(len(v) for a in z.values() for t in a.values() for v in t.values()), 84)


if __name__ == '__main__':
    unittest.main()
