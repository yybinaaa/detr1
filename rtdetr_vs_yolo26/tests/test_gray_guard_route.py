from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_route as g


class GuardRouteTests(unittest.TestCase):
    def test_only_below_training_low_and_nonconstant(self):
        self.assertEqual(g.choose(np.array([0., 2., 3., 6.]), 3.).tolist(), [False, True, False, False])

    def test_invalid_contrast(self):
        for bad in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                g.choose(np.array([bad]), 1.)

    def test_all_or_no_images(self):
        x = np.zeros((2, 2, 2, 2, 2), dtype=int)
        y = x.copy()
        x[..., 0, :] = 3
        y[..., 0, :] = 6
        x[:, 0, :, 1] = 3
        y[:, 1, :, 1] = 6
        z = g.pool(x, y, np.array([[0, 1], [0, 1]]))
        np.testing.assert_array_equal(z[..., 2, :], z[..., 3, :])
        with self.assertRaisesRegex(ValueError, 'Degenerate'):
            g.pool(x, y, np.zeros((2, 2)))

    def test_random_control_has_matched_expected_engine_fraction(self):
        x = np.zeros((1, 2, 2, 2, 2), dtype=int)
        y = x.copy()
        x[..., 0, :] = 2
        y[..., 0, :] = 6
        x[..., 1, :] = 1
        y[..., 1, :] = 3
        z = g.pool(x, y, np.array([[.25, .75]]))
        self.assertEqual(z[0, :, 0, 3, 0].tolist(), [3., 5.])
        self.assertEqual(z[0, :, 0, 2, 0].tolist(), [4., 4.])

    def test_gate_keeps_original_held_out_thresholds(self):
        labels = np.arange(10) % 5
        freq = np.array([[1] * 10, [2, 1, 0, 1, 1, 0, 1, 2, 1, 1]])
        streams = {(v, u): {i: ([(.8, 'tp', 1), (.7, 'fp', 1), (.1, 'fp', 1)], {})
                             for i in range(10)} for u in range(2) for v in range(2)}
        masks = np.zeros((2, 10), dtype=bool)
        masks[1, 0] = True
        mixed, cuts = g.assignments(streams, labels, freq, masks, 'mixed')
        plain, other = g.assignments(streams, labels, freq, masks, 'int8')
        full, reference = g.gr.fit(streams, labels, freq)
        self.assertEqual(cuts, other)
        self.assertEqual(cuts, reference)
        np.testing.assert_array_equal(full, mixed[..., 1, :] + plain[..., 1, :])
        self.assertEqual(mixed[1, 1, 0, 1].tolist(), [2, 2])
        self.assertFalse(mixed[:, 0, :, 1].any())

    def test_paired_rates_and_sign(self):
        n = g.ap.DRAWS + 1
        x = {(a, s): np.zeros((n, 2, 2, 4, 2)) for a in 'BF' for s in g.ap.SEEDS}
        for s in g.ap.SEEDS:
            x['B', s][:, 1, 1, 2] = [s - 41, 2]
            x['B', s][:, 1, 1, 3] = [1, 3]
        z = g.summarize(x, np.full(n, 20), 4)
        np.testing.assert_allclose(z['B-F']['random_expectation']['shifted'][1]['point'], [5., -.25])
        self.assertEqual(sum(len(v) for a in z.values() for t in a.values() for v in t.values()), 36)


if __name__ == '__main__':
    unittest.main()
