from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_triad as g


def summarize_cells(codes, sizes, copies=None):
    data = g.BITS[np.array(codes)]
    weights = np.ones(len(codes), dtype=np.int64) if copies is None else np.asarray(copies)
    return g.table(*(x[None] for x in data.T), weights[None], np.array(sizes))[0]


class TriadTests(unittest.TestCase):
    def test_bit_order_and_denominators(self):
        r = summarize_cells(range(8), [1]*8, range(1, 9))
        np.testing.assert_array_equal(r[:8], np.arange(1, 9))
        self.assertEqual(r[8], 3 + 4 + 5 + 6)
        self.assertEqual(r[9], 2 + 4 + 5 + 7)
        self.assertEqual(r[10], r[8]-r[9])
        np.testing.assert_array_equal(r[12:], 0)

    def test_recovery_and_removal_both_reduce_disagreement(self):
        r = summarize_cells([5, 2, 5, 2], [4])
        self.assertEqual(r[10], 4)
        self.assertEqual(r[:8] @ (g.BITS[:, 2]-g.BITS[:, 1]), 0)
        self.assertEqual(r[12], 0)

    def test_more_hits_can_increase_disagreement(self):
        r = summarize_cells([1, 1, 6, 5], [4])
        self.assertEqual(r[10], -2)
        self.assertEqual(r[:8] @ (g.BITS[:, 2]-g.BITS[:, 1]), 2)

    def test_condition_on_I_not_just_image_and_class(self):
        # M=P, but all the variation is already fixed by I.
        r = summarize_cells([0, 7], [2])
        np.testing.assert_array_equal(r[8:], 0)
        r = summarize_cells([0, 5, 2, 7], [4])
        np.testing.assert_array_equal(r[8:], [2, 0, 2, 0, 2, 4])
        np.testing.assert_array_equal(summarize_cells([0, 5, 2, 7], [1, 1, 1, 1])[12:], 0)

    def test_repeating_images_does_not_pool_copies(self):
        r = summarize_cells([1, 4, 2, 7], [2, 2], [3, 3, 0, 0])
        np.testing.assert_array_equal(r[8:], [3, 6, -3, 0, -3, 6])
        with self.assertRaises(ValueError):
            g.literal(np.array([1, 0]), np.zeros(2, dtype=int), np.ones(2, dtype=int),
                      np.array([1, 2]), np.array([2]))

    def test_expected_disagreement_equals_exhaustive_rotations(self):
        rng = np.random.default_rng(560)
        sizes = np.array([1, 3, 6, 7, 5, 2])
        states = rng.integers(2, size=(3, 96, sizes.sum()), dtype=np.int8)
        copies = np.repeat(rng.integers(5, size=(96, len(sizes))), sizes, axis=1)
        result = g.table(*states, copies, sizes)
        for k in range(96):
            cells, e, n = g.literal(*states[:, k], copies[k], sizes)
            np.testing.assert_array_equal(result[k, :8], cells)
            self.assertAlmostEqual(result[k, 9] + result[k, 12], e)
            self.assertEqual(result[k, 13], n)

    def test_invalid_bits_or_weights(self):
        x = np.ones((1, 2), dtype=np.int64)
        for bad in (2*x, -x):
            with self.assertRaises(ValueError):
                g.table(x, bad, x, x, np.array([2]))
        with self.assertRaises(ValueError):
            g.table(x, x, x, -x, np.array([2]))

    def test_audit_checks_all_margins(self):
        x = {t: np.full((1, 2, 2, 2), int(t != 'int8'), dtype=np.int8) for t in g.TAGS}
        totals = np.zeros((1, 2, 2, 3, 2), dtype=np.int64)
        totals[..., 0] = [2, 0, 2]
        index = (None, np.array([0, 0]), np.array([2]))
        r = g.analyze(x, np.ones((1, 1), dtype=int), index, totals, [0])
        np.testing.assert_array_equal(r[..., 5], 2)
        totals[0, 1, 1, 0, 0] = 1
        with self.assertRaises(ValueError):
            g.analyze(x, np.ones((1, 1), dtype=int), index, totals, [0])

    def test_seed_average_and_role_difference(self):
        n = g.ap.DRAWS + 1
        data = {}
        for a in 'BF':
            for s in g.ap.SEEDS:
                totals = np.zeros((n, 2, 2, 3, 2), dtype=np.int64)
                rates = np.zeros((n, 2, 2, len(g.METRICS)))
                if a == 'B' and s == 42:
                    rates[..., 10] = 6
                    totals[..., 2, :] = [6, 3]
                data[a, s] = totals, rates
        out = g.summarize(data, np.full(n, 50), 10)['B-F']
        self.assertEqual(out['reduction']['shifted'][1]['point'], 4.)
        self.assertEqual(out['mixed_int8']['native'][0]['point'], [4., .1])


if __name__ == '__main__':
    unittest.main()
