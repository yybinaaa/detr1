from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_transition as g


class TransitionTests(unittest.TestCase):
    def test_forward_and_reverse_have_separate_exposures(self):
        t = np.zeros((8, 8), dtype=int)
        t[7, 4:] = [2, 9, 4, 100]
        t[4:7, 7] = [5, 3, 7]
        t[7, 1] = 8  # P also misses, so only the all-target change includes these hits.
        np.testing.assert_array_equal(g.effects(t), [115, 9, 4, 5, 115, 3, 7, -4, 8, 0, 17])
        t[4, 7] = 8
        self.assertEqual(g.effects(t)[4], 118)
        np.testing.assert_array_equal(g.effects(t.T)[:4], [118, 3, 7, -4])
        self.assertEqual(g.effects(t.T)[-1], -17)

    def test_empty_subset_has_no_contribution(self):
        t = np.zeros((8, 8), dtype=int)
        t[3, 5] = 6
        np.testing.assert_array_equal(g.effects(t), [0]*8 + [6, 0, 6])

    def test_all_64_cells_and_duplicate_annotations(self):
        codes = np.stack([np.repeat(np.arange(8), 8), np.tile(np.arange(8), 8)])
        bits = g.triad.BITS[codes].transpose(2, 0, 1)
        copies = np.arange(64)[None]
        got = g.joint(*(b[None] for b in bits), copies)
        np.testing.assert_array_equal(got[0], copies.reshape(8, 8))

    def test_same_margins_do_not_determine_loss(self):
        first = np.zeros((8, 8), dtype=int)
        first[7, 5] = first[0, 6] = 1
        second = first[:, [0, 1, 2, 3, 4, 6, 5, 7]]
        for axis in (0, 1):
            np.testing.assert_array_equal(first.sum(axis), second.sum(axis))
        self.assertEqual(g.effects(first)[3], 1)
        self.assertEqual(g.effects(second)[3], -1)
        self.assertEqual(g.effects(first)[-1], g.effects(second)[-1])

    def test_independent_image_copy_counts_and_margins(self):
        rng = np.random.default_rng(560)
        weights = rng.integers(4, size=(131, 6))
        owners = np.repeat(np.arange(6), [1, 2, 3, 1, 4, 2])
        hits = {k: rng.integers(2, size=(len(weights), 2, 2, len(owners)), dtype=np.int8)
                for k in g.triad.TAGS}
        expected = np.array([[g.literal(*(hits[k][j, :, u] for k in g.triad.TAGS), w[owners])
                              for u in (0, 1)] for j, w in enumerate(weights)])
        stats = np.stack([expected.sum(-1), expected.sum(-2)], axis=1)
        args = hits, weights, owners, stats, [0, 130]
        np.testing.assert_array_equal(g.analyze(*args), expected)
        stats[-1, 1, 0, 5] += 1
        with self.assertRaises(ValueError):
            g.analyze(*args)

    def test_reject_invalid_observations(self):
        x = np.ones((1, 2, 3), dtype=np.int8)
        w = np.ones((1, 3), dtype=int)
        for bad, copies in ((2*x, w), (x, -w), (x, w/2)):
            with self.assertRaises(ValueError):
                g.joint(x, x, bad, copies)

    def test_legacy_return_type(self):
        with patch.object(g.triad, 'evaluate_with_hits', return_value=('data', 'row', 'hits')):
            self.assertEqual(g.triad.evaluate(*range(6)), ('data', 'row'))

    def test_all_gt_denom_and_paired_difference(self):
        n = g.ap.DRAWS + 1
        data = {}
        for a in 'BF':
            for s in g.ap.SEEDS:
                t = np.zeros((n, 2, 8, 8), dtype=np.int64)
                panel = np.zeros((n, 2, 2, 3, 2), dtype=np.int64)
                if a == 'B' and s == 42:
                    t[..., 7, 5] = 6
                    panel[:, 1, :, 2, :] = [6, 3]
                t[..., 0, 0] = 50 - t[..., 7, 5]
                data[a, s] = panel, None, t
        positives = np.full(n, 50)
        out = g.summarize(data, positives, 10)['B-F']
        self.assertEqual(out['net_saved'][1]['point'], 4.)
        self.assertEqual(out['mixed_int8_change'][0]['point'], [4., .1])
        data['F', 43][0][1, 0, 0, 2, 0] = 1
        with self.assertRaises(ValueError):
            g.summarize(data, positives, 10)


if __name__ == '__main__':
    unittest.main()
