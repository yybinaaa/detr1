from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_froc as froc


class FrocTests(unittest.TestCase):
    def test_registered_design(self):
        self.assertEqual(froc.PLANS, dict(p70='p66', p71='p67', p72='p68'))
        self.assertEqual(froc.PRIMARY, 1.)
        self.assertEqual(froc.BUDGETS, (.25, .5, 1., 2.))

    def test_expanded_bootstrap_and_tied_scores(self):
        rng = np.random.default_rng(570)
        rows = {i: ([(round(float(rng.random()), 2), rng.choice(['fp', 'tp']), 1)
                     for _ in range(i + 2)], {}) for i in reversed(range(13))}
        rows[3] = [], {}
        weights = rng.multinomial(13, [1 / 13] * 13, 35)
        caps = np.array([0, 1, 3, 6, 13, 26])
        results = froc.curve(froc.cut.Ranked(rows), weights, caps)
        self.assertTrue(np.array_equal(results, froc.replay(rows, weights, caps)))
        for i, freq in enumerate(weights):
            events = [(s, k) for j, count in enumerate(freq) for _ in range(count) for s, k, _ in rows[j][0]]
            for z, cap in enumerate(caps):
                cutoff = froc.op.errors.budget_threshold(events, cap)
                hits = [k for s, k in events if froc.op.errors.active(s, cutoff)]
                self.assertEqual(results[i, z].tolist(), [hits.count('tp'), hits.count('fp')])

    def test_exclude_entire_overshooting_tie(self):
        rows = {1: ([(.9, 'tp', 1), (.5, 'tp', 1)] + [(.5, 'fp', 2)] * 95, {})}
        counts = froc.curve(froc.cut.Ranked(rows), np.array([[1]]), np.array([0, 2]))
        self.assertEqual(counts.tolist(), [[[1, 0], [1, 0]]])

    def test_empty_images_and_no_detections(self):
        weights = np.array([[1, 1], [0, 2]])
        caps = np.array([0, 1, 2])
        rows = {k: ([], {}) for k in range(2)}
        self.assertFalse(froc.curve(froc.cut.Ranked(rows), weights, caps).any())
        rows[0][0].extend([(.9, 'fp', 1), (.7, 'tp', 1)])
        counts = froc.curve(froc.cut.Ranked(rows), weights, caps)
        self.assertEqual(counts[0].tolist(), [[0, 0], [1, 1], [1, 1]])
        self.assertFalse(counts[1].any())

    def test_prefix_expansion_and_last_exact_cap(self):
        row = [(.99, 'tp', 1)] * 70 + [(.8, 'fp', 1)] * 2 + [(.1, 'tp', 1)]
        counts = froc.curve(froc.cut.Ranked({1: (row, {})}), np.array([[1]]), np.array([0, 1, 2]))
        self.assertEqual(counts.tolist(), [[[70, 0], [70, 0], [71, 2]]])

    def test_detect_inconsistent_replay(self):
        with patch.object(froc, 'replay', return_value=np.ones((4, 1, 2))):
            with self.assertRaisesRegex(ValueError, 'replay'):
                froc.evaluate({0: ([], {})}, np.ones((2001, 1), dtype=int), np.ones(2001), np.array([1]))

    def test_paired_difference_of_differences(self):
        base = np.zeros((2001, 2, 4, 2), dtype=int)
        base[:, :, :, 0] = np.arange(2001)[:, None, None]
        data = {(a, s, t): base.copy() for a in froc.ap.ROLES for s in froc.ap.SEEDS for t in froc.ap.TAGS}
        for s in froc.ap.SEEDS:
            data['B', s, 'int8'][:, 0, :, 0] += s - 41
            data['B', s, 'int8'][:, 1, :, 0] += s - 38
        z = froc.contrasts(data, np.full((2001, 2), [2., 10.]))['int8']['BF']
        self.assertEqual(z['native'][2]['point'], [1., 0.])
        self.assertEqual(z['change'][2]['percentile_95'], [[1.5, 0.], [1.5, 0.]])


if __name__ == '__main__':
    unittest.main()
