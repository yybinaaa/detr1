from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_band_refit as b


def fixture():
    rows = {}
    for v in range(2):
        for c in range(2):
            for u in range(2):
                s = .8 - .2 * c - .1 * v - .05 * u
                events = [(s, 'tp', 1), (s, 'fp', 1), (.1, 'fp', 1)]
                rows[v, c, u] = {100 + i: (events.copy(), {}) for i in range(10)}
    return rows, np.arange(10) % 5, np.array([[1] * 10, [2, 1, 0, 1, 1, 0, 1, 2, 1, 1]])


class NativeRefitTests(unittest.TestCase):
    def test_plans(self):
        self.assertEqual(b.PLANS, {'p100': ('p93', 'p66'), 'p101': ('p94', 'p67'), 'p102': ('p95', 'p68')})
        self.assertEqual(b.IOUS, (.5, .75))
        self.assertEqual(b.AUDIT, [0, 1, 1000, 2000])

    def test_paired_counts_and_policies(self):
        inputs = fixture()
        counts = b.compute(*inputs)
        replay, cuts = b.replay(*inputs)
        np.testing.assert_array_equal(counts, replay)
        np.testing.assert_array_equal(counts[0, :, 0, 0], [[10, 10], [0, 0], [10, 10]])
        self.assertFalse(counts[:, :, 1].any())
        np.testing.assert_allclose(cuts[0], [[.8, .6], [.75, .55]])

    def test_shift_cannot_affect_cutoffs(self):
        rows, labels, freq = fixture()
        base, cuts = b.replay(rows, labels, freq)
        for (v, c, u), part in rows.items():
            if v:
                for events, _ in part.values():
                    events[:] = [(.99, 'fp', 1)] * 3
        changed, new = b.replay(rows, labels, freq)
        self.assertEqual(cuts, new)
        np.testing.assert_array_equal(b.compute(rows, labels, freq), changed)
        np.testing.assert_array_equal(base[:, :, 0], changed[:, :, 0])
        self.assertTrue((changed[:, :, 1, :, 1] == 30).all())

    def test_held_native_not_used_to_fit(self):
        rows, labels, freq = fixture()
        _, old = b.replay(rows, labels, freq)
        rows[0, 1, 1][100][0][:] = [(.99, 'fp', 1)] * 10
        counts, new = b.replay(rows, labels, freq)
        self.assertEqual(old[0], new[0])
        self.assertIsNone(new[1][1][1])
        np.testing.assert_array_equal(b.compute(rows, labels, freq), counts)

    def test_tie_with_no_affordable_group(self):
        rows, labels, freq = fixture()
        for events, _ in rows[0, 1, 1].values():
            events[:] = [(.9, 'fp', 1), (.9, 'fp', 1), (.9, 'tp', 1)]
        counts, thresholds = b.replay(rows, labels, freq)
        self.assertIsNone(thresholds[0][1][1])
        self.assertFalse(counts[:, 2, :, 1].any())
        self.assertTrue(counts[:, 1, 0, 1].any())
        np.testing.assert_array_equal(b.compute(rows, labels, freq), counts)

    def test_variable_weights_and_scores(self):
        rows, labels, freq = fixture()
        rng = np.random.default_rng(1234)
        for part in rows.values():
            for events, _ in part.values():
                events[:] = [(rng.integers(1, 6) / 6, rng.choice(['tp', 'fp']), 1)
                             for _ in range(rng.integers(0, 10))]
        np.testing.assert_array_equal(b.compute(rows, labels, freq), b.replay(rows, labels, freq)[0])

    def test_paired_contrasts(self):
        n = b.ap.DRAWS + 1
        data = {(r, s, t): np.zeros((n, 3, 2, 2, 2), dtype=np.int64)
                for r in b.band.ROLES for s in b.ap.SEEDS for t in b.ap.TAGS}
        for s in b.ap.SEEDS:
            data['B', s, 'int8'][:, 2, 1, 1, :] = [2, 1]
            data['B', s, 'fp16'][:, 1:, 1, 1, 0] = 1
        result = b.summarize(data, np.ones((n, 10)), np.full(n, 20))
        diff = result['B-F']['gap']['shifted']
        np.testing.assert_allclose(diff['total'][1]['point'], [5, .1])
        np.testing.assert_allclose(diff['refit'][1]['point'], [10, .1])
        np.testing.assert_allclose(diff['correction'][1]['point'], [-5, 0])
