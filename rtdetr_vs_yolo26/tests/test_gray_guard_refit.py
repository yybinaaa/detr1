from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_refit as g


def fixture():
    streams = {}
    for v in range(2):
        for u in range(2):
            score = .8 - v * .2 - u * .1
            streams[v, u] = {k: ([(score, 'tp', 1), (score, 'fp', 1), (.1, 'fp', 1)], {})
                             for k in range(10)}
    weights = np.array([[1] * 10, [2, 1, 0, 1, 1, 0, 1, 2, 1, 1]])
    return streams, np.arange(10) % 5, weights


class GuardRefitTests(unittest.TestCase):
    def test_weighted_fit_matches_independent_replay(self):
        args = fixture()
        counts, thresholds = g.fit(*args)
        expected, raw = g.replay(*args)
        np.testing.assert_array_equal(counts, expected)
        self.assertEqual(thresholds, raw)
        np.testing.assert_allclose(raw, [[.8, .7]] * 5)
        self.assertEqual(counts[1, 0, 0].tolist(), [10, 10])
        self.assertFalse(counts[:, 1].any())

    def test_shifted_predictions_never_contribute_to_fit(self):
        rows, labels, weights = fixture()
        base, cuts = g.fit(rows, labels, weights)
        for u in range(2):
            for events, _ in rows[1, u].values():
                events.extend([(.95, 'fp', 1)] * 3)
        new, frozen = g.fit(rows, labels, weights)
        self.assertEqual(cuts, frozen)
        np.testing.assert_array_equal(base[:, 0], new[:, 0])
        self.assertEqual(new[1, 1, 1, 1], 30)

    def test_held_image_cannot_change_its_own_cutoff(self):
        rows, labels, weights = fixture()
        _, cuts = g.fit(rows, labels, weights)
        rows[0, 1][0][0].extend([(.9, 'fp', 1)] * 10)
        _, changed = g.fit(rows, labels, weights)
        self.assertEqual(changed[0], cuts[0])
        self.assertNotEqual(changed[1], cuts[1])
        self.assertIsNone(changed[1][1])

    def test_no_feasible_tied_prefix(self):
        rows, labels, weights = fixture()
        for events, _ in rows[0, 1].values():
            events[:] = [(.6, 'tp', 1), (.6, 'fp', 1), (.6, 'fp', 1)]
        panel, cuts = g.fit(rows, labels, weights)
        self.assertFalse(panel[:, :, 1].any())
        self.assertTrue(all(c[1] is None for c in cuts))

    def test_incomplete_or_leaking_draw_rejected(self):
        rows, labels, weights = fixture()
        weights[1, labels == 0] = 0
        for op in (g.fit, g.replay):
            with self.assertRaisesRegex(ValueError, 'Empty'):
                op(rows, labels, weights)

    def test_reject_unpaired_images(self):
        rows, labels, weights = fixture()
        del rows[1, 1][9]
        with self.assertRaisesRegex(ValueError, 'Unpaired images'):
            g.replay(rows, labels, weights)

    def test_seed_differences_paired_within_draw(self):
        d = g.ap.DRAWS + 1
        data = {(a, s, t): np.zeros((d, 2, 2, 2, 2), dtype=np.int64)
                for a in g.gap.ROLES for s in g.ap.SEEDS for t in g.gap.TAGS}
        for s in g.ap.SEEDS:
            data['B', s, 'mixed'][:, 1, 1, 1] = [s - 41, 2]
            data['F', s, 'mixed'][:, 1, 1, 1] = [1, 0]
            data['B', s, 'int8'][:, 1, 1, 0] = [1, 0]
        results = g.summarize(data, np.full(d, 20), 4)
        values = results['B']['mixed_int8']['shifted'][1]
        np.testing.assert_allclose([x['point'] for x in values], [[-5, 0], [10, .5], [15, .5]])
        np.testing.assert_allclose(results['B-F']['mixed_int8']['shifted'][1][2]['percentile_95'],
                                   [[10, .5], [10, .5]])
        self.assertEqual(sum(len(l) for p in results.values() for v in p.values()
                             for u in v.values() for l in u), 108)


if __name__ == '__main__':
    unittest.main()
