from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_refit_bootstrap as refit


class RefitTests(unittest.TestCase):
    def test_reference_counts_and_preassigned_folds(self):
        self.assertEqual(refit.PLANS, {'p66': 'p63', 'p67': 'p64', 'p68': 'p65'})
        labels = refit.cut.assignments(list(range(180)))[0]
        weights = refit.weights_for(180, labels)
        self.assertEqual(weights.shape, (2001, 180))
        self.assertTrue(np.all(weights.sum(axis=1) == 180))
        self.assertTrue(np.all(weights[0] == 1))
        for fold in range(5):
            test = weights * (labels == fold)
            self.assertFalse(np.any(test * (weights - test)))

    def test_duplicates_match_explicit_copies_with_equal_scores(self):
        rng = np.random.default_rng(709)
        data = {i: ([(round(float(rng.random()), 1), rng.choice(['tp', 'fp']), 1)
                     for _ in range(12)], {}) for i in range(12)}
        stream = refit.cut.Ranked(data)
        for _ in range(35):
            weights = rng.multinomial(12, [1 / 12] * 12)
            train = weights * (np.arange(12) < 8)
            held = weights - train
            cell = [(s, k) for i, w in enumerate(train) for _ in range(w) for s, k, _ in data[i][0]]
            threshold = refit.op.errors.budget_threshold(cell, train.sum())
            self.assertEqual(refit.refit(stream, train), threshold)
            hits = [k for i, w in enumerate(held) for _ in range(w) for s, k, _ in data[i][0]
                    if refit.op.errors.active(s, threshold)]
            self.assertEqual(refit.measure(stream, held, threshold), (hits.count('tp'), hits.count('fp')))

    def test_tied_first_group_and_empty_detections(self):
        stream = refit.cut.Ranked({1: ([(.8, 'fp', 0)] * 2, {}), 2: ([], {})})
        for train in [np.array([2, 0]), np.array([0, 2])]:
            self.assertIsNone(refit.refit(stream, train))
            self.assertEqual(refit.measure(stream, train, None), (0, 0))

    def test_weighted_run_replays_unweighted_original(self):
        original = {i: ([(.8, 'tp', 0), (.5, 'fp', 0)], {i: .8}) for i in range(15)}
        other = {i: ([(.7, 'tp', 0), (.6, 'fp', 0), (.95, 'fp', 0)], {i: .7}) for i in range(15)}
        labels = np.arange(15) % 5
        weights = np.stack([np.ones(15, dtype=int), np.arange(15) % 3])
        counts = refit.compute(list(map(refit.cut.Ranked, [original, other])), labels, weights)
        self.assertTrue(np.all(counts[:, 0, 1] == [15, 30]))
        self.assertTrue(np.all(counts[:, 2, 1] == [15, 15]))

    def test_changed_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'corrupt.npz'
            np.savez(path, counts=np.zeros((2001, 3, 2, 2), dtype=np.int64), binding='old', sha256='bad')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                refit.cached(path, [], None, None, 'new', 'report')

    def test_pair_before_interval(self):
        block = np.zeros((2001, 3, 2, 2), dtype=int)
        block[:, :, :, 0] = np.arange(2001)[:, None, None]
        block[:, 2, 1, 0] += 3
        data = {(m, s, t): block for m in refit.ap.ROLES for s in refit.ap.SEEDS for t in refit.ap.TAGS}
        result = refit.summarize(data, np.full((2001, 2), [30., 180.]))
        delta = result['int8']['B']['shifted']['specific']['delta']
        np.testing.assert_allclose(delta['percentile_95'], [[.1, 0.], [.1, 0.]])


if __name__ == '__main__':
    unittest.main()
