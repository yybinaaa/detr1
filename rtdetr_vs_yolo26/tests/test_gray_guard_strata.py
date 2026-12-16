from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_strata as g


class GuardStrataTests(unittest.TestCase):
    def setUp(self):
        self.weights = np.array([[1, 1, 1, 1], [2, 0, 1, 1], [4, 0, 0, 0]])
        scores = np.array([[2, 1, 1, 0], [1, 0, 2, 0], [1, 2, 0, 0]])
        draw, _ = g.seed.tie_weights(scores, self.weights)
        other, _ = g.seed.tie_weights(-scores, self.weights)
        self.lottery = g.seed.combine([draw, other])

    def test_exact_vector_ignores_crowds_and_ignored_objects(self):
        gt = {(2, 1): [{}], (2, 2): [{'ignore': 1}], (3, 1): [{'iscrowd': 1}], (3, 2): [{}]}
        meta, groups = g.strata([1, 2], [2, 3], gt, np.array([[1, 1], [0, 2]]), [2, 2])
        self.assertEqual(meta['total']['groups'], 1)
        self.assertEqual(meta['profile']['singletons'], 2)
        self.assertNotEqual(*groups['profile'])
        with self.assertRaisesRegex(ValueError, 'denominator'):
            g.strata([1, 2], [2, 3], gt, np.array([[1, 1]]), [3])

    def test_all_same_means_random(self):
        mass, informative = g.conditional(self.weights, self.lottery, np.zeros(4))
        np.testing.assert_allclose(mass[:, 0], self.weights / 2)
        np.testing.assert_allclose(mass[:, 1], self.weights / 2)
        self.assertEqual(informative, [4, 4])

    def test_singletons_preserve_assignment_even_if_absent(self):
        mass, informative = g.conditional(self.weights, self.lottery, np.arange(4))
        np.testing.assert_allclose(mass, self.lottery[0] / self.lottery[1][..., None])
        self.assertEqual(informative, [0, 0])

    def test_ties_duplicates_and_empty_strata(self):
        labels = np.array([3, 3, 8, 8])
        mass, info = g.conditional(self.weights, self.lottery, labels)
        np.testing.assert_allclose(mass[:, 0], [[.75, .75, .25, .25], [1, 0, .5, .5], [2, 0, 0, 0]])
        np.testing.assert_allclose(mass[:, 1], self.weights - mass[:, 0])
        self.assertEqual(info, [4, 4])
        diff = np.arange(96).reshape(3, 2, 2, 4, 2) - 48
        baseline = g.seed.aggregate(diff, mass)
        g.replay(diff, self.weights, self.lottery, labels, baseline)
        with self.assertRaisesRegex(ValueError, 'permutation'):
            g.replay(diff, self.weights, self.lottery, labels, baseline + 1)

    def test_uninformative_multimember_strata(self):
        mass, info = g.conditional(self.weights, self.lottery, np.array([1, 2, 2, 3]))
        self.assertEqual(info, [0, 0])
        np.testing.assert_allclose(mass[0, 0], [1, .5, .5, 0])

    def test_invalid_quota(self):
        num, den = self.lottery
        with self.assertRaisesRegex(ValueError, 'quota'):
            g.conditional(self.weights, (num + 1, den), np.arange(4))
        with self.assertRaisesRegex(ValueError, 'strata'):
            g.conditional(self.weights, (num, den * 0), np.arange(4))

    def test_paired_effects_decompose(self):
        n = g.ap.DRAWS + 1
        data = {(a, s): np.zeros((n, 2, 2, 9, 2)) for a in 'BF' for s in g.ap.SEEDS}
        for s in g.ap.SEEDS:
            data['B', s][:, 1, 1, 5] = [s - 37, 2]
            data['B', s][:, 1, 1, 8] = [5, 3]
            data['B', s][:, 1, 1, 7] = [4, 2]
            data['B', s][:, 1, 1, 4] = [1, 3]
            data['F', s][:, 1, 1, 8] = [1, 0]
        result = g.summarize(data, np.full(n, 20), 4)
        b = {t: np.array(x['shifted'][1]['point']) for t, x in result['B'].items()}
        np.testing.assert_allclose(b['others_minus_profile'], [5., -.25])
        np.testing.assert_allclose(b['others_minus_random'], b['others_minus_profile'] +
                                   b['profile_minus_total'] + b['total_minus_random'])
        np.testing.assert_allclose(result['B-F']['others_minus_profile']['shifted'][1]['point'], [10., -.25])
        self.assertEqual(sum(len(v) for a in result.values() for t in a.values() for v in t.values()), 72)


if __name__ == '__main__':
    unittest.main()
