from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_operating_point as op


class OperatingPointTests(unittest.TestCase):
    def test_folds_are_exhaustive_paired_and_deterministic(self):
        self.assertEqual(op.PLANS, dict(p60='p56', p61='p57', p62='p58'))
        for n, sizes in [(180, [36] * 5), (484, [97, 97, 97, 97, 96])]:
            ids = list(range(3, 3 + n))
            folds = op.partitions(ids)
            self.assertEqual(folds, op.partitions(ids))
            self.assertEqual(sorted(sum(folds, [])), ids)
            self.assertEqual(list(map(len, folds)), sizes)
        with self.assertRaises(ValueError):
            op.partitions([0, 1, 2, 3, 3])

    def test_budget_never_splits_a_score_tie(self):
        data = {0: ([], {}), 1: ([(.8, 'tp', 0), (.6, 'fp', 1), (.6, 'fp', 0)], {11: .8})}
        self.assertEqual(op.fit(data, [0]), dict(cutoff=.8, fit_images=1, fit_fp=0))
        data[1] = ([(.8, 'fp', 0), (.8, 'fp', 1)], {})
        self.assertIsNone(op.fit(data, [0])['cutoff'])
        self.assertFalse(op.apply(data, [1], None)[0])

    def test_fit_ignores_held_scores_and_labels(self):
        data = {i: ([(.7, 'fp', 0), (.4, 'fp', 0)], {}) for i in range(5)}
        original = op.fit(data, [0])
        data[0] = ([(.99, 'fp', 0)] * 200, {})
        self.assertEqual(original, op.fit(data, [0]))
        self.assertEqual(original['cutoff'], .7)
        self.assertEqual(original['fit_fp'], 4)

    def test_shift_uses_same_cutoff_and_may_exceed_budget(self):
        native = {i: ([(.8, 'tp', 0), (.5, 'fp', 1)], {i: .8}) for i in range(5)}
        shifted = {i: ([(.4, 'tp', 0), (.9, 'fp', 1), (.6, 'fp', 0)], {i: .4}) for i in range(5)}
        folds = [[i] for i in range(5)]
        report = op.assess(native, shifted, folds, {0: 5, 1: 1})
        self.assertEqual(report['lost'], 5)
        self.assertEqual(report['gained'], 0)
        self.assertEqual(report['shifted']['fp_per_image'], 2.)
        self.assertEqual(report['native']['recall_pp'], 500 / 6)
        self.assertEqual(report['shifted']['by_class']['1']['fp'], 5)
        self.assertTrue(all(row['cutoff'] == .5 for row in report['folds']))
        reverse = op.assess(shifted, native, folds, {0: 5, 1: 1})
        self.assertTrue(all(row['cutoff'] == .9 for row in reverse['folds']))

    def test_rejects_leakage_and_mismatched_targets(self):
        data = {i: ([(.8, 'tp', 0)], {1: .8}) for i in range(5)}
        with self.assertRaisesRegex(ValueError, 'Unpaired'):
            op.assess(data, data, [[0], [1], [2], [3], [3]], {0: 5})
        with self.assertRaisesRegex(ValueError, 'twice'):
            op.assess(data, data, [[i] for i in range(5)], {0: 5})

    def test_empty_image_retains_false_positives(self):
        counts, hits = op.apply({8: ([(.7, 'fp', 1)], {}), 9: ([], {})}, [8, 9], .7)
        self.assertEqual(len(hits), 0)
        self.assertEqual(op.totals(counts, {1: 2}, 2)['fp_per_image'], .5)


if __name__ == '__main__':
    unittest.main()
