from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_cutoff_transfer as cut


class CutoffTests(unittest.TestCase):
    def test_first_split_is_exact_reference(self):
        self.assertEqual(cut.PLANS, dict(p63='p60', p64='p61', p65='p62'))
        for n in (180, 484):
            ids = [2 * i + 3 for i in range(n)]
            labels = cut.assignments(ids)
            self.assertEqual(labels.shape, (100, n))
            self.assertEqual([np.array(ids)[labels[0] == i].tolist() for i in range(5)], cut.op.partitions(ids))
            np.testing.assert_array_equal(labels, cut.assignments(ids))

    def test_ranked_replay_matches_direct_fit_including_ties(self):
        rng = np.random.default_rng(71)
        rows = {}
        for i in range(19):
            outcomes = [(float(rng.integers(1, 9)) / 10, rng.choice(['tp', 'fp']), 0)
                        for _ in range(rng.integers(12))]
            rows[2 * i] = outcomes, {}
        ranked = cut.Ranked(rows)
        for labels in cut.assignments(sorted(rows))[:10]:
            for f in range(5):
                held = [iid for iid, label in zip(sorted(rows), labels) if label == f]
                c = cut.op.fit(rows, held)['cutoff']
                self.assertEqual(ranked.fit(labels, f), c)
                for threshold in (c, .35, .6, None):
                    valid = [k for i in held for score, k, _ in rows[i][0] if cut.op.errors.active(score, threshold)]
                    self.assertEqual(ranked.count(labels, f, threshold), (valid.count('tp'), valid.count('fp')))

    def test_exclude_held_scores_and_handle_no_accepted_score(self):
        labels = np.array([0, 1])
        rows = {0: ([(.45, 'tp', 0)], {}), 1: ([(.7, 'fp', 0), (.4, 'fp', 0)], {})}
        self.assertEqual(cut.Ranked(rows).fit(labels, 0), .7)
        rows[1] = ([(.8, 'fp', 0)] * 2, {})
        self.assertIsNone(cut.Ranked(rows).fit(labels, 0))
        rows[1] = ([], {})
        self.assertIsNone(cut.Ranked(rows).fit(labels, 0))
        self.assertIsNone(cut.Ranked({0: ([], {}), 1: ([], {})}).fit(labels, 0))

    def test_shared_cut_and_view_specific_policy(self):
        self.assertEqual(cut.policies(.4, .6), ((.4, .4), (.6, .6), (.4, .6)))
        self.assertEqual(cut.policies(.8, .4)[1], (.8, .8))
        self.assertEqual(cut.policies(None, .5)[1], (None, None))
        self.assertEqual(cut.policies(.5, None)[1], (None, None))

    def test_counts_and_deltas_are_paired_before_quantiles(self):
        native = {i: ([(.8, 'tp', 0), (.5, 'fp', 0)], {i: .8}) for i in range(20)}
        shifted = {i: ([(.7, 'tp', 0), (.6, 'fp', 0), (.95, 'fp', 0)], {i: .7}) for i in native}
        folds = cut.op.partitions(sorted(native))
        baseline = cut.op.assess(native, shifted, folds, {0: 20})
        counts = cut.replay([native, shifted], cut.assignments(sorted(native)), baseline)
        stats = cut.summarize(counts, 20, 20)
        self.assertEqual(stats['locked']['shifted']['over_budget'], 100)
        self.assertEqual(stats['specific']['shifted']['over_budget'], 0)
        self.assertEqual(stats['specific']['shifted']['delta']['mean'], [0., -1.])
        self.assertEqual(stats['shared']['native']['delta']['mean'], [0., -1.])
        baseline['folds'][0]['native']['fp'] += 1
        with self.assertRaisesRegex(ValueError, 'Held-out'):
            cut.replay([native, shifted], cut.assignments(sorted(native)), baseline)


if __name__ == '__main__':
    unittest.main()
