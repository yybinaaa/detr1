from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_crossing as g


def box(x, score, category=1):
    return dict(image_id=3, category_id=category, bbox=[x, 0, 10, 10], score=score)


def truth(*targets):
    return 3, [1, 2], {(c, 3): [r for r in targets if r['category_id'] == c] for c in (1, 2)}


class CrossingTests(unittest.TestCase):
    def test_down_up_and_rematching_to_an_alternative(self):
        # A low scoring exact donor wins over a high scoring neighbor.
        left = [box(0, .9), box(2, .1), box(20, .6), box(40, .1)]
        right = [box(0, .1), box(2, .9), box(20, .8), box(40, .2)]
        prev = deepcopy((left, right))
        pairs = g.swap.reciprocal(left, right)
        gt = truth(dict(box(0, 1.), id=1))
        counts, flow = g.evaluate_image(left, right, pairs, {0, 2}, {1, 2}, gt, .75)
        self.assertEqual(counts.tolist(), [[1, 1], [0, 2], [1, 1], [0, 1], [1, 2], [1, 1], [0, 2]])
        self.assertEqual(flow.tolist(), [1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 2, 2, 2])
        self.assertEqual(prev, (left, right))

    def test_stable_raw_order_equal_to_threshold_and_empty_cut(self):
        left = [box(7, .1), box(8, .7), box(0, .8)]
        right = [box(7, .7), box(8, .7), box(0, .1)]
        pairs = g.swap.reciprocal(left, right)
        cuts = np.array([.7, .70001, .5, np.inf, .001])
        with patch.object(g.errors, 'MAX_DETECTIONS', 3):
            c, f = g.replay(left, right, pairs, cuts, truth(dict(box(7, 1.), id=1)), .75, range(len(cuts)))
        self.assertEqual(c[0, 1].tolist(), [1, 1])
        self.assertEqual(f[0, 7:10].tolist(), [1, 0, 0])
        self.assertTrue((c[3] == 0).all())
        self.assertEqual(f[3, 3], 3)
        self.assertTrue(np.array_equal(c[0], c[2]))
        self.assertEqual(f[1, 1], 1)

    def test_ignored_and_crowd_events_are_not_false_positives(self):
        left = [box(3, .9), box(0, .8, 2), box(1, .6, 2)]
        gt = truth(dict(box(3, 1.), id=1, ignore=1), dict(box(0, 1., 2), id=2, iscrowd=1))
        self.assertEqual(g.outcomes(dict(enumerate(left)), *gt, .5), {0: 2, 1: 2, 2: 2})
        self.assertFalse(g.nearby(box(0, .8), {1: box(0, .8, 2)}))

    def test_no_pair_keeps_all_source_variants_and_donor_separate(self):
        left, right = [box(2, .6)], [box(2, .4, 2)]
        pairs = g.swap.reciprocal(left, right)
        self.assertFalse(pairs)
        counts, flow = g.evaluate_image(left, right, pairs, {0}, set(), truth(), .5)
        self.assertTrue((counts[:6] == [0, 1]).all())
        self.assertTrue((counts[6] == [0, 0]).all())
        self.assertEqual(flow[:-2].sum(), 0)
        with self.assertRaises(ValueError):
            g.replay(left, right, pairs, np.array([.7]), truth(), .5, [0])

    def test_randomized_tied_lists_agree_with_fresh_evaluation(self):
        rng = np.random.default_rng(43)
        with patch.object(g.errors, 'MAX_DETECTIONS', 10):
            for _ in range(6):
                a, b = [[box(int(x), float(s)) for x, s in zip(rng.integers(0, 12, 10),
                                                               rng.choice([.3, .6, .7], 10))] for _ in range(2)]
                gt = truth(dict(box(3, 1.), id=1), dict(box(8, 1.), id=2))
                cuts = np.array([.3, .31, .6, .7, .8, np.inf])
                for overlap in (.5, .75):
                    g.replay(a, b, g.swap.reciprocal(a, b), cuts, gt, overlap, range(len(cuts)))

    def test_refit_is_shared_and_respects_whole_score_groups(self):
        data = {i: ([(.8, 'tp', 1), (.8, 'fp', 1), (.7, 'fp', 1)], {}) for i in range(5)}
        ranked = g.br.cut.Ranked(data)
        views = [{(u, h): ranked for h in range(3) for u in range(2)}] * 2
        cuts, results = g.refit(views, np.arange(5), np.ones((1, 5), dtype=int), [[.8, .8]] * 5)
        self.assertTrue((cuts == .8).all())
        self.assertTrue((results == 5).all())
        self.assertEqual(len(g.CONTRASTS), 12)
        self.assertEqual(g.CONTRASTS['interaction'], [0, 1, 1, -1, -1, 0, 0])


if __name__ == '__main__':
    unittest.main()
