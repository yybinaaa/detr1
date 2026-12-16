from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_scope as g


def box(x, score, image=1, category=2, width=12):
    return dict(image_id=image, category_id=category, score=score, bbox=[x, 0, width, 10])


def row(x, score, paired, width=12, other=12, index=0):
    d = box(x, score, width=width)
    return dict(d, paired=paired, index=index, bounded=[x + (width - other)/2, 0, other, 10] if paired else d['bbox'])


class ScopeTests(unittest.TestCase):
    def test_mask_is_applied_after_transform(self):
        rows = [box(0, .8), box(10, .8)]
        original = deepcopy(rows)
        full = g.scale.transform(rows, [.7, .5], (60, 40))
        self.assertEqual(g.restrict(rows, full, {}), rows)
        self.assertEqual(g.restrict(rows, full, {1: 0}), [rows[0], full[1]])
        self.assertEqual(rows, original)
        with self.assertRaises(ValueError):
            g.restrict(rows, full, {2: 0})
        with self.assertRaises(ValueError):
            g.restrict(rows, [dict(full[0], score=.7), full[1]], {0: 0})

    def test_mask_and_size_effects_at_tied_cutoff(self):
        data = [row(0, .9, False), row(24, .8, True, other=6), row(48, .7, True, other=12)]
        gt = [dict(box(0, 1), id=1), dict(box(27, 1, width=6), id=2), dict(box(48, 1), id=3)]
        counts, flow = g.class_replay(data, gt, np.array([.7, .8, np.inf]),
                                      np.array([[.5, 1.], [.5, 1.], [1., 1.]]),
                                      (70, 20), .75, [0, 1, 2])
        np.testing.assert_array_equal(counts[0, :, 0], [2, 1, 2, 3])
        np.testing.assert_array_equal(flow[0], [1, 0, 1, 0, 2, 0])
        np.testing.assert_array_equal(counts[1, :, 0], [1, 1, 2, 2])
        np.testing.assert_array_equal(counts[2], 0)
        np.testing.assert_array_equal(flow[2], 0)

    def test_paired_sizes_swap_hits(self):
        data = [row(0, .9, True, other=6), row(24, .9, True, other=6)]
        gt = [dict(box(0, 1), id=7), dict(box(27, 1, width=6), id=8)]
        counts, flow = g.class_replay(data, gt, np.array([.9]), np.ones((1, 2)), (60, 20), .75, [0])
        np.testing.assert_array_equal(counts[0, :, 0], [1, 1, 1, 1])
        np.testing.assert_array_equal(flow[0], [0, 0, 1, 1, 1, 1])

    def test_all_masks_keep_same_centers(self):
        factors = np.array([[2., .75], [.5, 2.]])
        for d in [row(0, .6, True, other=8), row(5, .8, False), row(12, .5, True, other=18)]:
            i, full, partial, bounded = g.boxes_for_draws(d, factors, (48, 20))
            np.testing.assert_array_equal(partial, full if d['paired'] else i)
            for matrix in (i, full, partial, bounded):
                for b in matrix:
                    np.testing.assert_allclose(g.geometry.center(b), g.geometry.center(d['bbox']))

    def test_ignored_and_crowd_match_independent_scalar(self):
        rng = np.random.default_rng(560)
        gt = [dict(box(0, 1), id=1), dict(box(12, 1), id=2), dict(box(30, 1), id=3, ignore=True),
              dict(box(50, 1, width=40), id=4, iscrowd=1)]
        rows = [row(0, .8, True), row(1, .7, False), row(30, .5, True), row(30, .5, False),
                row(60, .5, True), row(50, .5, False), row(10, .4, True), row(58, .2, False, width=0)]
        cuts = rng.choice([.2, .5, .7, np.inf], 50)
        for truth in [gt, []]:
            for iou in [.5, .75]:
                counts, flow = g.class_replay(rows, truth, cuts, rng.uniform(.5, 2., (50, 2)),
                                              (100, 20), iou, np.arange(50))
                for k, (a, b) in enumerate(g.STEPS):
                    np.testing.assert_array_equal(counts[:, a, 0] - counts[:, b, 0],
                                                  flow[:, 2*k] - flow[:, 2*k+1])

    def test_descriptive_anchors_exclude_unpaired_and_low_scores(self):
        targets = [dict(box(2, 1, width=6), id=1), dict(box(15, 1), id=2), dict(box(36, 1), id=3)]
        groups = {(2, 1): [row(0, .9, True, other=6), row(15, .9, False), row(36, .4, True)]}
        result = g.directions(groups, ([1], [2], {(2, 1): targets}), [0], np.array([[.1, .9]]),
                              np.ones((1, 2)), {1: (60, 20)})
        self.assertEqual(result['anchors'], 1)
        np.testing.assert_allclose(result['signed_sum'], [1/6, 0, np.log(2), 0, np.log(2), 0, 0, 0])
        self.assertEqual(result['closer'], [1, 0])

    def test_weighted_replay_and_fold_mapping(self):
        groups = {(2, 1): [row(0, .7, False)]}
        truth = ([1, 2], [2], {(2, 1): [dict(box(0, 1), id=1)]})
        factors = np.ones((2, 2, 2))
        factors[1, 1, 0] = .5
        counts, flow = g.replay(groups, truth, np.array([1, 0]), np.array([[1, 0], [3, 0]]),
                                np.full((2, 2, 2), .7), factors, {1: (48, 40)}, 1, [0, 1])
        np.testing.assert_array_equal(counts[:, :, 0], [[1, 1, 1, 1], [3, 0, 3, 3]])
        np.testing.assert_array_equal(flow[:, 0], [0, 3])

    def test_interval_signs_and_denominators(self):
        n = g.ap.DRAWS + 1
        data = {}
        for a in 'BF':
            for seed in g.ap.SEEDS:
                counts = np.zeros((n, 2, 2, 4, 2), dtype=int)
                flow = np.zeros((n, 2, 2, 6), dtype=int)
                if a == 'B':
                    counts[...] = [[2, 4], [3, 3], [5, 1], [4, 2]]
                    flow[...] = [2, 0, 0, 1, 1, 0]
                data[a, seed] = counts, flow
        summary = g.summarize(data, np.full(n, 50), 10)['B-F']
        self.assertEqual(summary['Gp_minus_G']['shifted'][1]['point'], [4., -.2])
        self.assertEqual(summary['Wb_minus_Gp']['native'][0]['point'], [-2., .1])
        self.assertEqual(summary['Wb_minus_Gp_lost']['shifted'][1]['point'], 2.)


if __name__ == '__main__':
    unittest.main()
