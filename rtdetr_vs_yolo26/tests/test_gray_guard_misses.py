from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_misses as g


def box(x, score=.6, width=8, category=1):
    return dict(image_id=4, category_id=category, score=score, bbox=[x, 0, width, 8])


def sample(dets, threshold=.6, overlap=.75, duplicate=False):
    gt = {(1, 4): [dict(box(0), id=10), dict(box(0), id=20, ignore=1),
                   dict(box(0), id=30, iscrowd=1)]}
    if duplicate:
        gt[1, 4].append(dict(box(0), id=40))
    keys = g.identity.layout([4], [1], gt)[0]
    groups = g.identity.detections(dets)
    _, hits = g.identity.matches([4], [1], gt, groups, overlap)
    states = g.states(g.profile(keys, gt, groups, hits, overlap), threshold)
    np.testing.assert_array_equal(states, g.literal(keys, gt, groups, overlap, {4: threshold}))
    return states.tolist()


class MissTests(unittest.TestCase):
    def test_floor_unmatched_and_wrong_class(self):
        self.assertEqual(sample([]), [0])
        self.assertEqual(sample([box(0, .0009), box(0, category=2), box(9)]), [0])
        self.assertEqual(sample([box(0, .001)]), [2])

    def test_two_inclusive_overlaps_and_equal_score(self):
        self.assertEqual(sample([box(0, width=4)]), [1])
        self.assertEqual(sample([box(0, width=4)], overlap=.5), [-1])
        self.assertEqual(sample([box(0, width=6)]), [-1])
        self.assertEqual(sample([box(0)], threshold=np.inf), [2])

    def test_geometry_is_checked_before_score(self):
        self.assertEqual(sample([box(0, .9, 4), box(0, .5)]), [2])
        self.assertEqual(sample([box(0, .1, 4)]), [1])
        self.assertEqual(sample([box(0, .9), box(0, .2)]), [-1])

    def test_competition_tracks_same_class_and_tie_order(self):
        self.assertEqual(sample([box(0)], duplicate=True), [3, -1])
        self.assertEqual(sample([box(0), box(0, .5)], duplicate=True), [3, -1])
        self.assertEqual(sample([box(0), box(0)], duplicate=True), [-1, -1])

    def test_per_image_cap_before_category_split(self):
        rows = [box(25, .8)] * g.errors.MAX_DETECTIONS + [box(0, .7)]
        self.assertEqual(sample(rows), [0])

    def test_partition_direction_weights_and_both_missed(self):
        a = np.array([[0, 1, 2, 3, -1, -1, 3, -1]])
        b = np.array([[-1, -1, -1, -1, 3, 0, 2, -1]])
        weights = np.array([[0, 2, 3, 4, 5, 6, 7, 8]])
        panel = g.partition(a, b, weights)
        np.testing.assert_array_equal(panel, [[[0, 2, 3, 4], [6, 0, 0, 5]]])
        np.testing.assert_array_equal(g.partition(b, a, weights), panel[:, ::-1])
        with self.assertRaises(ValueError):
            g.partition(a, b, -weights)

    def test_net_contrast_and_role_subtraction(self):
        n = g.ap.DRAWS + 1
        data = {}
        for a in 'BF':
            for seed in g.ap.SEEDS:
                counts = np.zeros((n, 2, 2, 2, 2), dtype=int)
                flows = np.zeros((n, 2, 2, 2, 4), dtype=int)
                if a == 'B':
                    flows[..., 0, :] = [1, 1, 6, 0]
                    flows[..., 1, :] = [0, 1, 1, 1]
                    counts[..., 0, 0], counts[..., 1, 0] = 3, 8
                data[a, seed] = counts, flows
        results = g.summarize(data, np.full(n, 100), 10)
        net = results['B-F']['net']
        self.assertEqual(net['total']['shifted'][1]['point'], 5.)
        self.assertEqual(net['low_minus_below']['shifted'][1]['point'], 4.)
        self.assertEqual(net['competition']['native'][0]['percentile_95'], [-1., -1.])


if __name__ == '__main__':
    unittest.main()
