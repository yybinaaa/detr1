from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_identity as g


class GuardIdentityTests(unittest.TestCase):
    def test_layout_separates_images_categories_and_ignored_boxes(self):
        gt = {(c, i): [] for c in [2, 7] for i in [10, 20]}
        for gid, c, i in [(12, 2, 10), (13, 2, 10), (28, 7, 10), (31, 7, 20)]:
            gt[c, i].append(dict(id=gid, image_id=i, category_id=c))
        gt[7, 20] += [dict(ignore=1), dict(iscrowd=1)]
        keys, owners, sizes = g.layout([10, 20], [2, 7], gt)
        self.assertEqual([k[-1] for k in keys], [12, 13, 28, 31])
        self.assertEqual(owners.tolist(), [0, 0, 0, 1])
        self.assertEqual(sizes.tolist(), [2, 1, 1])
        gt[7, 20].append(dict(id=12, image_id=20, category_id=7))
        with self.assertRaisesRegex(ValueError, 'IDs'):
            g.layout([10, 20], [2, 7], gt)

    def test_singletons_have_zero_effect(self):
        a, b = np.array([[1, -1, 0]]), np.array([[1, 0, -1]])
        table = g.joint(a, b, np.array([[1, 0, 2]]), np.ones(3, dtype=int))
        np.testing.assert_array_equal(table[0, 0], table[0, 1])
        np.testing.assert_array_equal(g.effects(table), np.zeros((1, 3)))

    def test_identical_recovery_and_disjoint_recovery(self):
        a = np.array([[1, 0], [1, 0]])
        b = np.array([[1, 0], [0, 1]])
        table = g.joint(a, b, np.ones_like(a), np.array([2]))
        np.testing.assert_allclose(g.effects(table)[:, 0], [.5, -.5])
        np.testing.assert_allclose(g.effects(table)[:, 1:], 0)

    def test_marginal_permutations_and_repeated_images(self):
        x = np.array([[1, 0, -1, 1, -1]])
        y = np.array([[-1, 0, 1, -1, 1]])
        copies = np.array([[2, 2, 2, 1, 1]])
        sizes = np.array([3, 2])
        table = g.joint(x, y, copies, sizes)
        np.testing.assert_allclose(table[0], g.rotations(x[0], y[0], copies[0], sizes))
        np.testing.assert_allclose(g.effects(table), [[-7 / 6, -7 / 6, 11 / 3]])
        with self.assertRaisesRegex(ValueError, 'Split'):
            g.joint(x, y, np.arange(5)[None], sizes)

    def test_large_equal_block_does_not_overflow(self):
        x = np.ones((1, 300), dtype=np.int8)
        table = g.joint(x, x, np.full_like(x, 3), np.array([300]))
        self.assertEqual(table[0, 0, 2, 2], 900)
        np.testing.assert_allclose(table[0, 1], table[0, 0])

    def test_prefix_and_duplicate_detections_preserve_gt_id(self):
        ids, cats = [31], [4]
        gt = {(4, 31): [dict(id=105, category_id=4, image_id=31, bbox=[1, 1, 5, 5]),
                        dict(id=109, category_id=4, image_id=31, bbox=[10, 1, 5, 5])]}
        rows = [dict(image_id=31, category_id=4, bbox=[x, 1, 5, 5], score=s)
                for x, s in [(10, .5), (1, .7), (1, .8)]]
        groups = g.detections(rows)
        events, hits = g.matches(ids, cats, gt, groups, .75)
        self.assertEqual(len(events[31][0]), 3)
        self.assertEqual(hits, {(31, 4, 105): .8, (31, 4, 109): .5})
        _, high = g.matches(ids, cats, gt, groups, .75, [.7])
        self.assertEqual(high, {(31, 4, 105): .8})
        _, empty = g.matches(ids, cats, gt, groups, .75, [np.inf])
        self.assertFalse(empty)

    def test_rate_pairs_and_role_difference(self):
        n = g.ap.DRAWS + 1
        data = {}
        for a in 'BF':
            for i, (s, t) in enumerate(g.PAIRS):
                table = np.zeros((n, 2, 2, 2, 3, 3))
                table[:, 1, 1, 0, 2, 2] = i + 1 if a == 'B' else 1
                data[a, s, t] = table
        result = g.summarize(data, np.full(n, 20))
        self.assertAlmostEqual(result['B']['both_gained']['shifted'][1]['point'], 10.)
        self.assertAlmostEqual(result['B-F']['both_gained']['shifted'][1]['point'], 5.)
        self.assertEqual(sum(len(v) for a in result.values() for t in a.values() for v in t.values()), 36)


if __name__ == '__main__':
    unittest.main()
