from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_weld_residual as r


class WeldResidualTests(unittest.TestCase):
    def test_long_side_boundary(self):
        image = dict(width=1024, height=2560)
        self.assertFalse(r.is_small(dict(bbox=[0, 0, 32, 32]), image))
        self.assertTrue(r.is_small(dict(bbox=[0, 0, 31, 32]), image))

    def test_greedy_ties_threshold_and_ignored(self):
        gt = [dict(id=i, category_id=1, bbox=[0, 0, 8, 4], ignore=(i == 3)) for i in (1, 2, 3)]
        ds = [dict(score=s, bbox=b, category_id=1) for s, b in (
            (.49, [0, 0, 8, 4]), (.5, [0, 0, 4, 4]), (.5, [2, 0, 6, 4]))]
        result = r.direct_match(gt, ds)
        self.assertEqual(result, {2: (ds[1]['bbox'], .5), 1: (ds[2]['bbox'], .5)})
        _, ref = r.paired.classify(gt, ds, .5)
        self.assertEqual(result, {k: (d['bbox'], d['score']) for k, d in ref.items()})

    def test_centers_and_spans_use_half_extent(self):
        gt = np.array([[1, 5, 10, 20]]*2, float)
        boxes = np.array([[[2, 3, 10, 20]]*3, [[0, 7, 12, 16]]*3], float)
        square, cross = r.products(r.errors(gt, boxes))
        np.testing.assert_allclose(square.mean(1), [[200, 0], [0, 200]])
        np.testing.assert_allclose(cross.mean(1), [[200, 0, 200], [0, 200, -200]])
        np.testing.assert_allclose(r.edge_audit(gt, boxes, [1, 0, 0]), [400/3, 200/3, 200/3])

    def test_opposite_signed_residuals_cancel(self):
        gt = np.array([[0, 0, 10, 20]], float)
        boxes = np.array([[[x, 0, 10, 20] for x in (1, -1, 1)]], float)
        _, cross = r.products(r.errors(gt, boxes))
        np.testing.assert_allclose(cross[0, :, 0], [-100, 100, -100])
        np.testing.assert_allclose(r.edge_audit(gt, boxes, [0]), [-100/3, 0, -100/3])

    def test_invalid_gt(self):
        with self.assertRaisesRegex(ValueError, 'Invalid rectangles'):
            r.errors(np.zeros((1, 4)), np.ones((1, 3, 4)))

    def test_target_weights_and_duplicate_groups(self):
        small = {i: dict(image_id=i, bbox=[0, 0, 10, 10]) for i in (1, 2, 3)}
        streams = [{1: [1, 0, 10, 10], 2: [1, 0, 10, 10], 3: [0, 0, 10, 10]}]*3
        draws = np.array([[0, 0], [0, 1], [1, 1]])
        z = r.cohort(small, streams, set(small), [[1, 2], [3]], draws, [0, 1, 2])
        self.assertEqual((z['n'], z['images'], z['groups']), (3, 3, 2))
        np.testing.assert_allclose(z['point'], [200/3, 0, 200/3])
        np.testing.assert_allclose(np.array(z['percentile_95'])[:, 2], [10/3, 100-5/3])

    def test_empty_draw_or_duplicate_membership_rejected(self):
        small = {1: dict(image_id=1, bbox=[0, 0, 10, 10])}
        for groups, reason in (([[1], [2]], 'Empty'), ([[1], [1]], 'Invalid groups')):
            with self.assertRaisesRegex(ValueError, reason):
                r.cohort(small, [{1: [1, 0, 10, 10]}]*3, {1}, groups, np.array([[1, 1]]), [0])

    def test_missing_or_unpaired_streams_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Missing stream'):
            r.analyze({}, [], {})
        with self.assertRaisesRegex(ValueError, '155'):
            r.analyze(dict.fromkeys(r.weld.KEYS, {}), [], {})


if __name__ == '__main__':
    unittest.main()
