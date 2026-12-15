from collections import defaultdict
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_band_froc as bf


def det(x, cid, score):
    return dict(bbox=[x, 0., 10., 10.], score=score, category_id=cid, image_id=1)


class BandFROCTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(bf.PLANS, {'p93': ('p90', 'p70'), 'p94': ('p91', 'p71'), 'p95': ('p92', 'p72')})
        self.assertEqual(bf.IOUS, (.5, .75))
        self.assertEqual(bf.froc.BUDGETS, (.25, .5, 1., 2.))

    def test_global_limit_before_class_matching(self):
        gt = defaultdict(list, {(1, 1): [dict(det(0, 1, 1.), id=3)]})
        rows = [det(0, 1, .5), det(10, 2, .8)]
        with patch.object(bf.band.op.errors, 'MAX_DETECTIONS', 1):
            stream = bf.events(rows, [1, 2], [1, 2], gt, .5)
        self.assertEqual(stream[1][0], [(.8, 'fp', 2)])
        self.assertEqual(stream[2][0], [])

    def test_rematch_at_higher_iou_and_ignore(self):
        gt = defaultdict(list, {(1, 1): [dict(det(0, 1, 1.), id=4), dict(det(25, 1, 1.), id=5, ignore=1)]})
        rows = [det(2, 1, .8), det(25, 1, .9), det(0, 1, .0009)]
        for iou, expected in zip(bf.IOUS, ('tp', 'fp')):
            stream = bf.events(rows, [1], [1], gt, iou)
            self.assertEqual(stream[1][0], [(.8, expected, 1)])

    def test_same_score_crossing_cap(self):
        stream = {0: ([(.5, 'tp', 1), (.5, 'fp', 1)], {}), 1: ([(.5, 'fp', 1)], {})}
        w = np.ones((bf.ap.DRAWS + 1, 2), dtype=int)
        result = bf.froc.evaluate(stream, w, w[:, 0], np.array([0, 1, 2]))
        self.assertEqual(result[0].tolist(), [[0, 0], [0, 0], [1, 2]])

    def test_difference_in_differences(self):
        size = bf.ap.DRAWS + 1
        data = {(r, s, t): np.zeros((size, 2, 2, 2, 4, 2), dtype=np.int64)
                for r in 'FB' for s in bf.ap.SEEDS for t in bf.ap.TAGS}
        for seed in bf.ap.SEEDS:
            data['B', seed, 'int8'][:, 1, 1, 1, 2] = [seed - 40, 2]
            data['B', seed, 'fp16'][:, 1, 1, 1, 2] = [1, 2]
            data['F', seed, 'int8'][:, 1, 1, 1, 2] = [1, 1]
        results = bf.summarize(data, np.ones((size, 10), dtype=int), np.full(size, 20))
        self.assertEqual(results['B']['int8']['shifted'][1][2]['point'], [15., .2])
        self.assertEqual(results['B']['gap']['shifted'][1][2]['point'], [10., 0.])
        self.assertEqual(results['B-F']['gap']['shifted'][1][2]['point'], [5., -.1])
        self.assertEqual(results['B']['gap']['native'][1][2]['point'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
