"""Each leftover GT box and detection gets the error label the docstring of error_breakdown.py promises."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import error_breakdown as eb


def gt(cls, box):
    return {'category_id': cls, 'bbox': box}


def det(cls, box, score):
    return {'category_id': cls, 'bbox': box, 'score': score}


class ErrorBreakdownTests(unittest.TestCase):
    def kinds(self, gts, dets, thr=0.5):
        gt_rows, det_rows = eb.classify_image(gts, dets, thr)
        return [k for _, k, _ in gt_rows], sorted(k for _, k in det_rows)

    def test_gt_labels(self):
        cases = {
            'tp': [det(1, [10, 10, 10, 10], 0.9)],
            'low_score': [det(1, [10, 10, 10, 10], 0.1)],
            'grouped': [det(1, [0, 0, 40, 40], 0.9)],
            'loc': [det(1, [16, 10, 10, 10], 0.9)],
            'cls': [det(2, [10, 10, 10, 10], 0.9)],
            'missed': [det(1, [200, 200, 10, 10], 0.9)],
        }
        for expected, dets in cases.items():
            with self.subTest(expected):
                self.assertEqual(self.kinds([gt(1, [10, 10, 10, 10])], dets)[0], [expected])

    def test_low_score_beats_loc_and_keeps_best_score(self):
        rows, _ = eb.classify_image([gt(1, [10, 10, 10, 10])],
                                    [det(1, [10, 10, 10, 10], 0.2), det(1, [16, 10, 10, 10], 0.9)], 0.5)
        self.assertEqual([(k, s) for _, k, s in rows], [('low_score', 0.2)])

    def test_detection_labels(self):
        gts = [gt(1, [10, 10, 10, 10]), gt(1, [30, 10, 10, 10]), gt(2, [100, 100, 10, 10])]
        dets = [det(1, [10, 10, 10, 10], 0.9),    # tp
                det(1, [10, 10, 10, 10], 0.8),    # dup of the first GT
                det(1, [5, 5, 40, 20], 0.7),      # covers both class-1 GT boxes
                det(1, [100, 100, 10, 10], 0.7),  # class-2 GT box: wrong class
                det(1, [400, 400, 10, 10], 0.7),  # nothing there
                det(2, [104, 100, 10, 10], 0.7)]  # IoU 0.43 with its own class
        _, kinds = self.kinds(gts, dets)
        self.assertEqual(kinds, sorted(['tp', 'dup', 'grouped', 'cls', 'bg', 'loc']))

    def test_size_bins(self):
        image = {'width': 2560, 'height': 1920}
        self.assertEqual(eb.size_bin(eb.size_1280([0, 0, 10, 10], image)), '<8')     # 5 px at 1280
        self.assertEqual(eb.size_bin(eb.size_1280([0, 0, 16, 16], image)), '8-16')   # 8 px: lower edge inclusive
        self.assertEqual(eb.size_bin(eb.size_1280([0, 0, 200, 200], image)), '>=96')


if __name__ == '__main__':
    unittest.main()
