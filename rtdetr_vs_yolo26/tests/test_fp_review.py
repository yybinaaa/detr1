"""High-scoring false positives for review (fp_review.py): which detections are listed, in what order, with what
overlap numbers, and that the tile sheet and CSV are written."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fp_review  # noqa: E402


def gt(cls, box):
    return {'category_id': cls, 'bbox': box}


def det(cls, box, score):
    return {'category_id': cls, 'bbox': box, 'score': score}


def split():
    gts = {1: [gt(3, [100, 100, 40, 40]), gt(1, [300, 300, 10, 10])], 2: []}
    preds = {1: [det(3, [100, 100, 40, 40], 0.9),    # tp
                 det(3, [100, 100, 40, 40], 0.85),   # dup of that GT
                 det(3, [105, 105, 20, 20], 0.6),    # inside the GT, IoU 0.25: loc
                 det(3, [300, 300, 10, 10], 0.7),    # on the class-1 GT: cls
                 det(3, [500, 500, 20, 20], 0.4),    # below the threshold
                 det(1, [600, 600, 20, 20], 0.95)],  # other class: not listed for class 3
             2: [det(3, [50, 50, 30, 30], 0.8)]}     # nothing there: bg
    return gts, preds


class ListTests(unittest.TestCase):
    def test_false_positives_by_score(self):
        gts, preds = split()
        rows = fp_review.false_positives(gts, preds, 3, 0.5)
        self.assertEqual([(r['number'], r['kind'], r['det']['score']) for r in rows],
                         [(1, 'dup', 0.85), (2, 'bg', 0.8), (3, 'cls', 0.7), (4, 'loc', 0.6)])
        dup, bg, cls_, loc = rows
        self.assertAlmostEqual(dup['best_iou'], 1.0)
        self.assertEqual((bg['best_iou'], bg['ioa_det'], bg['ioa_gt']), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(cls_['best_iou'], 0.0)  # class-1 GT does not count as same-class
        self.assertAlmostEqual(loc['best_iou'], 0.25)
        self.assertAlmostEqual(loc['ioa_det'], 1.0)
        self.assertAlmostEqual(loc['ioa_gt'], 0.25)
        self.assertEqual([d['score'] for d in loc['tps']], [0.9])
        self.assertEqual(fp_review.false_positives(gts, preds, 3, 0.95), [])

    def test_a_small_box_inside_a_gt_is_bg_but_flagged_by_ioa(self):
        # error_breakdown.py calls IoU < 0.1 'bg' even inside a labelled box; ioa_det shows where it lies
        gts = {1: [gt(3, [100, 100, 40, 40])]}
        rows = fp_review.false_positives(gts, {1: [det(3, [112, 112, 6, 6], 0.7)]}, 3, 0.5)
        self.assertEqual((rows[0]['kind'], rows[0]['ioa_det']), ('bg', 1.0))

    def test_overlap(self):
        self.assertEqual(fp_review.overlap([0, 0, 10, 10], [5, 0, 10, 10]), (0.5, 0.5))
        self.assertEqual(fp_review.overlap([0, 0, 20, 20], [5, 5, 10, 10]), (0.25, 1.0))
        self.assertEqual(fp_review.overlap([0, 0, 10, 10], [50, 50, 10, 10]), (0.0, 0.0))

    def test_summary_and_csv(self):
        gts, preds = split()
        rows = fp_review.false_positives(gts, preds, 3, 0.5)
        s = fp_review.summary(rows)
        self.assertEqual((s['total'], s['by_kind'], s['inside_a_gt'], s['covers_a_gt']),
                         (4, {'dup': 1, 'bg': 1, 'cls': 1, 'loc': 1}, 2, 1))
        images = {1: {'file_name': 'a.jpg', 'width': 1280, 'height': 960},
                  2: {'file_name': 'b.jpg', 'width': 2560, 'height': 1920}}
        table = fp_review.csv_rows('SQ1', 'spatter', rows, images)
        self.assertEqual(list(table[0]), fp_review.FIELDS)
        self.assertEqual((table[1]['file_name'], table[1]['size_1280'], table[1]['review']), ('b.jpg', 15.0, ''))

    def test_render(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('needs Pillow')
        gts, preds = split()
        rows = fp_review.false_positives(gts, preds, 3, 0.5)
        images = {1: {'file_name': 'a.png', 'width': 800, 'height': 800},
                  2: {'file_name': 'b.png', 'width': 800, 'height': 800}}
        with tempfile.TemporaryDirectory() as d:
            for f in ('a.png', 'b.png'):
                Image.new('RGB', (800, 800), (90, 90, 90)).save(Path(d) / f)
            path = Path(d) / 'tiles' / 'SQ1' / 'spatter_fp.png'
            n = fp_review.render(path, rows, images, d, gts, 3, cols=3)
            self.assertEqual(n, 4)
            sheet = Image.open(path)
            self.assertEqual(sheet.size, (3 * (fp_review.TILE + 4), 2 * (fp_review.TILE + 34)))
            self.assertEqual(fp_review.render(path, [], images, d, gts, 3), 0)


if __name__ == '__main__':
    unittest.main()
