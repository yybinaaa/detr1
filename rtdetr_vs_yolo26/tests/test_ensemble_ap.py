"""Two-run prediction fusion (ensemble_ap.py, U1). The fusion rules need only numpy; the COCO part needs
pycocotools (CPU regression workflow and `run.sh checks` on the server)."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_ap  # noqa: E402

HAS_COCO = importlib.util.find_spec('pycocotools') is not None
CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']


def det(image, cat, box, score):
    return {'image_id': image, 'category_id': cat, 'bbox': list(box), 'score': score}


class WbfTests(unittest.TestCase):
    def test_same_box_from_both_runs(self):
        boxes, scores = ensemble_ap.wbf_group([[0, 0, 10, 10], [0, 0, 10, 10]], [0.8, 0.6], [0, 1], 0.55)
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(boxes[0], [0, 0, 10, 10])
        self.assertAlmostEqual(scores[0], 0.7)

    def test_box_from_one_run_keeps_half_its_score(self):
        boxes, scores = ensemble_ap.wbf_group([[0, 0, 10, 10], [50, 50, 60, 60]], [0.8, 0.6], [0, 1], 0.55)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(sorted(np.round(scores, 6)), [0.3, 0.4])

    def test_score_weighted_box_and_threshold(self):
        # IoU of [0,0,10,10] and [2,0,12,10] is 80 / 120 = 0.667
        boxes, scores = ensemble_ap.wbf_group([[0, 0, 10, 10], [2, 0, 12, 10]], [0.75, 0.25], [0, 1], 0.55)
        np.testing.assert_allclose(boxes, [[0.5, 0, 10.5, 10]])
        self.assertAlmostEqual(scores[0], 0.5)
        boxes, _ = ensemble_ap.wbf_group([[0, 0, 10, 10], [2, 0, 12, 10]], [0.75, 0.25], [0, 1], 0.7)
        self.assertEqual(len(boxes), 2)

    def test_a_run_counts_once_per_cluster(self):
        # three boxes on one place, two of them from run 0: (max of run 0 + run 1) / 2 = (0.9 + 0.3) / 2
        boxes, scores = ensemble_ap.wbf_group([[0, 0, 10, 10]] * 3 + [[100, 100, 110, 110]], [0.9, 0.6, 0.3, 0.5],
                                              [0, 0, 1, 1], 0.55)
        self.assertEqual(len(boxes), 2)
        self.assertAlmostEqual(sorted(scores)[1], 0.6)
        self.assertAlmostEqual(sorted(scores)[0], 0.25)
        np.testing.assert_allclose(boxes[0], [0, 0, 10, 10])
        # #134 review: two identical boxes from X, none from Y -> X's best score, halved (not their mean)
        out = ensemble_ap.fuse([det(1, 1, [0, 0, 10, 10], 0.8), det(1, 1, [0, 0, 10, 10], 0.6)], [], 'wbf', 0.55)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0]['score'], 0.4)
        # the same two boxes from different runs agree: their mean
        out = ensemble_ap.fuse([det(1, 1, [0, 0, 10, 10], 0.8)], [det(1, 1, [0, 0, 10, 10], 0.6)], 'wbf', 0.55)
        self.assertAlmostEqual(out[0]['score'], 0.7)
        with self.assertRaises(ValueError):
            ensemble_ap.wbf_group([[0, 0, 1, 1]], [0.5], [2], 0.55)

    def test_images_and_classes_never_merge(self):
        x = [det(1, 1, [0, 0, 10, 10], 0.8)]
        y = [det(1, 2, [0, 0, 10, 10], 0.8), det(2, 1, [0, 0, 10, 10], 0.8)]
        out = ensemble_ap.fuse(x, y, 'wbf', 0.55)
        self.assertEqual(len(out), 3)
        self.assertEqual(sorted(d['score'] for d in out), [0.4, 0.4, 0.4])
        for d in out:
            np.testing.assert_allclose(d['bbox'], [0, 0, 10, 10])


class PairwiseTests(unittest.TestCase):
    def setUp(self):
        self.x = [det(1, 1, [0, 0, 10, 10], 0.8), det(1, 1, [50, 50, 10, 10], 0.6)]
        self.y = [det(1, 1, [2, 0, 10, 10], 0.4), det(1, 1, [0, 0, 10, 10], 0.2), det(1, 2, [50, 50, 10, 10], 0.9)]

    def test_partner_is_the_highest_iou_same_class_box(self):
        self.assertEqual(ensemble_ap.partner(self.x, self.y, 0.55), [(1, 1.0), (None, 0.0)])

    def test_score_avg_moves_no_box(self):
        out = ensemble_ap.fuse(self.x, self.y, 'score_avg', 0.55)
        self.assertEqual([round(d['score'], 6) for d in out], [0.5, 0.3])  # (0.8 + 0.2) / 2, 0.6 / 2
        self.assertEqual([d['bbox'] for d in out], [[0, 0, 10, 10], [50, 50, 10, 10]])
        swapped = ensemble_ap.fuse(self.x, self.y, 'score_avg_r', 0.55)
        # Y's boxes: [2,0] partners X's [0,0] (IoU 0.667), [0,0] partners it too, the class-2 box has none
        self.assertEqual(sorted(round(d['score'], 6) for d in swapped), [0.45, 0.5, 0.6])

    def test_box_avg_keeps_scores(self):
        out = ensemble_ap.fuse(self.x, self.y, 'box_avg', 0.55)
        self.assertEqual([d['score'] for d in out], [0.8, 0.6])
        np.testing.assert_allclose(out[0]['bbox'], [0, 0, 10, 10])  # its partner is the identical box
        np.testing.assert_allclose(out[1]['bbox'], [50, 50, 10, 10])
        y = [det(1, 1, [2, 0, 10, 10], 0.2)]
        np.testing.assert_allclose(ensemble_ap.fuse(self.x[:1], y, 'box_avg', 0.55)[0]['bbox'], [0.4, 0, 10, 10])

    def test_self_fusion_changes_nothing_for_score_and_box(self):
        x = [det(1, 1, [0, 0, 10, 10], 0.8), det(1, 1, [50, 50, 10, 10], 0.6), det(2, 3, [5, 5, 4, 4], 0.1)]
        for v in ('score_avg', 'score_avg_r', 'box_avg', 'box_avg_r'):
            out = ensemble_ap.fuse(x, x, v, 0.55)
            self.assertEqual(sorted((d['image_id'], round(d['score'], 9)) for d in out),
                             sorted((d['image_id'], d['score']) for d in x), v)
        self.assertEqual(len(ensemble_ap.fuse(x, x, 'wbf', 0.55)), 3)  # well-separated boxes: one cluster each

    def test_limit_and_inputs_untouched(self):
        before = json.dumps([self.x, self.y])
        ensemble_ap.fuse(self.x, self.y, 'wbf', 0.55)
        self.assertEqual(json.dumps([self.x, self.y]), before)
        many = [det(1, 1, [i * 20, 0, 10, 10], 0.5 + i / 1000) for i in range(5)] + [det(1, 1, [0, 99, 1, 1], 0.0005)]
        kept = ensemble_ap.limit(many, max_det=3)
        self.assertEqual([round(d['score'], 3) for d in kept], [0.504, 0.503, 0.502])
        self.assertEqual(len(ensemble_ap.limit(many)), 5)  # the 0.0005 box is below 0.001
        with self.assertRaises(ValueError):
            ensemble_ap.fuse(self.x, self.y, 'nope', 0.55)

    def test_parse_pair(self):
        self.assertEqual(ensemble_ap.parse_pair('SQ1+SQ9=SQ1:42+SQ9:42'), ('SQ1+SQ9', 'SQ1:42', 'SQ9:42'))
        for bad in ('SQ1:42+SQ9:42', 'a=SQ1:42', 'a=x+y+z', 'a=+y'):
            with self.assertRaises(SystemExit):
                ensemble_ap.parse_pair(bad)


class GainTests(unittest.TestCase):
    def test_gain_and_excess(self):
        def native(ap):
            return {'native': {'all': {'ap50_95': ap}}}
        runs = {'a': native(0.50), 'b': native(0.49), 'c': native(0.48), 'd': native(0.51)}
        pairs = {'ctrl1': {'x': 'a', 'y': 'b', 'variants': {v: native(0.505) for v in ensemble_ap.VARIANTS}},
                 'ctrl2': {'x': 'b', 'y': 'c', 'variants': {v: native(0.50) for v in ensemble_ap.VARIANTS}},
                 'main': {'x': 'a', 'y': 'd', 'variants': {v: native(0.525) for v in ensemble_ap.VARIANTS}}}
        g = ensemble_ap.gains({'runs': runs, 'pairs': pairs, 'controls': ['ctrl1', 'ctrl2']})
        self.assertAlmostEqual(g['gain']['ctrl1']['wbf'], 0.005)
        self.assertAlmostEqual(g['gain']['ctrl2']['wbf'], 0.01)
        self.assertAlmostEqual(g['control_max']['wbf'], 0.01)
        self.assertAlmostEqual(g['gain']['main']['wbf'], 0.015)
        self.assertAlmostEqual(g['excess']['main']['wbf'], 0.005)
        self.assertNotIn('ctrl1', g['excess'])
        self.assertEqual(ensemble_ap.gains({'runs': runs, 'pairs': pairs, 'controls': []})['control_max'], {})


@unittest.skipUnless(HAS_COCO, 'needs pycocotools')
class CocoTests(unittest.TestCase):
    """One porosity GT; X has it with a background box ranked first, Y ranks the same two boxes the other way."""

    def setUp(self):
        import contextlib
        import io
        from pycocotools.coco import COCO
        data = {'images': [{'id': 1, 'width': 1280, 'height': 960, 'file_name': 'a.jpg'}],
                'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [100, 100, 20, 20], 'area': 400,
                                 'iscrowd': 0}],
                'categories': [{'id': i, 'name': n} for i, n in enumerate(CLASSES)]}
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / 'gt.json'
        path.write_text(json.dumps(data))
        with contextlib.redirect_stdout(io.StringIO()):
            self.gt = COCO(str(path))
        self.x = [det(1, 1, [600, 600, 20, 20], 0.9), det(1, 1, [100, 100, 20, 20], 0.5)]
        self.y = [det(1, 1, [600, 600, 20, 20], 0.1), det(1, 1, [100, 100, 20, 20], 0.7)]

    def tearDown(self):
        self.tmp.cleanup()

    def ap(self, dets):
        return ensemble_ap.evaluate(dets, self.gt, list(range(6)), [1], True)

    def test_fusion_fixes_the_ranking(self):
        self.assertAlmostEqual(self.ap(self.x)['native']['1']['ap50_95'], 0.5)  # precision 1/2 at every recall
        self.assertAlmostEqual(self.ap(self.y)['native']['1']['ap50_95'], 1.0)
        # averaged scores: GT box 0.6, background 0.5, so the GT box ranks first
        for v in ('wbf', 'score_avg', 'score_avg_r'):
            fused = ensemble_ap.fuse(self.x, self.y, v, 0.55)
            self.assertAlmostEqual(self.ap(fused)['native']['1']['ap50_95'], 1.0, msg=v)
        self.assertAlmostEqual(self.ap(ensemble_ap.fuse(self.x, self.y, 'box_avg', 0.55))['native']['1']['ap50_95'],
                               0.5)
        cells = self.ap(self.y)['r1280_sqrt']['1']
        self.assertAlmostEqual(cells['16-32']['ap50_95'], 1.0)
        self.assertIsNone(cells['<8']['ap50_95'])

    def test_markdown(self):
        runs = {k: self.ap(d) for k, d in (('X', self.x), ('Y', self.y))}
        for r in runs.values():
            r['official_check'] = {'status': 'ok'}
        pair = {'x': 'X', 'y': 'Y', 'variants': {}}
        for v in ensemble_ap.VARIANTS:
            pair['variants'][v] = ensemble_ap.evaluate(ensemble_ap.fuse(self.x, self.y, v, 0.55), self.gt,
                                                       list(range(6)), [1], v in ensemble_ap.SIZE_VARIANTS)
        result = {'images': 1, 'iou': 0.55, 'classes': {str(i): n for i, n in enumerate(CLASSES)}, 'runs': runs,
                  'pairs': {'XY': pair, 'XX': dict(pair)}, 'controls': ['XX']}
        result['gains'] = ensemble_ap.gains(result)
        text = ensemble_ap.markdown(result)
        self.assertIn('| XX（对照） | X | Y |', text)
        self.assertIn('| XY | +0.00 |', text)
        self.assertIn('| XY | porosity | 16-32 |', text)
        self.assertIn('X ok', text)


if __name__ == '__main__':
    unittest.main()
