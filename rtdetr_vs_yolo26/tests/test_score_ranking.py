"""score_ranking.py reproduces the COCO AP50 per class and ranks TPs against FPs as its docstring says."""
import contextlib
import importlib.util
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import score_ranking as sr

RECALL_POINTS = np.linspace(0, 1, 101)


def box(cls, b, score=None):
    d = {'category_id': cls, 'bbox': b}
    if score is not None:
        d['score'] = score
    return d


class ScoreRankingTests(unittest.TestCase):
    def test_fp_kinds(self):
        gts = [box(1, [10, 10, 10, 10]), box(1, [30, 10, 10, 10]), box(2, [100, 100, 10, 10])]
        cases = {'dup': box(1, [10, 10, 10, 10]), 'grouped': box(1, [5, 5, 40, 20]),
                 'loc': box(1, [16, 10, 10, 10]), 'cls': box(1, [100, 100, 10, 10]), 'bg': box(1, [400, 400, 10, 10])}
        for expected, det in cases.items():
            with self.subTest(expected):
                self.assertEqual(sr.fp_kind(det, gts), expected)

    def test_inside_fraction(self):
        gts = [box(3, [0, 0, 100, 100]), box(1, [200, 200, 10, 10])]
        self.assertEqual(sr.inside_fraction(box(3, [10, 10, 20, 20]), gts), 1.0)   # a few dots of a cluster
        self.assertEqual(sr.inside_fraction(box(3, [90, 0, 20, 10]), gts), 0.5)    # half outside
        self.assertEqual(sr.inside_fraction(box(3, [200, 200, 10, 10]), gts), 0.0)  # other class only

    def test_coco_ap_by_hand(self):
        # 2 GT; TP 0.9, FP 0.8, TP 0.7: precision 1 up to recall 0.5, then 2/3
        ap, q = sr.coco_ap([0.9, 0.8, 0.7], [True, False, True], 2, RECALL_POINTS)
        self.assertAlmostEqual(ap, (51 * 1 + 50 * 2 / 3) / 101)
        self.assertAlmostEqual(q[20], 1.0)
        # recall never passes 0.5 -> zero precision beyond it
        ap, q = sr.coco_ap([0.9, 0.8], [True, False], 2, RECALL_POINTS)
        self.assertAlmostEqual(ap, 51 / 101)
        self.assertEqual(q[80], 0.0)

    def test_auc_counts_ties_half(self):
        self.assertEqual(sr.auc([0.9, 0.5], [0.5, 0.1]), (2 + 1.5) / 4)
        self.assertIsNone(sr.auc([0.9], []))

    @unittest.skipUnless(importlib.util.find_spec('pycocotools'), 'optional real COCO evaluator is unavailable')
    def test_matches_coco_table_on_random_detections(self):
        from pycocotools.coco import COCO
        rng = random.Random(0)
        cats = [{'id': i, 'name': n} for i, n in enumerate(['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld'])]
        images, anns, dets = [], [], []
        for i in range(1, 13):
            images.append({'id': i, 'file_name': f'{i}.jpg', 'width': 1280, 'height': 960})
            for _ in range(rng.randint(1, 6)):
                c = rng.choice([1, 2, 3])
                x, y, w, h = rng.uniform(0, 1100), rng.uniform(0, 800), rng.uniform(8, 150), rng.uniform(8, 150)
                anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': c, 'bbox': [x, y, w, h],
                             'area': w * h, 'iscrowd': 0})
                for _ in range(rng.randint(0, 3)):  # jittered copies: TPs, duplicates, loose boxes, wrong class
                    j = [v + rng.uniform(-0.3, 0.3) * s for v, s in zip([x, y, w, h], [w, h, w, h])]
                    j[2], j[3] = max(j[2], 1.0), max(j[3], 1.0)
                    dets.append({'image_id': i, 'category_id': c if rng.random() < 0.85 else 4, 'bbox': j,
                                 'score': round(rng.random(), 2)})  # rounded: ties must break as in COCO
            for _ in range(rng.randint(0, 5)):  # background
                dets.append({'image_id': i, 'category_id': rng.choice([1, 2, 3]),
                             'bbox': [rng.uniform(0, 1100), rng.uniform(0, 800), 30, 30], 'score': round(rng.random(), 2)})
        with tempfile.TemporaryDirectory() as tmp:
            gt_path, pred_path = Path(tmp) / 'gt.json', Path(tmp) / 'pred.json'
            gt_path.write_text(json.dumps({'images': images, 'annotations': anns, 'categories': cats}))
            pred_path.write_text(json.dumps(dets))
            with contextlib.redirect_stdout(io.StringIO()):
                gt = COCO(str(gt_path))
            summary, rows, fps, bgs = sr.analyse(pred_path, gt, ['porosity', 'slag', 'spatter'], top_fp=10, top_bg=5)
        for name, s in summary.items():
            with self.subTest(name):
                self.assertEqual(s['n_tp'] + sum(s['fp_kinds'].values()), s['n_det'])
                self.assertEqual(sum(r['matched'] for r in rows if r['class'] == name), s['n_tp'])
                self.assertTrue(all(v >= s['ap50'] - 1e-12 for v in s['ap50_without'].values()))
                ranked = sorted((r for r in rows if r['class'] == name and r['matched']), key=lambda r: r['rank_fraction'])
                self.assertTrue(all(0 <= r['rank_fraction'] < 1 for r in ranked))
                # the k-th TP from the top has exactly (its position - k) FPs above it
                for k, r in enumerate(ranked):
                    self.assertEqual(r['fp_above'], round(r['rank_fraction'] * s['n_det']) - k)
                self.assertLessEqual(ranked[-1]['fp_above'], sum(s['fp_kinds'].values()))
                self.assertEqual(sum(s['bg_parts'].values()), s['fp_kinds']['bg'])
                self.assertTrue(all(v >= s['ap50'] - 1e-12 for v in s['ap50_without'].values()))
                # the j-th FP from the top has j FPs above it
                top = [r for r in fps if r['class'] == name]
                self.assertEqual(len(top), min(10, sum(s['fp_kinds'].values())))
                self.assertEqual([r['position'] - r['tp_above'] for r in top], list(range(len(top))))
                self.assertTrue(all(r['kind'] in ('dup', 'grouped', 'loc', 'cls', 'bg_inside', 'bg_outside') for r in top))
                self.assertTrue(all(b['kind'].startswith('bg_') for b in bgs[name]))
                self.assertEqual(len(bgs[name]), min(5, s['fp_kinds']['bg']))


if __name__ == '__main__':
    unittest.main()
