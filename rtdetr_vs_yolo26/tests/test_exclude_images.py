"""exclude_images.py scores the validation set without the named images exactly as unified_eval.py would."""
import contextlib
import importlib.util
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common


def dataset(seed=0):
    rng = random.Random(seed)
    cats = [{'id': i, 'name': n} for i, n in enumerate(common.CLASSES)]
    images, anns, dets = [], [], []
    for i in range(1, 11):
        images.append({'id': i, 'file_name': f'{i}.jpg', 'width': 1280, 'height': 960})
        for _ in range(rng.randint(1, 5)):
            c = rng.randrange(len(cats))
            x, y, w, h = rng.uniform(0, 1100), rng.uniform(0, 800), rng.uniform(8, 150), rng.uniform(8, 150)
            anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': c, 'bbox': [x, y, w, h],
                         'area': w * h, 'iscrowd': 0})
            for _ in range(rng.randint(0, 2)):
                j = [v + rng.uniform(-0.3, 0.3) * s for v, s in zip([x, y, w, h], [w, h, w, h])]
                j[2], j[3] = max(j[2], 1.0), max(j[3], 1.0)
                dets.append({'image_id': i, 'category_id': c, 'bbox': j, 'score': round(rng.random(), 2)})
        for _ in range(rng.randint(0, 4)):
            dets.append({'image_id': i, 'category_id': rng.randrange(len(cats)),
                         'bbox': [rng.uniform(0, 1100), rng.uniform(0, 800), 30, 30], 'score': round(rng.random(), 2)})
    return {'images': images, 'annotations': anns, 'categories': cats}, dets


@unittest.skipUnless(importlib.util.find_spec('pycocotools'), 'optional real COCO evaluator is unavailable')
class ExcludeImagesTests(unittest.TestCase):
    def setUp(self):
        from pycocotools.coco import COCO
        import exclude_images as ex
        self.ex, self.COCO = ex, COCO
        self.gt_data, self.dets = dataset()
        self.tmp = tempfile.TemporaryDirectory()
        self.pred = Path(self.tmp.name) / 'best_predictions.json'
        self.pred.write_text(json.dumps({'ids': [im['id'] for im in self.gt_data['images']], 'results': self.dets}))
        with contextlib.redirect_stdout(io.StringIO()):
            self.gt = COCO()
            self.gt.dataset = json.loads(json.dumps(self.gt_data))
            self.gt.createIndex()

    def tearDown(self):
        self.tmp.cleanup()

    def test_equals_a_validation_set_built_without_the_images(self):
        sub, drop, removed = self.ex.subset(self.gt_data, ['3.jpg', '7.jpg'])
        self.assertEqual(drop, {3, 7})
        names = {c['id']: c['name'] for c in self.gt_data['categories']}
        for c in common.CLASSES:
            self.assertEqual(removed[c], sum(1 for a in self.gt_data['annotations']
                                             if a['image_id'] in drop and names[a['category_id']] == c))
        r = self.ex.analyse(self.pred, self.gt, sub, drop)
        self.assertEqual(r['excluded']['images'], 8)
        self.assertEqual(r['detections_removed'], sum(d['image_id'] in drop for d in self.dets))
        # the same images written out as their own annotation file
        data = {**self.gt_data, 'images': [im for im in self.gt_data['images'] if im['id'] not in drop],
                'annotations': [a for a in self.gt_data['annotations'] if a['image_id'] not in drop]}
        ann, pred = Path(self.tmp.name) / 'gt.json', Path(self.tmp.name) / 'pred.json'
        ann.write_text(json.dumps(data))
        pred.write_text(json.dumps([d for d in self.dets if d['image_id'] not in drop]))
        with contextlib.redirect_stdout(io.StringIO()):
            gt = self.COCO(str(ann))
        from unified_eval import load_predictions
        expected = self.ex.scores(gt, load_predictions(pred, sorted(gt.getImgIds()))[0])
        self.assertEqual(r['excluded'], expected)
        self.assertNotEqual(r['excluded'], r['full'])

    def test_nothing_excluded_is_the_full_set(self):
        sub, drop, removed = self.ex.subset(self.gt_data, [])
        r = self.ex.analyse(self.pred, self.gt, sub, drop)
        self.assertEqual(r['excluded'], r['full'])
        self.assertEqual(sum(removed.values()), 0)

    def test_unknown_image_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.ex.subset(self.gt_data, ['missing.jpg'])

    def test_full_set_must_match_the_archived_metrics(self):
        sub, drop, _ = self.ex.subset(self.gt_data, ['3.jpg'])
        self.assertIsNone(self.ex.analyse(self.pred, self.gt, sub, drop)['archived_metrics'])
        full = self.ex.analyse(self.pred, self.gt, sub, drop)['full']
        metrics = self.pred.with_name('best_metrics.json')
        metrics.write_text(json.dumps(full))
        self.assertEqual(self.ex.analyse(self.pred, self.gt, sub, drop)['archived_metrics'], str(metrics))
        full['per_class']['spatter']['ap50'] = (full['per_class']['spatter']['ap50'] or 0) + 0.01
        metrics.write_text(json.dumps(full))
        with self.assertRaises(SystemExit):
            self.ex.analyse(self.pred, self.gt, sub, drop)


if __name__ == '__main__':
    unittest.main()
