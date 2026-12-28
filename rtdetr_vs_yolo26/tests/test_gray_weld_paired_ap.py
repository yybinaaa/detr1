from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_weld_paired_ap as w


class WeldPairedTests(unittest.TestCase):
    def cells(self):
        def row(tp, valid=True, n=0):
            return dict(n=n, score=np.array([.8]), tp=np.full((10, 1), tp),
                        valid=np.full((10, 1), valid))
        return {c: {1: row(True, n=1), 2: row(False), 3: row(False, False)} for c in range(6)}

    def test_same_score_draw_order_and_copies(self):
        cells = self.cells()
        np.testing.assert_allclose(w.sample(cells, [1, 2]), 100.)
        np.testing.assert_allclose(w.sample(cells, [2, 1]), 50.)
        np.testing.assert_allclose(w.sample(cells, [2, 2, 1]), 100/3)
        np.testing.assert_allclose(w.sample(cells, [3, 1, 2]), 100.)
        with self.assertRaisesRegex(ValueError, 'omitted'):
            w.sample(cells, [2, 3])

    def test_repeated_images_travel_together(self):
        groups = [[1], [3, 9]]
        self.assertEqual(w.expand(groups, [1, 0, 1]), [3, 9, 1, 3, 9])
        labels = {i: [(c, (0, 0, 1, 1), 0, 0) for c in range(6)] for i in (1, 3, 9)}
        w.check_groups(groups, labels, np.array([[0, 1], [1, 1]]))
        labels[9].pop()
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            w.check_groups(groups, labels, np.array([[0, 1]]))
        labels[3].pop()
        with self.assertRaisesRegex(ValueError, 'omits'):
            w.check_groups(groups, labels, np.array([[1, 1]]))

    def test_class_mean_and_iou_indexing(self):
        p = np.zeros((6, 10, 101))
        p[0, 0] = 1
        p[1, 5] = .6
        out = w.metrics(p)
        np.testing.assert_allclose(out[1], [10, 100, 0])
        np.testing.assert_allclose(out[2], [6, 0, 60])
        np.testing.assert_allclose(out[0], [16/6, 100/6, 10])
        p[0, 0] = -1
        with self.assertRaises(ValueError):
            w.metrics(p)

    def test_shared_samples_cancel_variability(self):
        base = np.random.default_rng(2).random((w.ap.DRAWS+1, 1, 1))
        scores = [np.broadcast_to(base+offset, (w.ap.DRAWS+1, 7, 3))
                  for seed in range(3) for offset in [3., 1., seed+1.]]
        with redirect_stdout(StringIO()):
            z = w.summarize(scores)
        np.testing.assert_allclose(z['mixed_int8']['point'], 1.)
        np.testing.assert_allclose(z['mixed_int8']['percentile_95'], 1.)
        np.testing.assert_allclose(z['mixed_fp16']['point'], -1.)
        with self.assertRaises(ValueError):
            w.summarize(scores[1:])

    def test_pairing_and_duplicate_engine(self):
        rows = [dict(seed=s, tag=t, engine=f'{s}{t}', images='split', onnx=s, calibration='list')
                for s, t in w.KEYS]
        w.validate_history(rows)
        rows[1]['calibration'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'calibration'):
            w.validate_history(rows)
        rows[1]['engine'] = rows[0]['engine']
        with self.assertRaisesRegex(ValueError, 'repeated'):
            w.validate_history(rows)

    def test_mixed_prediction_requires_stem_and_whole_images(self):
        pred = dict(backend='tensorrt', precision='int8', engine_tag=w.TAGS[2], fp16_segments=['stem'],
                    ids=[1], engine_sha256='sha', preprocess='default', results=[dict(image_id=1)]*300)
        job = dict(tag=w.TAGS[2], engine='sha')
        w.validate_predictions(pred, job, [1])
        for change in (dict(split='test'), dict(fp16_segments=[]), dict(image_domain='shifted'),
                       dict(engine_sha256='other'), dict(results=pred['results'][:290])):
            with self.assertRaises(ValueError):
                w.validate_predictions(dict(pred, **change), job, [1])

    def test_explicit_coco_copy_with_ties(self):
        try:
            from pycocotools.coco import COCO
        except ImportError:
            self.skipTest('pycocotools required for direct COCO comparison')
        ann = dict(info={}, images=[dict(id=i, width=20, height=20) for i in [1, 2]],
                   categories=[dict(id=c, name=n) for c, n in enumerate(w.CLASSES)],
                   annotations=[dict(image_id=1, id=c+1, category_id=c, area=16, iscrowd=0,
                                     bbox=[0, 0, 4, 4]) for c in range(6)])
        det = [dict(image_id=i, category_id=c, score=.8, bbox=[0, 0, 4, 4]) for i in (1, 2) for c in range(6)]
        with redirect_stdout(StringIO()):
            gt = COCO()
            gt.dataset = ann
            gt.createIndex()
            cells = w.pack(w.unified_eval.run_eval(gt, det))
            for ids in ([2, 1, 2], [1, 2, 1], [2, 2, 1]):
                np.testing.assert_allclose(w.explicit(ann, det, ids), w.sample(cells, ids))


if __name__ == '__main__':
    unittest.main()
