"""Score / box oracle AP (oracle_ap.py, U0). Association and variants need only numpy; the COCO part needs
pycocotools (CPU regression workflow and `run.sh checks` on the server)."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import oracle_ap  # noqa: E402

HAS_COCO = importlib.util.find_spec('pycocotools') is not None
CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']


def det(image, cat, box, score):
    return {'image_id': image, 'category_id': cat, 'bbox': list(box), 'score': score}


def ann(ann_id, image, cat, box, crowd=0):
    return {'id': ann_id, 'image_id': image, 'category_id': cat, 'bbox': list(box), 'area': box[2] * box[3],
            'iscrowd': crowd}


def toy_dataset():
    """One 1280x960 image (factor 1 to 1280), two 20 px porosity GT boxes."""
    return {'images': [{'id': 1, 'width': 1280, 'height': 960, 'file_name': 'a.jpg'}],
            'annotations': [ann(1, 1, 1, [100, 100, 20, 20]), ann(2, 1, 1, [300, 300, 20, 20])],
            'categories': [{'id': i, 'name': n} for i, n in enumerate(CLASSES)]}


def toy_dets():
    """A high-scored background box, a good box for GT 1 (IoU 360/440), a poor low-scored one for GT 2 (240/560)."""
    return [det(1, 1, [600, 600, 20, 20], 0.9), det(1, 1, [102, 100, 20, 20], 0.8), det(1, 1, [308, 300, 20, 20], 0.3)]


class IouTests(unittest.TestCase):
    def test_matches_hand_values(self):
        m = oracle_ap.iou_matrix([[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]], [[0, 0, 10, 10], [0, 0, 0, 0]])
        self.assertEqual(m.shape, (3, 2))
        self.assertAlmostEqual(m[0, 0], 1.0)
        self.assertAlmostEqual(m[1, 0], 50 / 150)
        self.assertEqual(m[2, 0], 0.0)
        self.assertEqual(m[0, 1], 0.0)  # degenerate GT: no union, no IoU
        self.assertEqual(oracle_ap.iou_matrix([], [[0, 0, 1, 1]]).shape, (0, 1))


class AssociationTests(unittest.TestCase):
    def test_greedy_by_iou_not_score(self):
        gts = [ann(1, 1, 1, [0, 0, 10, 10])]
        dets = [det(1, 1, [3, 0, 10, 10], 0.9), det(1, 1, [1, 0, 10, 10], 0.1)]
        assoc = oracle_ap.associate(dets, gts, 0.1)
        self.assertEqual(list(assoc), [1])  # the better-placed, low-scored box
        self.assertAlmostEqual(assoc[1][1], 90 / 110)

    def test_one_to_one_and_tie_breaks(self):
        gts = [ann(1, 1, 1, [0, 0, 10, 10]), ann(2, 1, 1, [0, 0, 10, 10])]  # two identical GT boxes
        dets = [det(1, 1, [0, 0, 10, 10], 0.2), det(1, 1, [0, 0, 10, 10], 0.7), det(1, 1, [0, 0, 10, 10], 0.7)]
        assoc = oracle_ap.associate(dets, gts, 0.1)
        # equal IoU: higher score first, then lower detection index; GT by lower index
        self.assertEqual(sorted(assoc), [1, 2])
        self.assertEqual(assoc[1][0]['id'], 1)
        self.assertEqual(assoc[2][0]['id'], 2)

    def test_class_image_threshold_and_crowd(self):
        gts = [ann(1, 1, 1, [0, 0, 10, 10]), ann(2, 2, 1, [0, 0, 10, 10]), ann(3, 1, 2, [50, 50, 10, 10], crowd=1)]
        dets = [det(1, 2, [0, 0, 10, 10], 0.9),    # other class
                det(1, 1, [9, 9, 10, 10], 0.9),    # IoU 1/199, below 0.1
                det(2, 1, [0, 0, 10, 10], 0.5),    # image 2
                det(1, 2, [50, 50, 10, 10], 0.9)]  # crowd GT is never associated
        assoc = oracle_ap.associate(dets, gts, 0.1)
        self.assertEqual(list(assoc), [2])
        self.assertEqual(assoc[2][0]['id'], 2)


class VariantTests(unittest.TestCase):
    def setUp(self):
        self.data = toy_dataset()
        self.dets = toy_dets()
        self.assoc = oracle_ap.associate(self.dets, self.data['annotations'], 0.1)

    def test_association(self):
        self.assertEqual(sorted(self.assoc), [1, 2])
        self.assertAlmostEqual(self.assoc[1][1], 360 / 440)
        self.assertAlmostEqual(self.assoc[2][1], 240 / 560)

    def test_each_variant_changes_only_what_it_says(self):
        v = {name: oracle_ap.apply_variant(self.dets, self.assoc, name) for name in oracle_ap.VARIANTS}
        self.assertEqual(v['base'], self.dets)
        self.assertIsNot(v['base'][1]['bbox'], self.dets[1]['bbox'])
        self.assertEqual([d['score'] for d in v['score_cls']], [0.9, 1.8, 1.3])
        self.assertAlmostEqual(v['score_iou'][1]['score'], 1 + 360 / 440)
        self.assertAlmostEqual(v['score_iou'][2]['score'], 1 + 240 / 560)
        for name in ('score_cls', 'score_iou'):
            self.assertEqual([d['bbox'] for d in v[name]], [d['bbox'] for d in self.dets])
        self.assertEqual(v['box_fine'][1]['bbox'], [100, 100, 20, 20])
        self.assertEqual(v['box_fine'][2]['bbox'], [308, 300, 20, 20])  # IoU 0.43 < 0.5 stays
        self.assertEqual([d['score'] for d in v['box_fine']], [0.9, 0.8, 0.3])
        self.assertEqual(v['box'][2]['bbox'], [300, 300, 20, 20])
        self.assertEqual([d['score'] for d in v['box']], [0.9, 0.8, 0.3])
        self.assertEqual([d['score'] for d in v['both']], [0.9, 1.8, 1.3])
        self.assertEqual(v['both'][0]['bbox'], [600, 600, 20, 20])  # unassociated box untouched everywhere
        self.assertEqual(self.dets, toy_dets())  # input not modified
        with self.assertRaises(ValueError):
            oracle_ap.apply_variant(self.dets, self.assoc, 'nope')

    def test_coverage(self):
        cov = oracle_ap.coverage(self.dets, self.assoc, self.data)
        row = cov['1']['16-32']
        self.assertEqual((row['gt'], row['associated'], row['iou_ge_0.5'], row['iou_ge_0.75'], row['score_ge_0.5']),
                         (2, 2, 1, 1, 1))
        self.assertEqual(cov['1']['all']['gt'], 2)
        self.assertAlmostEqual(row['score_p50'], 0.55)
        self.assertEqual(oracle_ap.size_bin(7.99), '<8')
        self.assertEqual(oracle_ap.size_bin(8), '8-16')
        self.assertEqual(oracle_ap.size_bin(96), '>=96')

    def test_markdown(self):
        cells = {str(c): {b: {'ap50_95': 0.5, 'ap50': 0.6} for b in oracle_ap.SIZE_BINS} for c in range(6)}
        native = {k: {'ap50_95': 0.4, 'ap50': 0.6, 'ap75': 0.3} for k in ['all'] + [str(c) for c in range(6)]}
        variants = {v: {'native': json.loads(json.dumps(native)), 'r1280_sqrt': cells} for v in oracle_ap.VARIANTS}
        variants['score_iou']['native']['1']['ap50_95'] = 0.55
        cov = {str(c): {'all': {'gt': 2, 'associated': 1, 'iou_ge_0.5': 1, 'iou_ge_0.75': 0, 'score_ge_0.5': 0,
                                'iou_p50': 0.6, 'score_p25': None, 'score_p50': 0.2, 'score_p75': 0.3},
                        '<8': {'gt': 2, 'associated': 1, 'iou_ge_0.5': 1, 'iou_ge_0.75': 0, 'score_ge_0.5': 0,
                               'iou_p50': None, 'score_p25': 0.1, 'score_p50': 0.2, 'score_p75': 0.3}}
               for c in range(6)}
        result = {'images': 1, 'assoc_iou': 0.1, 'classes': {str(i): n for i, n in enumerate(CLASSES)},
                  'runs': {'A6': {'variants': variants, 'coverage': cov, 'official_check': {'status': 'ok'}}}}
        text = oracle_ap.markdown(result, ['A6'])
        self.assertIn('| A6 | porosity | 40.0 | 40.0 (+0.0) | 55.0 (+15.0) |', text)
        self.assertIn('| A6 | porosity | <8 | 50.0 (2) |', text)
        self.assertIn('| A6 | porosity | 全部 | 2 | 50.0% | 50.0% | 0.0% | 0.60 | — / 0.20 / 0.30 | 0.0% |', text)
        self.assertIn('A6 ok', text)

    def test_official_metrics_path(self):
        self.assertEqual(oracle_ap.official_metrics_path('/r/eval/best_predictions.json').name, 'best_metrics.json')
        self.assertEqual(oracle_ap.official_metrics_path('/r/x/SQ1_s42_best_esf0.1_predictions.json').name,
                         'SQ1_s42_best_esf0.1_metrics.json')
        self.assertIsNone(oracle_ap.official_metrics_path('/r/x/pred.json'))


@unittest.skipUnless(HAS_COCO, 'needs pycocotools')
class CocoTests(unittest.TestCase):
    """Hand-computed APs for the toy case (one class with GT, 101 recall points, 10 IoU thresholds)."""

    def run_toy(self, metrics=None):
        import contextlib
        import io
        from pycocotools.coco import COCO
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gt.json'
            path.write_text(json.dumps(toy_dataset()))
            with contextlib.redirect_stdout(io.StringIO()):
                gt = COCO(str(path))
            pred = Path(tmp) / 'best_predictions.json'
            pred.write_text(json.dumps({'ids': [1], 'results': toy_dets()}))
            if metrics is not None:
                (Path(tmp) / 'best_metrics.json').write_text(json.dumps(metrics))
            return oracle_ap.analyse(pred, gt, list(range(6)), [1], 0.1)

    def test_hand_computed_aps(self):
        out = self.run_toy()
        ap = {v: out['variants'][v]['native']['1'] for v in oracle_ap.VARIANTS}
        half = 51 * 0.5 / 101  # precision 1/2 up to recall 1/2 (recall points 0..0.50)
        # base: the background box ranks first; GT 1 found (IoU 0.818, so up to the 0.80 threshold), GT 2 never
        self.assertAlmostEqual(ap['base']['ap50'], half)
        self.assertAlmostEqual(ap['base']['ap75'], half)
        self.assertAlmostEqual(ap['base']['ap50_95'], 7 * half / 10)
        for v in ('score_cls', 'score_iou'):  # same boxes, the background box now last
            self.assertAlmostEqual(ap[v]['ap50_95'], 7 * (51 / 101) / 10)
        self.assertAlmostEqual(ap['box_fine']['ap50_95'], half)  # GT 1 exact at every threshold, still behind the FP
        self.assertAlmostEqual(ap['box']['ap50_95'], 2 / 3)     # both exact, precision 2/3 at full recall
        self.assertAlmostEqual(ap['both']['ap50_95'], 1.0)
        self.assertEqual(out['official_check']['status'], 'not found')
        # the 1280 sqrt cells: both GT are 20 px, so the 16-32 cell is the class AP; the others are empty
        cells = out['variants']['box']['r1280_sqrt']['1']
        self.assertAlmostEqual(cells['16-32']['ap50_95'], 2 / 3)
        self.assertIsNone(cells['<8']['ap50_95'])
        self.assertEqual(out['coverage']['1']['16-32']['associated'], 2)
        text = oracle_ap.markdown({'images': 1, 'assoc_iou': 0.1, 'runs': {'toy': out},
                                   'classes': {str(i): n for i, n in enumerate(CLASSES)}}, ['toy'])
        self.assertIn('| toy | porosity | 16-32 |', text)

    def test_official_check(self):
        half = 51 * 0.5 / 101
        good = {'ap50_95': 7 * half / 10, 'per_class': {'porosity': {'category_id': 1, 'ap50_95': 7 * half / 10}}}
        self.assertEqual(self.run_toy(good)['official_check']['status'], 'ok')
        bad = {'ap50_95': 0.3, 'per_class': {}}
        with self.assertRaises(SystemExit):
            self.run_toy(bad)


if __name__ == '__main__':
    unittest.main()
