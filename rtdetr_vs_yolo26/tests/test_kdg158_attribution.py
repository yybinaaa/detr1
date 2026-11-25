"""Regression checks for the historical #158 A joins, operating points and conditional gate."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kdg158_attribution as a


def box(iid, aid, x, **other):
    return {'image_id': iid, 'category_id': 0, 'id': aid, 'bbox': [x, 2, 10, 10], **other}


def det(iid, x, score):
    return {'image_id': iid, 'category_id': 0, 'bbox': [x, 2, 10, 10], 'score': score}


class AttributionTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('pycocotools'), 'needs pycocotools')
    def test_historical_hashes_and_actual_coco_recheck(self):
        from pycocotools.coco import COCO
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'eval').mkdir()
            ck, pred, metric = run / 'best.pth', run / 'eval/best_predictions.json', run / 'eval/best_metrics.json'
            ck.write_bytes(b'test checkpoint')
            ann = run / 'gt.json'
            ann.write_text(json.dumps({'info': {}, 'images': [{'id': 1}, {'id': 2}],
                                       'annotations': [box(1, 42, 3, area=100, iscrowd=0)],
                                       'categories': [{'name': 'porosity', 'id': 0}]}))
            images, cats, _, ann_sha = a.paired.read_gt(ann)
            fp = {'instances_val.json': ann_sha}
            pred.write_text(json.dumps({'experiment': 'KDG18', 'seed': 42, 'weights': 'EMA',
                                        'checkpoint_sha256': a.common.sha256(ck), 'split_fingerprint': fp,
                                        'input_size': 1280, 'ids': [1, 2], 'results': [det(1, 3, .9)]}))
            source = {'images': 2, 'annotations_sha256': ann_sha, 'split_fingerprint': fp,
                      'predictions': str(pred), 'ap50_95': 1., 'ap50': 1., 'ap75': 1.,
                      'per_class': {'porosity': {'ap50_95': 1.}}}
            metric.write_text(json.dumps(source))
            coco = COCO(str(ann))
            ck_sha, p_sha, m_sha = [a.common.sha256(path) for path in (ck, pred, metric)]
            args = ('KDG18', images, cats, coco, ann_sha, fp)
            with patch.object(a.common, 'run_dir', return_value=run):
                _, binding = a.bind_model(*args, (ck_sha, p_sha, m_sha))
                self.assertAlmostEqual(binding['remeasured']['ap50_95'], 1.)
                metric.write_text(json.dumps({**source, 'ap50_95': .9}))
                with self.assertRaisesRegex(ValueError, 'historical'):
                    a.bind_model(*args, (ck_sha, p_sha, m_sha))
                with self.assertRaisesRegex(ValueError, 'reproduced'):
                    a.bind_model(*args, (ck_sha, p_sha, a.common.sha256(metric)))

    def test_two_policies_full_counts_and_same_gt_alignment(self):
        models = a.MODELS
        gt = defaultdict(list, {(0, 1): [box(1, 10, 3), box(1, 11, 3), box(1, 12, 80, iscrowd=1)],
                                (0, 2): [box(2, 20, 5), box(2, 21, 70, ignore=1)]})
        predictions = {}
        for m, score in zip(models, (.4, .8, .65)):
            predictions[m] = defaultdict(list, {
                (0, 1): [det(1, 3, .95), det(1, 80, 1.), det(1, 26, .7), det(1, 47, .6)],
                (0, 2): [det(2, 5, score), det(2, 20, .3), det(2, 40, .2), det(2, 70, 1.)]})
        metrics, rows = a.class_rows(0, 'porosity', [[1], [2]], gt, predictions, {m: {} for m in models})
        self.assertEqual([r['annotation_id'] for r in rows], [10, 11, 20])
        self.assertEqual(rows[0]['frozen'][models[0]]['cause'], 'competition')
        self.assertTrue(rows[1]['own'][models[1]]['hit'])
        # Fold 2's cutoff is fitted on fold 1 of the ORIGINAL model.
        self.assertEqual([rows[-1]['frozen'][m]['cutoff'] for m in models], [.7] * 3)
        self.assertEqual([rows[-1]['frozen'][m]['hit'] for m in models], [False, True, False])
        self.assertEqual(rows[-1]['frozen'][models[0]]['cause'], 'low_score')
        self.assertEqual(metrics['frozen'][models[0]]['ignored_detections'], 2)
        for p, table in metrics.items():
            delta = a.lost_gained(rows, table, p)
            self.assertEqual(delta['gt'], 3)
            self.assertEqual(sum(delta['patterns_original_B0_G2'].values()), 3)
        self.assertEqual(a.lost_gained(rows, metrics['frozen'], 'frozen')['B0_only_gained'], 1)
        self.assertFalse(a.training_gate(rows)['pass'])

    def test_exclusive_causes_and_geometry_precedence(self):
        for covered, expected in [(True, 'covered_class_or_location'), (False, 'encoder_uncovered'),
                                  (None, 'missing_evidence')]:
            enc = {'encoder_iou_ge50': covered, 'raw_decoder': {'iou_ge50': False}}
            self.assertEqual(a.miss_reason(enc, None, .5), expected)
            self.assertEqual(a.miss_reason(enc, .49, .5), 'low_score')
            self.assertEqual(a.miss_reason(enc, .50, .5), 'competition')
        self.assertEqual(a.miss_reason(None, None, None), 'missing_evidence')

    def test_raw_geometry_prioritizes_class_score_and_final_selection(self):
        row = {'best_final_iou': '.5837', 'detector_rank': '0', 'detector_score': '.6200'}
        def cause(r, cutoff=.62, published=None):
            trace = {'encoder_iou_ge50': False, 'raw_decoder': a.raw_decoder(r)}
            return a.miss_reason(trace, published, cutoff)
        self.assertEqual(cause(row, .64), 'low_score')
        self.assertEqual(cause(row, .60), 'raw_eligible_not_published')
        self.assertEqual(cause(row, .60, .58), 'raw_eligible_not_published')
        self.assertEqual(cause(row, .62, .8), 'competition')
        self.assertEqual(cause(row), 'missing_evidence')  # historically rounded cutoff straddled
        self.assertEqual(cause({**row, 'detector_score_full': '.6200000000001'}), 'raw_eligible_not_published')
        self.assertEqual(cause({**row, 'detector_score_full': '.6199999999999'}), 'low_score')
        empty = {'best_final_iou': '.5000', 'detector_rank': '', 'detector_score': ''}
        self.assertEqual(cause(empty), 'missing_evidence')
        self.assertEqual(cause({**empty, 'decoder_iou_ge50': '0'}), 'encoder_uncovered')
        self.assertEqual(cause({'best_final_iou': '.3500'}), 'encoder_uncovered')
        self.assertEqual(cause({}), 'missing_evidence')

    def test_gate_uses_frozen_classed_ids_and_integer_boundaries(self):
        def row(name, i, shared):
            return {'class': name, 'image_id': 39, 'annotation_id': i, 'category_id': a.FOCUS.index(name),
                    'frozen': {m: {'hit': v} for m, v in zip(a.MODELS, (True, False, not shared))}}
        xs = [row('porosity', i, True) for i in range(4)] + [row('spatter', 0, True)]
        xs += [row('porosity', i, False) for i in range(4, 9)]
        self.assertEqual((a.training_gate(xs)['intersection'], a.training_gate(xs)['union']), (5, 10))
        self.assertTrue(a.training_gate(xs)['pass'])
        self.assertFalse(a.training_gate(xs + [row('spatter', 1, False)])['pass'])
        self.assertFalse(a.training_gate([row('porosity', i, True) for i in range(7)])['pass'])
        self.assertIsNone(a.training_gate([])['jaccard'])

    def test_existing_trace_order_and_rounding_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            summary = {'run': {'experiment': 'KDG18', 'seed': 42, 'weights': 'best', 'checkpoint_sha256': 'abc'},
                       'images': 1, 'classes': a.common.CLASSES, 'split': {'x': 1}, 'summary': {'queries': 300}}
            receipt = directory / 'KDG18_s42.json'
            receipt.write_text(json.dumps(summary))
            args = ('KDG18', directory, 'abc', {'x': 1}, {1: {'width': 1280, 'height': 128}},
                    {0: {'name': 'overlap'}}, [box(1, 211, 10), box(1, 15, 20)])
            table = directory / 'KDG18_s42_boxes.csv'
            table.write_text('image_id,gt_index,class,size_px,max_init_iou\n1,1,overlap,10,.5000\n1,0,overlap,10,.7500\n')
            ev, meta = a.load_trace(*args)
            self.assertEqual(meta['rounded_ambiguous'], 1)
            self.assertIsNone(ev[15]['encoder_iou_ge50'])
            self.assertTrue(ev[211]['encoder_iou_ge50'])
            summary['summary']['encoder_box_coverage'] = {'per_class': {'overlap': {'all': {'hits': {'0.5': 2}}}}}
            receipt.write_text(json.dumps(summary))
            self.assertTrue(a.load_trace(*args)[0][15]['encoder_iou_ge50'])
            table.write_text('image_id,gt_index,class,size_px,max_init_iou\n1,0,overlap,10,.75\n')
            self.assertEqual(a.load_trace(*args)[1]['missing_gt_rows'], 1)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                a.load_trace('KDG18', directory, 'wrong', *args[3:])

    def test_historical_folds_reject_reassigned_or_changed_receipt(self):
        images = {i: {'id': i, 'file_name': str(i)} for i in (1, 2)}
        m = {'problem_counts': {}, 'fingerprint': {'instances_val.json': 'ann'}, 'splits': {'val': {
            'annotation_sha256': 'ann', 'images': [{**v, 'sha256': str(k) * 64} for k, v in images.items()]}}}
        folds, _ = a.make_folds(m, images, 'ann', 151)
        ref = {'training_seed': 42, 'fold_seed': 151, 'folds': folds, 'stage': 'best',
               'annotations_sha256': 'ann', 'split_manifest_sha256': 'split'}
        self.assertEqual(a.historical_folds(ref, m, images, 'ann', 'split'), folds)
        with self.assertRaisesRegex(ValueError, 'folds differ'):
            a.historical_folds({**ref, 'folds': folds[::-1]}, m, images, 'ann', 'split')


if __name__ == '__main__':
    unittest.main()
