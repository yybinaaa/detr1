"""Regression checks for COCO recall, missing legacy fields and exported reports.

Run with Python + numpy; the real COCO matching check also runs when pycocotools
is available. No model weights, GPU or server dataset are needed.
"""
import contextlib
import copy
import csv
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import summarize
import unified_eval


def evaluator_fixture():
    # Deliberately put area='all' and maxDets=100 away from the final/default slot.
    precision = np.full((2, 4, 6, 2, 3), -1.0)
    recall = np.full((2, 6, 2, 3), -1.0)
    for k in range(5):
        precision[0, :, k, 1, 1] = .2 + .1 * k
        precision[1, :, k, 1, 1] = .1 + .1 * k
        recall[0, k, 1, 1] = .2 * (k + 1)
        recall[1, k, 1, 1] = .1 * (k + 1)
        # Different values at maxDets=300 catch accidental use of the last slot.
        precision[:, :, k, 1, 2] = .99
        recall[:, k, 1, 2] = .99
    stats = np.full(12, -1.0)
    stats[0], stats[1], stats[8] = .35, .4, .45
    return SimpleNamespace(
        params=SimpleNamespace(areaRngLbl=['small', 'all'], maxDets=[1, 100, 300],
                               iouThrs=np.array([.5, .75]), catIds=[10, 20, 30, 40, 50, 60]),
        eval={'precision': precision, 'recall': recall}, stats=stats,
    )


def report_fixture(ap, legacy=False):
    per_class = {}
    for name in common.CLASSES:
        per_class[name] = {'category_id': common.CLASSES.index(name), 'val_boxes': 3,
                           'ap50_95': ap, 'ap50': ap + .1, 'recall_at_p90': ap - .1,
                           'miss_rate_at_fppi1': 1 - ap}
        if not legacy:
            per_class[name].update(ar100=ap + .1, ar50_100=ap + .15)
    metrics = [-1.0] * 12
    metrics[0], metrics[1], metrics[2], metrics[8] = ap, ap + .1, ap - .1, ap + .1
    result = {'ap50_95': ap, 'ap50': ap + .1, 'ap75': ap - .1, 'metrics': metrics,
              'images': 2, 'per_class': per_class, 'worst_class': common.CLASSES[0],
              'size_ap_1280': {'small': ap}, 'settings': {'coco_summary_max_dets': 100}}
    if not legacy:
        result.update(ar100=ap + .1, ar50_100=ap + .15)
    return result


def matrix_fixture():
    return {
        'output_root': 'outputs', 'seeds': [42, 43, 44],
        'experiments': {
            'A1': {'family': 'rtdetr', 'title': 'RT-DETR-R50', 'epochs': 120,
                   'resize': 'stretch', 'augment': 'native'},
            'A3': {'family': 'yolo', 'title': 'YOLO26-n', 'epochs': 200, 'augment': 'heavy'},
        },
        'main_table': {'RT-DETR-R50': ['A1'], 'YOLO26-n': ['A3']},
        'controlled': [], 'stages': {2: {'seeds': [43, 44]}},
    }


def runs_fixture():
    runs = {}
    for exp in ['A1', 'A3']:
        for seed, ap in [(42, .4), (43, .6), (44, .5)]:
            runs[(exp, seed)] = {'experiment': exp, 'seed': seed, 'last': report_fixture(ap, seed == 44),
                                 'best': report_fixture(ap + .02, seed == 44), 'epochs_planned': 120,
                                 'convergence': {'status': 'incomplete', 'epochs': 0, 'planned': 120}}
    return runs


class MetricReportingTests(unittest.TestCase):
    def test_coco_recall_slices_and_absent_category(self):
        overall, categories = unified_eval.standard_metrics(evaluator_fixture())
        self.assertAlmostEqual(overall['ap50_95'], .35)
        self.assertAlmostEqual(overall['ap50'], .4)
        self.assertAlmostEqual(overall['ar100'], .45)
        self.assertAlmostEqual(overall['ar50_100'], .6)
        self.assertAlmostEqual(categories[10]['ar100'], .15)
        self.assertAlmostEqual(categories[10]['ar50_100'], .2)
        self.assertTrue(all(value is None for value in categories[60].values()))
        for key in summarize.METRIC_KEYS:
            valid = [c[key] for c in categories.values() if c[key] is not None]
            self.assertAlmostEqual(sum(valid) / len(valid), overall[key])

    def test_summary_mismatch_is_rejected(self):
        ev = evaluator_fixture()
        ev.stats[8] = .9
        with self.assertRaisesRegex(ValueError, 'ar100'):
            unified_eval.standard_metrics(ev)

    def test_absent_metrics_are_not_zero_or_nan(self):
        self.assertIsNone(unified_eval.mean_valid(np.array([-1, -1])))
        self.assertIsNone(unified_eval.miss_rate_at_fppi([], [], 0, 2)['miss_rate_at_fppi1'])
        self.assertIsNone(summarize.stat([None, float('nan')]))
        self.assertIsNone(summarize.stat([35.0])['std'])

    def test_full_report_checks_split_before_reading_predictions(self):
        with patch.object(common, 'verify_split', side_effect=SystemExit('split verification failed')) as check:
            with self.assertRaisesRegex(SystemExit, 'split verification failed'):
                unified_eval.evaluate('missing_predictions.json', 'missing_annotations.json', fast=False)
            check.assert_called_once_with()

    def test_legacy_ar100_fallback_does_not_invent_class_or_iou50_recall(self):
        report = report_fixture(.5, legacy=True)
        self.assertAlmostEqual(summarize.metric_value(report, 'ar100'), .6)
        self.assertIsNone(summarize.metric_value(report, 'ar50_100'))
        self.assertIsNone(summarize.metric_value(report, 'ar100', 'weld'))
        self.assertAlmostEqual(summarize.metric_value(report, 'recall_at_p90', 'weld'), .4)
        self.assertIsNone(summarize.metric_value(report, 'ar100', 'missing'))
        report['metrics'][8] = -1
        self.assertIsNone(summarize.metric_value(report, 'ar100'))

    def test_sample_std_and_actual_seed_coverage(self):
        table = summarize.per_experiment(runs_fixture(), matrix_fixture())
        self.assertAlmostEqual(table['A1']['ap50_95']['mean'], 50)
        self.assertAlmostEqual(table['A1']['ap50_95']['std'], 10)
        self.assertEqual(table['A1']['ar100']['n'], 3)
        self.assertEqual(table['A1']['ar50_100']['seeds'], [42, 43])
        self.assertAlmostEqual(table['A1']['ar50_100']['mean'], 65)
        self.assertAlmostEqual(table['A1']['ar50_100']['std'], math.sqrt(200))
        self.assertEqual(table['A1']['per_class_metrics']['weld']['ar100']['n'], 2)
        self.assertIsNone(table['A1']['seed_metrics'][44]['per_class']['weld']['ar100'])

    def test_csv_json_preserve_missing_values_and_best_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            rows, aggregates = summarize.write_metric_details(out, runs_fixture(), matrix_fixture())
            self.assertEqual(len(rows), 2 * 3 * 2 * 7)
            missing = next(r for r in rows if r['experiment'] == 'A3' and r['seed'] == 44
                           and r['checkpoint'] == 'last' and r['class'] == 'weld')
            self.assertIsNone(missing['ar100'])
            self.assertIsNone(missing['ar50_100'])
            with (out / 'per_seed_metrics.csv').open(encoding='utf-8', newline='') as handle:
                csv_rows = list(csv.DictReader(handle))
            csv_missing = next(r for r in csv_rows if r['experiment'] == 'A3' and r['seed'] == '44'
                               and r['checkpoint'] == 'last' and r['class'] == 'weld')
            self.assertEqual(csv_missing['ar100'], '')
            self.assertEqual(csv_missing['max_dets'], '100')
            self.assertEqual(csv_missing['units'], 'percent')
            raw = json.loads((out / 'metric_details.json').read_text())
            json.dumps(raw, allow_nan=False)
            self.assertEqual(len(raw['aggregates']), len(aggregates))
            best = [r for r in aggregates if r['checkpoint'] == 'best']
            self.assertTrue(best)
            ar = next(r for r in aggregates if r['experiment'] == 'A3' and r['checkpoint'] == 'last'
                      and r['class'] == 'weld' and r['metric'] == 'ar100')
            self.assertEqual(ar['seeds'], [42, 43])
            self.assertEqual(ar['std_ddof'], 1)

    def test_main_markdown_csv_include_yolo_n_and_all_four_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root, out = Path(temp), Path(temp) / 'summary'
            mx = matrix_fixture()
            for (exp, seed), row in runs_fixture().items():
                run = root / 'outputs' / f'{exp}_s{seed}'
                (run / 'eval').mkdir(parents=True)
                for checkpoint in ['last', 'best']:
                    (run / 'eval' / f'{checkpoint}_metrics.json').write_text(json.dumps(row[checkpoint]))
                (run / 'comparison_run.json').write_text(json.dumps({'epochs': 120}))
            with patch.object(common, 'matrix', return_value=mx), \
                    patch.object(common, 'resolve', side_effect=lambda p: root / p), \
                    patch.object(summarize, 'plots', return_value=[]), \
                    patch.object(summarize, 'frozen_stage2_selection', return_value={}), \
                    patch.object(sys, 'argv', ['summarize.py', '--output', str(out)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                summarize.main()
            md = (out / 'summary.md').read_text(encoding='utf-8')
            self.assertIn('YOLO26-n', md.split('## 表 10')[0])
            self.assertIn('AR50_100', md)
            self.assertIn('## 每个种子的六类指标', md)
            self.assertIn('maxDets=100', md)
            self.assertIn('样本标准差', md)
            self.assertIn('部分算子 GFLOPs', md)
            with (out / 'per_class.csv').open(encoding='utf-8', newline='') as handle:
                reader = csv.DictReader(handle)
                self.assertIn('YOLO26-n', reader.fieldnames)
                class_rows = list(reader)
            self.assertEqual(len(class_rows), 6 * 4)
            self.assertEqual({r['metric'] for r in class_rows}, {'AP50:95', 'AP50', 'AR100', 'AR50_100'})
            result = json.loads((out / 'summary.json').read_text())
            json.dumps(result, allow_nan=False)
            self.assertEqual(result['metric_protocol']['max_detections'], 100)
            self.assertIsNone(result['flops_protocol']['total_gflops'])
            self.assertIn('partial', result['flops_protocol']['flops_scope'])
            self.assertEqual(result['per_experiment']['A3']['ar50_100']['n'], 2)

    @unittest.skipUnless(importlib.util.find_spec('pycocotools'), 'optional real COCO evaluator is unavailable')
    def test_real_coco_matching_keeps_iou50_recall_distinct(self):
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        gt = COCO()
        gt.dataset = {'info': {}, 'images': [{'id': 1, 'width': 100, 'height': 100}],
                      'categories': [{'id': 1, 'name': 'weld'}, {'id': 2, 'name': 'absent'}],
                      'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1,
                                       'bbox': [10, 10, 10, 10], 'area': 100, 'iscrowd': 0}]}
        with contextlib.redirect_stdout(io.StringIO()):
            gt.createIndex()
            # IoU=0.64: matches at .50/.55/.60 but not at .65 or above.
            dt = gt.loadRes([{'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 8, 8], 'score': .9}])
            ev = COCOeval(gt, dt, 'bbox')
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        overall, classes = unified_eval.standard_metrics(ev)
        self.assertAlmostEqual(overall['ar100'], .3)
        self.assertAlmostEqual(overall['ar50_100'], 1.0)
        self.assertAlmostEqual(classes[1]['ar50_100'], 1.0)
        self.assertTrue(all(v is None for v in classes[2].values()))


if __name__ == '__main__':
    unittest.main()
