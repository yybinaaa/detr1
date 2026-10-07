"""Regression coverage for AP comparison and best-prediction/checkpoint binding."""
import argparse
import ast
import contextlib
import copy
import hashlib
import io
import json
import random
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

from early_stopping import metric_early_stopping_state
from metric_consistency import NAMES, verify_ap_reinference, verify_details_identity


class ConsistencyRegression(unittest.TestCase):
    def test_actual_seed43_difference_preserves_both_measurements(self):
        reference = {'mAP50_95': 0.48784902266358987, 'mAP50': 0.6812698844854135}
        measured = {'mAP50_95': 0.48785576064096453, 'mAP50': 0.6812911960746911}
        result = verify_ap_reinference(measured, reference, context='RT-DETR seed 43')
        self.assertEqual(result['status'], 'within_tolerance')
        self.assertEqual(result['measurements']['mAP50_95']['reference'], reference['mAP50_95'])
        self.assertEqual(result['measurements']['mAP50_95']['reevaluated'], measured['mAP50_95'])

    def test_significant_difference_still_fails(self):
        with self.assertRaisesRegex(ValueError, 'allowed_abs_delta'):
            verify_ap_reinference({'mAP50_95': .49}, {'mAP50_95': .48784902266358987}, context='bad metric')

    def test_invalid_rates_fail(self):
        for value in [float('nan'), float('inf'), -.1, 1.1, True, None]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                verify_ap_reinference({'mAP50_95': value}, {'mAP50_95': .5}, context='invalid rate')

    def details(self):
        return {'status': 'success', 'model': 'rtdetr', 'seed': 43,
                'checkpoint_sha256': 'a' * 64, 'validation_annotation_sha256': 'b' * 64,
                'validation_images': 349, 'overall': dict(mAP50_95=.5, mAP50=.5, AR100=.5, AR50_100=.5),
                'per_class': [dict(category_id=i, **{'class': name}, AP50_95=.5, AP50=.5, AR100=.5, AR50_100=.5) for i, name in enumerate(NAMES)]}

    def test_identity_must_match_exactly(self):
        original = self.details()
        expected = dict(model='rtdetr', seed=43, checkpoint_sha256='a' * 64, annotation_sha256='b' * 64)
        verify_details_identity(original, **expected)
        for key, value in [('checkpoint_sha256', 'c' * 64), ('seed', 44), ('validation_annotation_sha256', 'd' * 64), ('validation_images', 348)]:
            changed = copy.deepcopy(original)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_details_identity(changed, **expected)

    def test_category_macro_average_remains_strict(self):
        details = self.details()
        details['per_class'][0]['AP50_95'] += 1e-5
        with self.assertRaisesRegex(ValueError, 'overall/category'):
            verify_details_identity(details, model='rtdetr', seed=43, checkpoint_sha256='a' * 64, annotation_sha256='b' * 64)

    def test_nonbest_epoch_cannot_replace_best_prediction_snapshot(self):
        # Exercise the real persistence function on CPU, without importing/building a GPU model.
        tree = ast.parse(Path(__file__).with_name('train.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'finalize_epoch')
        scores = iter([.5, .4])
        def evaluate(name, ema, post, loader, args, output, limit):
            score = next(scores)
            metrics = [score] * 12
            (output / 'validation_predictions.json').write_text(json.dumps({'ids': [1], 'results': [{'score': score}]}))
            (output / 'validation_metrics.json').write_text(json.dumps({'metrics': metrics, 'images': 349}))
            return metrics, 349
        namespace = {'evaluate': evaluate, 'json': json, 'hashlib': hashlib, 'shutil': shutil,
                     'random': random, 'np': SimpleNamespace(random=SimpleNamespace(get_state=lambda: [])),
                     'torch': SimpleNamespace(get_rng_state=lambda: [], cuda=SimpleNamespace(get_rng_state_all=lambda: [])),
                     'metric_early_stopping_state': metric_early_stopping_state,
                     'atomic_save': lambda obj, path: path.write_text(json.dumps(obj))}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'finalize_epoch', 'exec'), namespace)
        cli = argparse.Namespace(model='rtdetr', early_stop_patience=20, max_val_images=0)
        def checkpoint(epoch):
            return {'epoch': epoch, 'config': {'seed': 43, 'early_stop_patience': 20,
                                             'annotations_sha256': {'instances_val.json': 'b' * 64}},
                    'training_stats': {}}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory)
            best = namespace['finalize_epoch'](checkpoint(0), cli, None, None, None, None, output, -1)
            metadata = json.loads((output / 'best_validation_provenance.json').read_text())
            for key, filename in [('checkpoint_sha256', 'best.pth'), ('predictions_sha256', 'best_validation_predictions.json'), ('metrics_sha256', 'best_validation_metrics.json')]:
                self.assertEqual(metadata[key], hashlib.sha256((output / filename).read_bytes()).hexdigest())
            before = {name: (output / name).read_bytes() for name in ['best.pth', 'best_validation_predictions.json', 'best_validation_metrics.json', 'best_validation_provenance.json']}
            namespace['finalize_epoch'](checkpoint(1), cli, None, None, None, None, output, best)
            for name, data in before.items():
                self.assertEqual((output / name).read_bytes(), data)
            self.assertNotEqual((output / 'validation_predictions.json').read_bytes(), before['best_validation_predictions.json'])


if __name__ == '__main__':
    unittest.main()
