"""Regressions for image replacement, FP32 mismatches and stale export bindings."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant.fp32_verification import require_verified_engine, require_verified_fp32, verify_fp32


class ImageIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patches = [patch.object(common, 'DATA_ROOT', self.root / 'data'),
                        patch.object(common, 'SPLIT_MANIFEST', self.root / 'manifest.json')]
        for item in self.patches:
            item.start()
        for split in ('train', 'val'):
            for kind in ('images', 'labels'):
                (common.DATA_ROOT / kind / split).mkdir(parents=True)
            (common.DATA_ROOT / 'images' / split / 'image.jpg').write_bytes(split.encode())
            (common.DATA_ROOT / 'labels' / split / 'image.txt').write_text('0 .5 .5 .1 .1\n')
        (common.DATA_ROOT / 'annotations').mkdir()
        for split in ('train', 'val'):
            common.annotation_path(split).write_text('{}')
        common.save_json(common.SPLIT_MANIFEST, {'fingerprint': common.quick_fingerprint(), 'problem_counts': {}})

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_unchanged_content_is_valid(self):
        self.assertIn('images/val', common.verify_split())

    def test_same_name_image_replacement_is_rejected(self):
        (common.DATA_ROOT / 'images/val/image.jpg').write_bytes(b'replaced')
        with self.assertRaisesRegex(SystemExit, 'images/val'):
            common.verify_split()

    def test_each_independent_check_reads_every_image(self):
        common.verify_split()
        with patch.object(common, 'sha256', wraps=common.sha256) as hashed:
            common.verify_split()
        images_root = common.DATA_ROOT / 'images'
        image_reads = [Path(c.args[0]) for c in hashed.call_args_list
                       if Path(c.args[0]).is_relative_to(images_root)]
        self.assertCountEqual(image_reads, [images_root / split / 'image.jpg' for split in ('train', 'val')])

    def test_same_size_rewrite_with_unchanged_stat_is_rejected(self):
        image = common.DATA_ROOT / 'images/val/image.jpg'
        original_stat = image.stat()
        real_stat = Path.stat

        def unchanged_image_stat(path, *args, **kwargs):
            return original_stat if path == image else real_stat(path, *args, **kwargs)

        # Simulate a filesystem whose timestamp resolution leaves the entire stat
        # signature unchanged after a same-size rewrite. The bytes must still be read.
        with patch.object(Path, 'stat', unchanged_image_stat):
            common.verify_split()
            image.write_bytes(b'xxx')
            self.assertEqual(image.stat(), original_stat)
            self.assertEqual(image.stat().st_size, len(b'xxx'))
            with self.assertRaisesRegex(SystemExit, 'images/val'):
                common.verify_split()

    def test_new_image_is_rejected(self):
        (common.DATA_ROOT / 'images/train/extra.jpg').write_bytes(b'extra')
        with self.assertRaisesRegex(SystemExit, 'images/train'):
            common.verify_split()


class FP32BindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name)
        (self.run / 'quant').mkdir()
        (self.run / 'eval').mkdir()
        self.fingerprint = {'instances_val.json': 'test', 'images/val': 'test'}
        self.annotation = self.run / 'annotation.json'
        common.save_json(self.annotation, {'images': [{'id': 1}]})
        self.onnx = self.run / 'quant/model.onnx'
        self.onnx.write_bytes(b'onnx')
        checkpoint = self.run / 'checkpoint.pth'
        checkpoint.write_bytes(b'checkpoint')
        reference_predictions = self.run / 'eval/last_predictions.json'
        candidate_predictions = self.run / 'quant/onnxruntime_fp32_predictions.json'
        common.save_json(reference_predictions, {'checkpoint_sha256': common.sha256(checkpoint),
                        'split_fingerprint': self.fingerprint, 'experiment': 'A1', 'seed': 42})
        common.save_json(candidate_predictions, {'backend': 'onnxruntime', 'precision': 'fp32', 'engine': str(self.onnx)})
        self.candidate = self.run / 'quant/onnxruntime_fp32_metrics.json'
        metric = {name: 0.5 for name in ('ap50_95', 'ap50', 'ar100', 'ar50_100')}
        metric.update(images=1, annotations_sha256=common.sha256(self.annotation),
                      per_class={name: {key: 0.5 for key in ('ap50_95', 'ap50', 'ar100', 'ar50_100')} for name in common.CLASSES})
        common.save_json(self.run / 'eval/last_metrics.json', {**metric, 'predictions': str(reference_predictions)})
        common.save_json(self.candidate, {**metric, 'predictions': str(candidate_predictions)})
        common.save_json(self.run / 'quant/export.json', {'experiment': 'A1', 'seed': 42, 'weights_selection': 'last',
                        'onnx': str(self.onnx), 'onnx_sha256': common.sha256(self.onnx),
                        'checkpoint': str(checkpoint), 'checkpoint_sha256': common.sha256(checkpoint),
                        'split_fingerprint': self.fingerprint})
        self.patches = [patch.object(common, 'verify_split', return_value=self.fingerprint),
                        patch.object(common, 'annotation_path', return_value=self.annotation)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_full_matching_reference_authorizes_build(self):
        self.assertEqual(verify_fp32(self.run, self.candidate)['status'], 'passed')
        self.assertEqual(require_verified_fp32(self.run)['status'], 'passed')

    def test_one_class_mismatch_blocks_build(self):
        metric = json.loads(self.candidate.read_text())
        metric['per_class']['porosity']['ar100'] += .011
        common.save_json(self.candidate, metric)
        with self.assertRaisesRegex(ValueError, 'porosity.ar100'):
            verify_fp32(self.run, self.candidate)
        with self.assertRaisesRegex(ValueError, 'has not passed'):
            require_verified_fp32(self.run)

    def test_small_backend_noise_passes_and_is_recorded(self):
        metric = json.loads(self.candidate.read_text())
        metric['ap50_95'] += .0009
        metric['per_class']['undercut']['ap50_95'] -= .009
        common.save_json(self.candidate, metric)
        report = verify_fp32(self.run, self.candidate)
        self.assertEqual(report['status'], 'passed')
        self.assertAlmostEqual(report['max_abs_delta_overall'], .0009)
        self.assertAlmostEqual(report['max_abs_delta_class'], .009)

    def test_overall_mismatch_blocks_build(self):
        metric = json.loads(self.candidate.read_text())
        metric['ap50'] -= .002
        common.save_json(self.candidate, metric)
        with self.assertRaisesRegex(ValueError, 'overall.ap50'):
            verify_fp32(self.run, self.candidate)

    def test_overall_recall_allows_one_box_but_not_more(self):
        metric = json.loads(self.candidate.read_text())
        metric['ar50_100'] += .0011  # A2 seed 42: one more matched box in a ~150-box class
        common.save_json(self.candidate, metric)
        self.assertEqual(verify_fp32(self.run, self.candidate)['status'], 'passed')
        metric['ar50_100'] += .0015
        common.save_json(self.candidate, metric)
        with self.assertRaisesRegex(ValueError, 'overall.ar50_100'):
            verify_fp32(self.run, self.candidate)

    def test_class_recall_allows_one_box_of_a_small_class(self):
        # #179 NEU-KDG18 seed 44: a 59-box class moved AR100 by 6 of 590 box-threshold matches (-1.017 points)
        boxes = [{'id': i + 1, 'image_id': 1, 'category_id': 1 if i < 59 else 0, 'iscrowd': 0} for i in range(259)]
        common.save_json(self.annotation, {'images': [{'id': 1}], 'annotations': boxes,
                                           'categories': [{'id': i, 'name': n} for i, n in enumerate(common.CLASSES)]})
        for path in (self.run / 'eval/last_metrics.json', self.candidate):
            metric = json.loads(path.read_text())
            metric['annotations_sha256'] = common.sha256(self.annotation)
            common.save_json(path, metric)
        metric = json.loads(self.candidate.read_text())
        metric['per_class']['porosity']['ar100'] -= 6 / 590
        common.save_json(self.candidate, metric)
        report = verify_fp32(self.run, self.candidate)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['class_boxes']['porosity'], 59)
        self.assertAlmostEqual(report['class_recall_tolerance']['porosity'], 1 / 59)
        self.assertEqual(report['class_recall_tolerance']['overlap'], .01)  # 200 boxes: the 1-point bound
        metric['per_class']['porosity']['ar100'] -= 7 / 590  # more than one box
        common.save_json(self.candidate, metric)
        with self.assertRaisesRegex(ValueError, 'porosity.ar100'):
            verify_fp32(self.run, self.candidate)
        metric['per_class']['porosity']['ar100'] += 13 / 590
        metric['per_class']['porosity']['ap50_95'] += .011  # per-class AP keeps 1 point
        common.save_json(self.candidate, metric)
        with self.assertRaisesRegex(ValueError, 'porosity.ap50_95'):
            verify_fp32(self.run, self.candidate)

    def test_changed_onnx_invalidates_verified_record(self):
        verify_fp32(self.run, self.candidate)
        self.onnx.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'stale: onnx'):
            require_verified_fp32(self.run)

    def test_subset_cannot_authorize_build(self):
        self.assertEqual(verify_fp32(self.run, self.candidate, full_validation=False)['status'], 'not_verified')
        with self.assertRaisesRegex(ValueError, 'full quant-eval'):
            require_verified_fp32(self.run)

    def test_nonfinite_metric_is_rejected(self):
        metric = json.loads(self.candidate.read_text())
        metric['ap50'] = float('nan')
        common.save_json(self.candidate, metric)
        with self.assertRaisesRegex(ValueError, 'valid overall.ap50'):
            verify_fp32(self.run, self.candidate)

    def test_wrong_checkpoint_reference_is_rejected(self):
        path = self.run / 'eval/last_predictions.json'
        value = json.loads(path.read_text())
        value['checkpoint_sha256'] = 'wrong'
        common.save_json(path, value)
        with self.assertRaisesRegex(ValueError, 'different checkpoint'):
            verify_fp32(self.run, self.candidate)

    def test_stale_or_modified_tensorrt_engine_is_rejected(self):
        verify_fp32(self.run, self.candidate)
        engine = self.run / 'quant/fp16.engine'
        engine.write_bytes(b'engine')
        build = {'precision': 'fp16', 'onnx_sha256': 'old-export', 'engine_sha256': common.sha256(engine)}
        common.save_json(self.run / 'quant/fp16_build.json', build)
        with self.assertRaisesRegex(ValueError, 'another export'):
            require_verified_engine(self.run, 'fp16')
        build['onnx_sha256'] = common.sha256(self.onnx)
        common.save_json(self.run / 'quant/fp16_build.json', build)
        self.assertEqual(require_verified_engine(self.run, 'fp16')['status'], 'passed')
        engine.write_bytes(b'changed-engine')
        with self.assertRaisesRegex(ValueError, 'engine hash'):
            require_verified_engine(self.run, 'fp16')


if __name__ == '__main__':
    unittest.main()
