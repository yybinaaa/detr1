import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_steps as gs
from quant.gray_report import verify_evaluation


class StepTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(gs.PAIRS['p30'][2], 'NEUC050-R18A')
        self.assertEqual(gs.PAIRS['p31'][2], 'NEU-KDG18')
        self.assertEqual(gs.PAIRS['p32'][2], 'LW-KDG18')
        seen = set()
        for stq, ft, _ in gs.PAIRS.values():
            self.assertEqual(gs.MODELS[stq], gs.MODELS[ft])
            for exp in (stq, ft):
                for seed in gs.p1.SEEDS:
                    for step in gs.STEPS:
                        for tag in gs.PRECISIONS:
                            seen.add((exp, seed, step, tag))
        self.assertEqual(len(seen), 72)

    def test_test_and_validation_records_cannot_mix(self):
        common = dict(engine_sha256='verified', engine_tag='int8', backend='tensorrt',
                      precision='int8', split='val', preprocess='default', image_domain=None)
        lat = dict(common, execute_only_ms={'runs': 3, 'samples_ms': [2, 4, 1]}, engine_mb=30)
        pred = dict(common, ids=[1, 2])
        build = dict(engine_sha256='verified', split_fingerprint={'instances_val.json': 'val',
                                                                 'instances_test.json': 'test'})
        met = dict(images=2, annotations_sha256='val', split_fingerprint=build['split_fingerprint'],
                   metrics=[.45], ap50_95=.45)
        def run(m=met, p=pred, **kw):
            return verify_evaluation('int8', build, m, lat, p, [1, 2], **kw)
        self.assertEqual(run(split='val')['ap_pp'], 45)
        with self.assertRaises(ValueError):
            run()
        with self.assertRaises(ValueError):
            run(split='train')
        with self.assertRaises(ValueError):
            run(m=dict(met, annotations_sha256='test'), split='val')
        with self.assertRaises(ValueError):
            run(p=dict(pred, split='test'), split='val')

    def test_refuse_looser_gate(self):
        record = dict(experiment='e', seed=42, images=180, tolerance=.001,
                      class_tolerance=.01, recall_tolerance=.002)
        with patch.object(gs, 'require_verified_fp32', return_value=record), \
                patch.object(gs.common, 'sha256', return_value='verified'):
            self.assertEqual(gs.verify_gate(Path('.'), 'e', 42, 180), 'verified')
            for key in ('tolerance', 'class_tolerance', 'recall_tolerance'):
                record[key] *= 2
                with self.assertRaises(ValueError):
                    gs.verify_gate(Path('.'), 'e', 42, 180)
                record[key] /= 2

    def test_no_gpu_on_report_or_partial_records(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gs.p1, 'invoke') as invoke:
            run = Path(tmp)
            paths = [run / 'a', run / 'b']
            self.assertFalse(gs.ensure(paths, 'check', 'evaluate', {}, run))
            with self.assertRaises(ValueError):
                gs.ensure(paths, 'report', 'evaluate', {}, run)
            paths[0].write_text('a')
            with self.assertRaises(ValueError):
                gs.ensure(paths, 'run', 'evaluate', {}, run)
            paths[1].write_text('b')
            self.assertTrue(gs.ensure(paths, 'run', 'evaluate', {}, run))
            invoke.assert_not_called()

    def test_strict_gate_checks_both_backends(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            gate = dict(experiment='e', seed=42, images=180, tolerance=.001, class_tolerance=.01,
                        recall_tolerance=.002, bindings={})
            for key, name in [('reference_predictions', 'eval/custom_predictions.json'),
                              ('candidate_predictions', 'quant/onnxruntime_fp32_predictions.json')]:
                file = run / name
                file.parent.mkdir()
                file.write_text(json.dumps(dict(tf32=False, batch_size=1)))
                gate['bindings'][key] = {'path': str(file)}
            with patch.object(gs, 'require_verified_fp32', return_value=gate), \
                    patch.object(gs.common, 'sha256', return_value='ok'):
                self.assertEqual(gs.verify_gate(run, 'e', 42, 180, strict=True), 'ok')
                for binding in gate['bindings'].values():
                    for wrong in ({}, dict(tf32=True, batch_size=1), dict(tf32=False, batch_size=4)):
                        Path(binding['path']).write_text(json.dumps(wrong))
                        with self.assertRaisesRegex(ValueError, 'matched FP32'):
                            gs.verify_gate(run, 'e', 42, 180, strict=True)
                    Path(binding['path']).write_text(json.dumps(dict(tf32=False, batch_size=1)))

    def test_recheck_preserves_original_and_requires_metric_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gs.common, 'verify_split', return_value={'val': 'x'}):
            base = Path(tmp)
            run = base / 'new'
            (run / 'quant').mkdir(parents=True)
            self.assertIsNone(gs.failed_gate(run, 'e', 42, 180, 'ck'))
            record = base / 'fp32_verification.json'
            gate = dict(experiment='e', seed=42, images=180, tolerance=.001, class_tolerance=.01,
                        recall_tolerance=.002, bindings={}, status='failed', full_validation=True,
                        split_fingerprint={'val': 'x'}, error='FP32 metric mismatch: overall.ar50_100')
            for key in ('onnx', 'checkpoint', 'export', 'annotations', 'reference_metrics', 'candidate_metrics',
                        'reference_predictions', 'candidate_predictions'):
                f = base / key
                f.write_text(json.dumps({'name': key}))
                gate['bindings'][key] = dict(path=str(f), sha256=gs.common.sha256(f))
            ck = gs.common.sha256(base / 'checkpoint')
            record.write_text(json.dumps(gate))
            try:
                (run / 'initial_fp32_failure.json').symlink_to(record)
            except OSError as exc:
                self.skipTest(f'No symbolic links: {exc}')
            (run / 'quant/model.onnx').symlink_to(base / 'onnx')
            (run / 'quant/export.json').symlink_to(base / 'export')
            self.assertEqual(gs.failed_gate(run, 'e', 42, 180, ck), gs.common.sha256(record))
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                gs.failed_gate(run, 'e', 42, 180, 'unrelated')
            for change in (dict(status='passed'), dict(error='changed split'), dict(full_validation=False)):
                record.write_text(json.dumps(dict(gate, **change)))
                with self.assertRaises(ValueError):
                    gs.failed_gate(run, 'e', 42, 180, ck)
            record.write_text(json.dumps(gate))
            (base / 'onnx').write_text('modified')
            with self.assertRaisesRegex(ValueError, 'Original onnx changed'):
                gs.failed_gate(run, 'e', 42, 180, ck)

    def test_linked_runs_are_read_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gs.p1, 'invoke') as invoke:
            run = Path(tmp)
            with patch.object(Path, 'is_symlink', lambda p: p == run):
                with self.assertRaisesRegex(ValueError, 'linked run'):
                    gs.ensure([run / 'missing'], 'run', 'evaluate', {}, run)
            invoke.assert_not_called()


if __name__ == '__main__':
    unittest.main()
