"""CPU-only identity, sample selection and inference isolation regressions."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_run import (IdleGpuGuard, checkpoint_path, sample_indices, validate_completion,
                           validate_identity, validate_rtdetr_checkpoint_config,
                           validate_yolo_checkpoint_args, yolo_detections)
import common


class RunBenchmarkTests(unittest.TestCase):
    def test_checkpoint_selection_uses_trained_weights(self):
        run = Path('/experiments/A1_s42')
        self.assertEqual(checkpoint_path(run, 'rtdetr', 'last'), run / 'checkpoint.pth')
        self.assertEqual(checkpoint_path(run, 'rtdetr', 'best'), run / 'best.pth')
        self.assertEqual(checkpoint_path(run, 'yolo', 'last'), run / 'weights/last.pt')
        with self.assertRaises(ValueError):
            checkpoint_path(run, 'dino', 'last')

    def test_sample_selection_covers_split_without_duplicates(self):
        samples = sample_indices(349, 8)
        self.assertEqual(samples[0], 0)
        self.assertEqual(samples[-1], 348)
        self.assertEqual(len(set(samples)), 8)
        self.assertEqual(sample_indices(3, 10), [0, 1, 2])
        with self.assertRaises(ValueError):
            sample_indices(0, 8)

    def test_identity_rejects_other_seed_or_data(self):
        meta = {'experiment': {'id': 'A1', 'family': 'rtdetr'}, 'seed': 42,
                'split_fingerprint': {'images/val': 'frozen'}}
        self.assertEqual(validate_identity(meta, meta['split_fingerprint'], 'A1', 42)['id'], 'A1')
        for exp, seed, fingerprint in [('A2', 42, meta['split_fingerprint']),
                                       ('A1', 43, meta['split_fingerprint']), ('A1', 42, {})]:
            with self.assertRaises(ValueError):
                validate_identity(meta, fingerprint, exp, seed)

    def test_end_to_end_output_shape_is_required(self):
        output = SimpleNamespace(ndim=3, shape=(1, 300, 6))
        self.assertIs(yolo_detections((output, {})), output)
        with self.assertRaises(ValueError):
            yolo_detections(SimpleNamespace(ndim=3, shape=(1, 10, 100)))

    def test_successful_epoch_count_alone_does_not_authorize_formal_report(self):
        for report in [{'status': 'running', 'training_completed': True}, {'status': 'completed'}]:
            with self.assertRaises(ValueError):
                validate_completion(report, 'yolo')
        validate_completion({'status': 'completed', 'training_completed': True}, 'yolo')
        validate_completion({'status': 'success', 'training_completed': True}, 'rtdetr')

    def test_checkpoint_configuration_cannot_claim_the_other_seed_or_data(self):
        config = {'seed': 42, 'model': 'rtdetr', 'classes': common.CLASSES, 'num_classes': 6,
                  'dataset_root': str(common.DATA_ROOT), 'annotations_sha256': {},
                  'native_config_sha256': 'architecture', 'size': 1280, 'comparison': {'experiment': 'A1'}}
        validate_rtdetr_checkpoint_config(config, config, {'seed': 42})
        for key, value in [('seed', 43), ('dataset_root', '/mixed'), ('native_config_sha256', 'other')]:
            with self.assertRaises(ValueError):
                validate_rtdetr_checkpoint_config({**config, key: value}, config, {'seed': 42})

    def test_yolo_native_args_bind_seed_data_scale_and_planned_epochs(self):
        meta = {'seed': 42, 'epochs': 200, 'experiment': {'scale': 'l'}}
        args = {'seed': 42, 'data': str(common.DATA_ROOT / 'data.yaml'), 'epochs': 200, 'imgsz': 1280}
        validate_yolo_checkpoint_args(args, meta, 'l', False)
        for key, value in [('seed', 43), ('data', '/mixed/data.yaml'), ('epochs', 120), ('imgsz', 640)]:
            with self.assertRaises(ValueError):
                validate_yolo_checkpoint_args({**args, key: value}, meta, 'l', False)
        with self.assertRaises(ValueError):
            validate_yolo_checkpoint_args(args, meta, 'x', False)

    def test_other_gpu_process_is_rejected_without_signalling_it(self):
        fake = SimpleNamespace(nvmlInit=lambda: None, nvmlDeviceGetCount=lambda: 1,
                               nvmlDeviceGetHandleByIndex=lambda i: i,
                               nvmlDeviceGetComputeRunningProcesses=lambda h: [SimpleNamespace(pid=9999999)])
        with patch.dict(sys.modules, pynvml=fake), self.assertRaisesRegex(RuntimeError, 'other compute PIDs'):
            with IdleGpuGuard(True):
                self.fail('must not begin benchmark')

    def test_later_competing_process_is_retained_in_record(self):
        values = iter([[], [SimpleNamespace(pid=9999999)]])
        fake = SimpleNamespace(nvmlInit=lambda: None, nvmlDeviceGetCount=lambda: 1,
                               nvmlDeviceGetHandleByIndex=lambda i: i,
                               nvmlDeviceGetComputeRunningProcesses=lambda h: next(values))
        with patch.dict(sys.modules, pynvml=fake):
            with IdleGpuGuard(True, interval=1000) as guard:
                pass
        self.assertFalse(guard.record()['valid'])
        self.assertEqual(guard.record()['other_compute_pids'], [9999999])
        with self.assertRaises(RuntimeError):
            guard.require_idle()


if __name__ == '__main__':
    unittest.main()
