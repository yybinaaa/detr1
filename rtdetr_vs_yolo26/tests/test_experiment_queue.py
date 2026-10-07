"""Queue protocol/recovery guards; no training or GPU allocation in these checks."""
import copy
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import common
import run_experiment_queue as queue


class QueueChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.here = self.root / 'rtdetr_vs_yolo26'
        self.here.mkdir()
        self.data = self.root / 'data/weld_only'
        self.mx = {'input_size': 1280, 'output_root': 'outputs/rtdetr_vs_yolo26',
                   'stages': {1: {'experiments': list(queue.STAGE1), 'seeds': [42]}, 2: {'seeds': [43, 44]}},
                   'main_table': {'RT-DETR-R50': ['A1', 'A6'], 'RT-DETR-R18': ['A2'],
                                  'YOLO26-n': ['A3'], 'YOLO26-l': ['A4', 'B1_l'],
                                  'YOLO26-x': ['A5', 'B1_x']}, 'experiments': {}}
        self.write('native.yml', {'model': 'test'})
        self.write('rt.json', {'size': 1280, 'epochs': 120, 'lr_drop': 100, 'batch_size': 6,
                               'effective_batch_size': 6, 'num_classes': 6, 'classes': common.CLASSES})
        self.write('yolo_recipe.yaml', {'train': {'imgsz': 1280, 'epochs': 200, 'batch': 6,
                                                 'nbs': 6, 'patience': 0, 'lr0': .001}})
        self.write('benchmarks/weld_only/yolo_config.yaml', {'experiment': {'classes': common.CLASSES}})
        (self.root / 'weights').write_bytes(b'official test weights')
        for key in queue.STAGE1:
            family = 'rtdetr' if key in ('A1', 'A2', 'A6', 'B2') else 'yolo'
            exp = {'id': key, 'family': family, 'title': key, 'weights': 'weights',
                   'weights_sha256': common.sha256(self.root / 'weights'), 'augment': 'native',
                   'train_config': 'rt.json' if family == 'rtdetr' else 'yolo_recipe.yaml',
                   'epochs': 120 if family == 'rtdetr' else 200}
            if family == 'rtdetr':
                exp.update(resize='stretch', native_config='native.yml', lr_drop=100)
            else:
                exp.update(model='yolo26l')
            self.mx['experiments'][key] = exp
        for name, value in {'ROOT': self.root, 'REPO': self.root, 'HERE': self.here,
                            'DATA_ROOT': self.data, 'matrix': lambda: self.mx,
                            'experiment': lambda key: self.mx['experiments'][key],
                            'load_yaml': lambda path: json.loads(Path(path).read_text())}.items():
            target = patch.object(common, name, value)
            target.start()
            self.addCleanup(target.stop)
        self.context = {'fingerprint': {'instances_train.json': 'train', 'instances_val.json': 'val',
                                        'images/train': 'trainbytes', 'images/val': 'valbytes'},
                        'image_ids': {'train': [10], 'val': [20, 21]}, 'manifest_sha256': 'manifest'}
        self.batches = queue.batch_plan(None, self.mx)

    def write(self, path, value):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value))
        return target

    def run_fixture(self, key='A1', seed=42, done=False):
        exp = common.experiment(key)
        run = common.run_dir(key, seed)
        run.mkdir(parents=True, exist_ok=True)
        cfg = queue.expected_config(exp, seed, run, self.batches[key])
        name = ('experiment_config/configs/rtdetr.json' if exp['family'] == 'rtdetr'
                else 'experiment_config/yolo_config.yaml')
        self.write(run / name, cfg)
        if exp['family'] == 'rtdetr':
            self.write(run / 'experiment_config/configs/rtdetr_native.yml', {'model': 'test'})
        self.write(run / 'comparison_run.json', {'experiment': exp, 'seed': seed, 'epochs': exp['epochs'],
                                                 'physical_batch': self.batches[key], 'smoke': False,
                                                 'split_fingerprint': self.context['fingerprint']})
        if done:
            report = {'training_completed': True, 'epochs_completed': exp['epochs'], 'optimizer_updates': 10,
                      'status': 'success' if exp['family'] == 'rtdetr' else 'completed'}
            if exp['family'] == 'rtdetr':
                report['config'] = {**cfg, 'max_train_batches': 0, 'max_val_images': 0}
                (run / 'metrics.jsonl').write_text('\n'.join(json.dumps({'epoch': n}) for n in range(1, 121)))
            else:
                report.update(train_settings=cfg['train'], classes=common.CLASSES,
                              initial_checkpoint_sha256=exp['weights_sha256'], annotation_sha256={'train': 'train', 'val': 'val'})
                (run / 'results.csv').write_text('epoch,metric\n' + '\n'.join(f'{n},0.5' for n in range(1, 201)))
                (run / 'epoch_resources.jsonl').write_text('\n'.join(json.dumps({
                    'epoch': n, 'physical_batch_size': self.batches[key], 'gradient_accumulation': 6 // self.batches[key],
                    'effective_batch_size': 6}) for n in range(1, 201)))
            self.write(run / 'run_report.json', report)
            for path in queue.checkpoints(run, exp['family']).values():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'checkpoint')
        return exp, run

    def metric_fixture(self, run, exp, seed=42, tag='last', score=.5):
        path = queue.checkpoints(run, exp['family'])[tag]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'checkpoint')
        values = {key: score for key in queue.METRICS}
        report = {'images': 2, 'annotations_sha256': 'val', 'split_fingerprint': self.context['fingerprint'],
                  'settings': {'area': 'all', 'coco_summary_max_dets': 100}, **values,
                  'per_class': {name: dict(values) for name in common.CLASSES}}
        pred = {'experiment': exp['id'], 'seed': seed, 'checkpoint_sha256': common.sha256(path),
                'split_fingerprint': self.context['fingerprint'], 'ids': [20, 21]}
        self.write(run / f'eval/{tag}_predictions.json', pred)
        self.write(run / f'eval/{tag}_metrics.json', report)
        receipt = queue.evaluate_identity(run, exp, seed, tag, self.context)
        self.write(run / f'eval/{tag}_queue_receipt.json', receipt)
        return report

    def perf_fixture(self, run, exp, seed=42):
        measured = {'mean': 2., 'p95': 3., 'fps': 500., 'runs': 100, 'warmup': 20, 'batch': 1, 'scope': 'test',
                    'memory': {'pytorch_allocator': {'status': 'measured', 'allocated_peak_mib': 10,
                                                     'reserved_peak_mib': 20, 'scope': 'allocator'},
                               'nvml_process': {'status': 'measured', 'peak_mib': 30, 'scope': 'this PID'}}}
        report = {'schema': 'trained_checkpoint_benchmark_v1', 'experiment': exp['id'], 'family': exp['family'],
                  'seed': seed, 'weights_selection': 'last', 'precision': 'fp32', 'formal': True,
                  'classes': common.CLASSES, 'input': [1, 3, 1280, 1280], 'split_fingerprint': self.context['fingerprint'],
                  'checkpoint_sha256': common.sha256(queue.checkpoints(run, exp['family'])['last']),
                  'isolation': {'valid': True, 'checks': 3}, 'device': 'cuda:0', 'params_m': 1., 'partial_gflops': 2.,
                  'pure_forward': copy.deepcopy(measured), 'pipeline': copy.deepcopy(measured)}
        self.write(run / 'performance/last_fp32.json', report)
        receipt = queue.performance_identity(run, exp, seed, self.context)
        self.write(run / 'performance/last_fp32_queue_receipt.json', receipt)
        return report

    def test_batch_plan_requires_divisor_and_recognised_id(self):
        self.assertTrue(all(n == 6 for n in self.batches.values()))
        self.write('batches.json', {'A1': 3, 'A5': 1})
        result = queue.batch_plan(self.root / 'batches.json', self.mx)
        self.assertEqual((result['A1'], result['A5']), (3, 1))
        for invalid in ({'A1': 4}, {'A1': True}, {'UNKNOWN': 6}):
            self.write('batches.json', invalid)
            with self.assertRaises(ValueError):
                queue.batch_plan(self.root / 'batches.json', self.mx)

    def test_queue_identity_rejects_schedule_extension(self):
        result = queue.queue_identity(self.mx, self.batches, self.context)
        self.assertEqual(result['protocol']['primary'], 'last_epoch_EMA')
        self.mx['experiments']['A1']['epochs'] = 200
        with self.assertRaisesRegex(ValueError, 'epoch schedule'):
            queue.queue_identity(self.mx, self.batches, self.context)

    def test_existing_formal_identity_and_config_must_match(self):
        exp, run = self.run_fixture()
        self.assertFalse(queue.inspect_run(exp, 42, self.batches, self.context)['training_complete'])
        path = run / 'comparison_run.json'
        meta = json.loads(path.read_text())
        meta['seed'] = 43
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'seed mismatch'):
            queue.inspect_run(exp, 42, self.batches, self.context)

    def test_dataset_hash_change_blocks_completed_reuse(self):
        exp, run = self.run_fixture(done=True)
        context = copy.deepcopy(self.context)
        context['fingerprint']['images/train'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
            queue.inspect_run(exp, 42, self.batches, context)

    def test_pending_checkpoint_precedes_last_and_unstarted_is_not_resumed(self):
        exp, run = self.run_fixture()
        info = queue.inspect_run(exp, 42, self.batches, self.context)
        self.assertIsNone(info['resume_checkpoint'])
        for name in ('checkpoint.pth', 'training_pending.pth'):
            (run / name).write_bytes(b'checkpoint')
        self.assertEqual(queue.inspect_run(exp, 42, self.batches, self.context)['resume_checkpoint'],
                         str(run / 'training_pending.pth'))

    def test_partial_checkpointless_training_is_not_archived(self):
        exp, run = self.run_fixture()
        (run / 'metrics.jsonl').write_text('{"epoch": 1}\n')
        with self.assertRaisesRegex(ValueError, 'training state'):
            queue.inspect_run(exp, 42, self.batches, self.context)

    def test_all_epochs_and_both_weights_required_to_complete(self):
        exp, run = self.run_fixture(done=True)
        self.assertTrue(queue.inspect_run(exp, 42, self.batches, self.context)['training_complete'])
        (run / 'best.pth').unlink()
        with self.assertRaisesRegex(ValueError, 'checkpoint file'):
            queue.inspect_run(exp, 42, self.batches, self.context)

    def test_yolo_actual_batch_and_accumulation_cannot_drift(self):
        exp, run = self.run_fixture('A5', done=True)
        self.assertTrue(queue.inspect_run(exp, 42, self.batches, self.context)['training_complete'])
        path = run / 'epoch_resources.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['physical_batch_size'] = 3
        path.write_text('\n'.join(json.dumps(row) for row in rows))
        with self.assertRaisesRegex(ValueError, 'actual batch'):
            queue.inspect_run(exp, 42, self.batches, self.context)

    def test_yolo_final_eval_may_repeat_only_the_last_resource_epoch(self):
        exp, run = self.run_fixture('A5', done=True)
        path = run / 'epoch_resources.jsonl'
        original = [json.loads(line) for line in path.read_text().splitlines()]
        # Actual Ultralytics callback history after final_eval: 1..200, 200.
        valid = original + [copy.deepcopy(original[-1])]
        path.write_text('\n'.join(json.dumps(row) for row in valid))
        self.assertTrue(queue.inspect_run(exp, 42, self.batches, self.context)['training_complete'])
        for label, invalid in (
            ('intermediate duplicate', original[:100] + [copy.deepcopy(original[99])] + original[100:]),
            ('missing epoch', original[:99] + original[100:]),
            ('reordered epoch', original[:99] + [original[100], original[99]] + original[101:]),
            ('beyond schedule', original + [{**original[-1], 'epoch': 201}]),
            ('earlier trailing epoch', original + [copy.deepcopy(original[-2])]),
        ):
            with self.subTest(label=label):
                path.write_text('\n'.join(json.dumps(row) for row in invalid))
                with self.assertRaisesRegex(ValueError, 'batch history'):
                    queue.inspect_run(exp, 42, self.batches, self.context)
        # Every duplicate sample still has to obey the reviewed batch plan.
        valid[-1]['gradient_accumulation'] = 2
        path.write_text('\n'.join(json.dumps(row) for row in valid))
        with self.assertRaisesRegex(ValueError, 'accumulation'):
            queue.inspect_run(exp, 42, self.batches, self.context)

    def test_actual_checkpoint_seed_is_verified_even_if_external_metadata_matches(self):
        exp, run = self.run_fixture(done=True)
        cfg = queue.expected_config(exp, 42, run, 6)
        actual = {**cfg, 'max_train_batches': 0, 'max_val_images': 0,
                  'annotations_sha256': {'instances_train.json': 'train', 'instances_val.json': 'val'},
                  'native_config_sha256': common.sha256(self.root / 'native.yml')}
        ck = {'config': actual, 'epoch': 119, 'ema': {'a_tensor': 1}}
        with patch.dict('sys.modules', {'torch': types.SimpleNamespace(load=lambda *args, **kwargs: ck)}):
            queue.verify_checkpoint_contents(exp, 42, run, cfg, self.context)
            actual['seed'] = 43
            with self.assertRaisesRegex(ValueError, 'actual RT checkpoint seed'):
                queue.verify_checkpoint_contents(exp, 42, run, cfg, self.context)

    def test_checkpoint_verifier_uses_the_matching_environment_and_script(self):
        command = queue.checkpoint_verification_command(common.experiment('A4'), 43)
        self.assertIn('.venv_yolo', command[5])
        self.assertEqual(command[6], str(self.here / 'run_experiment_queue.py'))
        self.assertEqual(command[7:], ['--verify-checkpoints', '--exp', 'A4', '--seed', '43'])

    def test_full_metrics_reject_subset_missing_class_and_nan(self):
        exp, run = self.run_fixture(done=True)
        report = self.metric_fixture(run, exp)
        queue.validate_metrics(report, self.context)
        for field in ('subset', 'class', 'nan'):
            broken = copy.deepcopy(report)
            if field == 'subset':
                broken['images'] = 1
            elif field == 'class':
                del broken['per_class']['weld']
            else:
                broken['per_class']['weld']['ar100'] = float('nan')
            with self.assertRaises(ValueError):
                queue.validate_metrics(broken, self.context)

    def test_cached_evaluation_binds_predictions_metrics_and_checkpoint(self):
        exp, run = self.run_fixture(done=True)
        self.metric_fixture(run, exp)
        self.assertTrue(queue.cached_evaluation(run, exp, 42, 'last', self.context))
        path = run / 'eval/last_metrics.json'
        metrics = json.loads(path.read_text())
        metrics['ap50'] = .6
        path.write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, 'receipt'):
            queue.cached_evaluation(run, exp, 42, 'last', self.context)

    def test_archive_preserves_existing_manual_evaluation(self):
        exp, run = self.run_fixture(done=True)
        self.metric_fixture(run, exp)
        previous = (run / 'eval/last_metrics.json').read_bytes()
        queue.archive_evaluation(run, 'last')
        folders = list((run / 'eval').glob('.queue_archived_last_*'))
        self.assertEqual(len(folders), 1)
        self.assertEqual((folders[0] / 'last_metrics.json').read_bytes(), previous)
        self.assertFalse((run / 'eval/last_metrics.json').exists())

    def test_stage2_uses_seed42_last_and_four_declared_scales(self):
        for key in queue.STAGE1:
            exp, run = self.run_fixture(key, done=True)
            self.metric_fixture(run, exp, score=.7 if key == 'A6' else .5)
        selected = queue.select_stage2(self.mx, self.context)
        self.assertEqual(selected['RT-DETR-R50'], 'A6')
        self.assertEqual(selected['YOLO26-l'], 'A4')  # declared order wins equal-AP tie
        self.assertNotIn('YOLO26-n', selected)
        self.assertEqual(len(selected), 4)

    def test_fresh_queue_cannot_overwrite_existing_experiment(self):
        self.run_fixture(done=True)
        q = queue.Queue({}, self.batches, self.context)
        with self.assertRaisesRegex(ValueError, 'requires --resume'):
            q.run_one('A1', 42, 1)
        self.assertFalse(q.status_path.exists())

    def test_saved_queue_protocol_must_match_on_resume(self):
        path = self.root / 'reports/rtdetr_vs_yolo26/queue_status.json'
        self.write(path, {'identity': {'epochs': 120}})
        with self.assertRaisesRegex(ValueError, 'Saved queue identity'):
            queue.Queue({'epochs': 200}, self.batches, self.context, resume=True)

    def test_performance_requires_real_formal_gpu_measurements_and_receipt(self):
        exp, run = self.run_fixture(done=True)
        report = self.perf_fixture(run, exp)
        self.assertTrue(queue.cached_performance(run, exp, 42, self.context))
        report['formal'] = False
        self.write(run / 'performance/last_fp32.json', report)
        with self.assertRaisesRegex(ValueError, 'formal'):
            queue.cached_performance(run, exp, 42, self.context)

    def test_performance_table_preserves_training_and_inference_memory_scopes(self):
        exp, run = self.run_fixture(done=True)
        self.perf_fixture(run, exp)
        queue.performance_table({'A1_s42': {'run': str(run), 'stage': 1, 'physical_batch': 6}}, self.context)
        path = common.resolve(self.mx['output_root']) / 'summary/performance_summary.json'
        row = json.loads(path.read_text())['runs'][0]
        self.assertEqual(row['pure_forward_nvml_process_peak_mib'], 30)
        self.assertEqual(row['train_sampled_device_used_scope'],
                         'whole-device used memory sampled during training; includes other GPU processes')
        self.assertIsNone(row['total_gflops'])


if __name__ == '__main__':
    unittest.main()
