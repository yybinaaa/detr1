"""Recovery identity and write-order regressions; no CUDA or dataset is required."""
import ast
import copy
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import resume_guard
import train_rtdetr
import train_yolo


class ResumeGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / 'A1_s42'
        self.native = self.root / 'r50.yml'
        self.native.write_text('model: RTDETR\nnum_classes: 6\n')
        self.exp = {'id': 'A1', 'family': 'rtdetr', 'scale': 'r50',
                    'native_config': str(self.native), 'train_config': 'r50.json',
                    'weights': 'r50.pth', 'weights_sha256': 'original_coco_sha',
                    'resize': 'stretch', 'augment': 'native', 'epochs': 120, 'lr_drop': 100}
        self.fingerprint = {'instances_train.json': 'train_sha', 'instances_val.json': 'val_sha'}
        self.cfg = {'seed': 42, 'model': 'rtdetr', 'epochs': 120, 'lr_drop': 100, 'early_stop_patience': 0,
                    'batch_size': 6, 'effective_batch_size': 6, 'size': 1280,
                    'initialization': 'coco', 'dataset_root': str(self.root / 'data'),
                    'native_config': str(self.native), 'lr': 0.0001,
                    'experiment': 'rtdetr_vs_yolo26', 'classes': list(common.CLASSES),
                    'comparison': {'experiment': 'A1', 'resize': 'stretch', 'augment': 'native',
                                   'weights': 'r50.pth'}}
        cfg_dir = self.out / 'experiment_config/configs'
        cfg_dir.mkdir(parents=True)
        self.write_record()
        (cfg_dir / 'rtdetr.json').write_text(json.dumps(self.cfg))
        (cfg_dir / 'rtdetr_native.yml').write_bytes(self.native.read_bytes())
        self.checkpoint_path = self.out / 'checkpoint.pth'
        self.checkpoint_path.write_bytes(b'checkpoint fixture; loaded through test double')
        self.ck = {'epoch': 20, 'config': dict(self.cfg, annotations_sha256=self.fingerprint,
                                             experiment='weld_only_six_classes'),
                   'scheduler': {'milestones': Counter([100]), 'last_epoch': 21}}

    def write_record(self, experiment=None, seed=42):
        (self.out / 'comparison_run.json').write_text(json.dumps(
            {'experiment': experiment or self.exp, 'seed': seed,
             'split_fingerprint': self.fingerprint, 'smoke': False}))

    def snapshot(self):
        return {str(p.relative_to(self.root)): p.read_bytes()
                for p in self.root.rglob('*') if p.is_file()}

    def validate(self, **overrides):
        args = dict(out=self.out, experiment=self.exp, seed=42, requested_config=self.cfg,
                    fingerprint=self.fingerprint, resume=self.checkpoint_path,
                    checkpoint_loader=lambda path: self.ck)
        args.update(overrides)
        return resume_guard.preflight(**args)

    def test_fresh_run_refuses_to_overwrite_existing_metadata(self):
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, 'already contains'):
            self.validate(resume=None)
        self.assertEqual(before, self.snapshot())

    def test_empty_fresh_run_has_no_write_side_effects(self):
        new = self.root / 'new'
        self.assertIsNone(self.validate(out=new, resume=None))
        self.assertFalse(new.exists())

    def test_pa18_locks_batch_and_teacher_on_resume_and_rejects_eval_snapshot(self):
        self.exp.update(id='PA18-B0', pa18={'method': 'baseline'}, distill={'teacher_weights_sha256': 'teacher'})
        self.cfg.update(pa18=self.exp['pa18'], initialization='pa18_ema')
        self.cfg['comparison']['experiment'] = self.exp['id']
        self.write_record()
        (self.out / 'experiment_config/configs/rtdetr.json').write_text(json.dumps(self.cfg))
        self.ck['config'].update(self.cfg)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, 'locked physical batch'):
            self.validate(requested_config=dict(self.cfg, batch_size=3))
        with self.assertRaisesRegex(ValueError, 'distill configuration'):
            self.validate(experiment=dict(self.exp, distill={'teacher_weights_sha256': 'different'}))
        with self.assertRaisesRegex(ValueError, 'full training checkpoint'):
            self.validate()
        self.assertEqual(self.snapshot(), before)

    def crashed_attempt(self, experiment_id='A1', seed=42):
        new = self.root / 'crashed'
        (new / 'experiment_config/configs').mkdir(parents=True)
        (new / 'experiment_config/configs/rtdetr.json').write_text('{}')
        (new / 'config.json').write_text('{}')
        (new / '.run.lock').write_text('')
        common.save_json(new / 'comparison_run.json', {'experiment': {'id': experiment_id}, 'seed': seed, 'smoke': False})
        return new

    def test_attempt_without_training_state_is_archived_not_deleted(self):
        new = self.crashed_attempt()
        before = self.snapshot()
        self.assertIsNone(self.validate(out=new, resume=None))
        self.assertEqual(before, self.snapshot())
        target = resume_guard.archive_unstarted_attempt(new)
        self.assertEqual(target.name, '.aborted_1')
        self.assertEqual([p.name for p in new.iterdir()], ['.aborted_1'])
        self.assertTrue((target / 'comparison_run.json').is_file())
        # A second crash archives next to the first one.
        common.save_json(new / 'comparison_run.json', {'experiment': {'id': 'A1'}, 'seed': 42, 'smoke': False})
        self.assertIsNone(self.validate(out=new, resume=None))
        self.assertEqual(resume_guard.archive_unstarted_attempt(new).name, '.aborted_2')

    def test_attempt_of_other_run_or_with_state_is_not_restarted(self):
        with self.assertRaisesRegex(ValueError, 'another experiment/seed'):
            self.validate(out=self.crashed_attempt(seed=43), resume=None)
        new = self.root / 'crashed'
        common.save_json(new / 'comparison_run.json', {'experiment': {'id': 'A1'}, 'seed': 42, 'smoke': False})
        (new / 'checkpoint_0010.pth').write_bytes(b'state')
        with self.assertRaisesRegex(ValueError, 'training state'):
            self.validate(out=new, resume=None)
        foreign = self.root / 'foreign'
        foreign.mkdir()
        (foreign / 'notes.txt').write_text('x')
        with self.assertRaisesRegex(ValueError, 'not written by this launcher'):
            self.validate(out=foreign, resume=None)

    def test_same_experiment_can_resume(self):
        before = self.snapshot()
        result = self.validate()
        self.assertEqual(result['record']['seed'], 42)
        self.assertEqual(before, self.snapshot())

    def test_wrong_metadata_seed_is_rejected_without_writes(self):
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, 'seed mismatch'):
            self.validate(seed=43)
        self.assertEqual(before, self.snapshot())

    def test_checkpoint_seed_is_checked_independently_of_record(self):
        self.ck['config']['seed'] = 43
        with self.assertRaisesRegex(ValueError, 'checkpoint seed'):
            self.validate()

    def test_wrong_experiment_or_pretraining_is_rejected(self):
        for changes in ({'id': 'A6', 'augment': 'official'}, {'weights_sha256': 'different_coco_sha'}):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, 'experiment'):
                    self.validate(experiment=dict(self.exp, **changes))

    def test_changed_data_or_training_lr_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'dataset fingerprint'):
            self.validate(fingerprint=dict(self.fingerprint, **{'instances_val.json': 'changed'}))
        with self.assertRaisesRegex(ValueError, 'configuration changed: lr'):
            self.validate(requested_config=dict(self.cfg, lr=0.001))

    def test_changed_native_model_code_is_rejected(self):
        self.native.write_text('model: AnotherModel\n')
        with self.assertRaisesRegex(ValueError, 'native model configuration'):
            self.validate()

    def test_same_native_content_from_another_checkout_can_resume(self):
        # A fresh clone puts the same native file under another absolute path (issue #82).
        clone = self.root / 'other_clone/r50.yml'
        clone.parent.mkdir()
        clone.write_bytes(self.native.read_bytes())
        requested = dict(self.cfg, native_config=str(clone))
        before = self.snapshot()
        self.validate(requested_config=requested)
        self.assertEqual(before, self.snapshot())
        clone.write_text('model: RTDETR\nnum_classes: 7\n')
        with self.assertRaisesRegex(ValueError, 'native model configuration'):
            self.validate(requested_config=requested)
        with self.assertRaisesRegex(ValueError, 'experiment native_config'):
            self.validate(experiment=dict(self.exp, native_config=str(clone)))

    def test_physical_batch_change_keeps_effective_batch(self):
        self.validate(requested_config=dict(self.cfg, batch_size=3))
        with self.assertRaisesRegex(ValueError, 'Physical batch must divide'):
            self.validate(requested_config=dict(self.cfg, batch_size=4))
        with self.assertRaisesRegex(ValueError, 'effective_batch_size'):
            self.validate(requested_config=dict(self.cfg, batch_size=3, effective_batch_size=3))

    def test_explicit_future_schedule_extension_updates_scheduler_copy(self):
        requested = dict(self.cfg, epochs=200, lr_drop=170)
        self.validate(requested_config=requested, explicit_epochs=True, explicit_lr_drop=True)
        updated = resume_guard.extended_scheduler_state(self.ck, requested)
        self.assertEqual(updated['scheduler']['milestones'], Counter([170]))
        self.assertEqual(updated['scheduler']['last_epoch'], 21)
        self.assertEqual(self.ck['scheduler']['milestones'], Counter([100]))
        with self.assertRaisesRegex(ValueError, 'explicit --epochs'):
            self.validate(requested_config=requested)
        self.ck['epoch'] = 100
        with self.assertRaisesRegex(ValueError, 'already reached'):
            self.validate(requested_config=requested, explicit_epochs=True, explicit_lr_drop=True)

    def test_older_checkpoint_cannot_replace_later_run_history(self):
        (self.out / 'metrics.jsonl').write_text(json.dumps({'epoch': 22}) + '\n')
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, 'older than existing'):
            self.validate()
        self.assertEqual(before, self.snapshot())

    def test_rtdetr_entry_rejects_wrong_seed_before_any_metadata_write(self):
        fake = types.SimpleNamespace(make_config=Mock(return_value=dict(self.cfg, seed=43)),
                                     prepare_config_dir=Mock(), configure=Mock())
        before = self.snapshot()
        argv = ['train_rtdetr.py', '--exp', 'A1', '--seed', '43', '--output', str(self.out),
                '--resume', str(self.checkpoint_path)]
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'rtdetr_lib': fake}), \
                patch.object(resume_guard, 'launcher_lock', return_value=nullcontext()), \
                patch.object(common, 'experiment', return_value=self.exp), \
                patch.object(common, 'verify_split', return_value=self.fingerprint), \
                patch.object(common, 'checked_weights'), \
                patch.object(resume_guard, '_load_checkpoint', return_value=self.ck):
            with self.assertRaisesRegex(ValueError, 'seed mismatch'):
                train_rtdetr.main()
        fake.prepare_config_dir.assert_not_called()
        fake.configure.assert_not_called()
        self.assertEqual(before, self.snapshot())

    def test_rtdetr_entry_argv_is_accepted_by_existing_trainer(self):
        new = self.root / 'fresh'
        trainer = types.SimpleNamespace(main=Mock())
        fake = types.SimpleNamespace(make_config=Mock(return_value=self.cfg),
                                     prepare_config_dir=Mock(return_value=(new / 'experiment_config', self.cfg)),
                                     configure=Mock(), weld_train=trainer)
        argv = ['train_rtdetr.py', '--exp', 'A1', '--seed', '42', '--output', str(new)]
        passed = []
        trainer.main.side_effect = lambda argv, *, hooks: passed.extend(argv)
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'rtdetr_lib': fake}), \
                patch.object(resume_guard, 'launcher_lock', return_value=nullcontext()), \
                patch.object(common, 'experiment', return_value=self.exp), \
                patch.object(common, 'verify_split', return_value=self.fingerprint), \
                patch.object(common, 'checked_weights'), \
                patch.object(common, 'environment_record', return_value={}):
            train_rtdetr.main()
            self.assertIs(sys.argv, argv)
            self.assertIs(trainer.main.call_args.kwargs['hooks'], fake.configure.return_value)
        # The seed reaches the trainer through the generated config, not the command line.
        self.assertNotIn('--seed', passed)
        self.assertEqual(self.cfg['seed'], 42)
        # Options are checked against the real trainer's argparse definitions, so a
        # mocked main() cannot hide an option the trainer would reject.
        source = (common.REPO / 'benchmarks/weld_only/train.py').read_text()
        accepted = {node.args[0].value for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'add_argument'
                    and node.args and isinstance(node.args[0], ast.Constant)}
        self.assertEqual({x for x in passed if x.startswith('--')} - accepted, set())

    def yolo_fixture(self):
        exp = {'id': 'A4', 'family': 'yolo', 'scale': 'l', 'model': 'yolo26l',
               'train_config': 'heavy.yaml', 'weights': 'yolo26l.pt',
               'weights_sha256': 'yolo_coco_sha', 'augment': 'heavy', 'epochs': 200}
        cfg = {'experiment': {'model': 'yolo26l', 'checkpoint': 'yolo26l.pt',
                              'checkpoint_sha256': 'yolo_coco_sha', 'classes': list(common.CLASSES),
                              'output': str(self.out), 'comparison_experiment': 'A4'},
               'train': {'seed': 42, 'epochs': 200, 'batch': 6, 'nbs': 6, 'imgsz': 1280,
                         'optimizer': 'AdamW', 'lr0': 0.001, 'mosaic': 1.0, 'data': 'data.yaml'}}
        self.write_record(exp)
        (self.out / 'experiment_config/yolo_config.yaml').write_text(yaml.safe_dump(cfg))
        checkpoint_path = self.out / 'weights/last.pt'
        checkpoint_path.parent.mkdir()
        checkpoint_path.write_bytes(b'yolo checkpoint test double')
        ck = {'train_args': copy.deepcopy(cfg['train']),
              'ema': types.SimpleNamespace(names={i: name for i, name in enumerate(common.CLASSES)})}
        return exp, cfg, checkpoint_path, ck

    def test_yolo_resume_identity_and_checkpoint_seed(self):
        exp, cfg, checkpoint_path, ck = self.yolo_fixture()
        self.validate(experiment=exp, requested_config=cfg, resume=checkpoint_path,
                      checkpoint_loader=lambda path: ck)
        ck['train_args']['seed'] = 43
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, 'checkpoint seed'):
            self.validate(experiment=exp, requested_config=cfg, resume=checkpoint_path,
                          checkpoint_loader=lambda path: ck)
        self.assertEqual(before, self.snapshot())

    def test_yolo_cannot_resume_with_different_augmentation(self):
        exp, cfg, checkpoint_path, ck = self.yolo_fixture()
        cfg['train']['mosaic'] = 0.0
        with self.assertRaisesRegex(ValueError, 'configuration changed: mosaic'):
            self.validate(experiment=exp, requested_config=cfg, resume=checkpoint_path,
                          checkpoint_loader=lambda path: ck)

    def test_yolo_entry_rejects_wrong_seed_before_any_metadata_write(self):
        exp, cfg, checkpoint_path, ck = self.yolo_fixture()
        recipe = self.root / 'heavy.yaml'
        recipe.write_text(yaml.safe_dump({'train': cfg['train']}))
        before = self.snapshot()
        argv = ['train_yolo.py', '--exp', 'A4', '--seed', '43', '--output', str(self.out), '--resume']
        with patch.object(sys, 'argv', argv), \
                patch.object(resume_guard, 'launcher_lock', return_value=nullcontext()), \
                patch.object(common, 'experiment', return_value=exp), \
                patch.object(common, 'verify_split', return_value=self.fingerprint), \
                patch.object(common, 'checked_weights', return_value=(self.root / 'yolo26l.pt', 'yolo_coco_sha')), \
                patch.object(common, 'repo_path', return_value=recipe), \
                patch.object(resume_guard, '_load_checkpoint', return_value=ck), \
                patch.object(train_yolo.importlib.util, 'spec_from_file_location') as launch:
            with self.assertRaisesRegex(ValueError, 'seed mismatch'):
                train_yolo.main()
        launch.assert_not_called()
        self.assertEqual(before, self.snapshot())

    @unittest.skipUnless(os.name == 'posix', 'Real flock coverage runs on the Linux server')
    def test_launcher_lock_serializes_aliases_and_releases_after_failure(self):
        lock_root = self.root / 'external_locks'
        before = (self.out / 'comparison_run.json').read_bytes()
        with resume_guard.launcher_lock(self.out, lock_root) as held:
            self.assertTrue(os.get_inheritable(held.fileno()))
            alias = self.out / '..' / self.out.name
            with self.assertRaisesRegex(RuntimeError, 'Another comparison launcher'):
                with resume_guard.launcher_lock(alias, lock_root):
                    self.fail('Duplicate launcher acquired the same output')
        with resume_guard.launcher_lock(self.out, lock_root):
            pass
        self.assertEqual(before, (self.out / 'comparison_run.json').read_bytes())
        self.assertEqual(len(list(lock_root.glob('*.lock'))), 1)

    @unittest.skipUnless(os.name == 'posix', 'Real flock coverage runs on the Linux server')
    def test_active_original_trainer_rejects_launcher_without_metadata_changes(self):
        import fcntl
        original = self.out / '.run.lock'
        original.write_bytes(b'original trainer lock')
        before = {p.name: p.read_bytes() for p in self.out.iterdir() if p.is_file()}
        with original.open('rb') as held:
            fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, 'active trainer'):
                with resume_guard.launcher_lock(self.out, self.root / 'external_locks'):
                    self.fail('Launcher ignored the running original trainer')
            fcntl.flock(held.fileno(), fcntl.LOCK_UN)
        after = {p.name: p.read_bytes() for p in self.out.iterdir() if p.is_file()}
        self.assertEqual(before, after)
        with resume_guard.launcher_lock(self.out, self.root / 'external_locks'):
            pass

    @unittest.skipUnless(os.name == 'posix', 'Real exec/flock coverage runs on the Linux server')
    def test_yolo_style_exec_keeps_launcher_lock_until_trainer_exit(self):
        lock_root = self.root / 'external_locks'
        module_root = str(Path(resume_guard.__file__).resolve().parent)
        child_body = 'import sys; print("READY", flush=True); sys.stdin.readline()'
        launcher = (
            'import os, sys\n'
            f'sys.path.insert(0, {module_root!r})\n'
            'from resume_guard import launcher_lock\n'
            f'with launcher_lock({str(self.out)!r}, {str(lock_root)!r}):\n'
            f'    os.execv(sys.executable, [sys.executable, "-c", {child_body!r}])\n')
        process = subprocess.Popen([sys.executable, '-c', launcher], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(process.stdout.readline().strip(), 'READY')
            with self.assertRaisesRegex(RuntimeError, 'Another comparison launcher'):
                with resume_guard.launcher_lock(self.out, lock_root):
                    self.fail('Exec lost the inherited launcher lock')
            process.communicate('\n', timeout=10)
            self.assertEqual(process.returncode, 0)
            with resume_guard.launcher_lock(self.out, lock_root):
                pass
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=10)


if __name__ == '__main__':
    unittest.main()
