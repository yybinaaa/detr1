"""Behavioral checks for independent runs in one Python process."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common
import training_strategies as strategies


class CompositionTests(unittest.TestCase):
    def test_transforms_run_once_in_registration_order(self):
        hooks = SimpleNamespace(build=lambda name: (name, 1, 2, 3))
        strategies.on_build(hooks, lambda model: model + '-a')
        strategies.on_build(hooks, lambda model: model + '-b')
        self.assertEqual(hooks.build('base'), ('base-a-b', 1, 2, 3))

    def test_frozen_stem_copies_after_ema(self):
        events = []
        step = Mock(side_effect=lambda *args: events.append('update') or 7)
        hooks = SimpleNamespace(build=lambda name: (name, 1, 2, 3), amp_step_with_ema=step)
        strategies.frozen_stem(hooks, lambda m: events.append('freeze'),
                               lambda m, ema: events.append((m, ema)))
        self.assertEqual(hooks.build('model')[0], 'model')
        self.assertEqual(hooks.amp_step_with_ema(None, None, 'model', 'ema', 6, {}), 7)
        self.assertEqual(events, ['freeze', 'update', ('model', 'ema')])
        step.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('torchvision'),
                     'needs the RT-DETR training environment')
class IsolationTests(unittest.TestCase):
    def setUp(self):
        import rtdetr_lib
        self.lib = rtdetr_lib
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exp = common.experiment('A1')

    def test_repeated_freeze_then_deployment_and_plain_train(self):
        lib = self.lib
        original = lib.weld_train.amp_step_with_ema
        exp = dict(self.exp, freeze_stem=True)
        with patch.object(lib, 'copy_frozen_stem') as copy_stem, \
                patch.object(lib, 'build_with_extra_losses', return_value=('model', 1, 2, 3)), \
                patch.object(lib, 'freeze_stem', return_value={}) as freeze:
            a = lib.configure(exp, self.root / 'a')
            b = lib.configure(exp, self.root / 'b')
            deploy = lib.configure(exp, self.root / 'c', deployment=True)
            plain = lib.configure(self.exp, self.root / 'd')
            self.assertIsNot(a.amp_step_with_ema, b.amp_step_with_ema)
            self.assertIs(deploy.amp_step_with_ema, original)
            self.assertIs(plain.amp_step_with_ema, original)
            self.assertIs(lib.weld_train.amp_step_with_ema, original)
            for hooks in (a, b, deploy, plain):
                hooks.build('rtdetr')
            self.assertEqual(freeze.call_count, 2)
            self.assertEqual(a.paths.config_dir, self.root / 'a')
            copy_stem.assert_not_called()

    def test_dataset_settings_survive_later_configure_and_failed_setup(self):
        lib = self.lib
        draft = dict(self.exp, resize='letterbox', jpeg_draft_probability=.25)
        first = lib.configure(draft, self.root / 'a')
        with patch.object(lib.weld_train.WeldDataset, '__init__', return_value=None):
            image_set = first.dataset('val', 64, False)
            with self.assertRaises(KeyError):
                lib.configure({}, self.root / 'bad')
            second = lib.configure(self.exp, self.root / 'b')
            other = second.dataset('val', 64, False)
            self.assertEqual((image_set.resize_mode, image_set.jpeg_draft_probability), ('letterbox', .25))
            self.assertEqual((other.resize_mode, other.jpeg_draft_probability), ('stretch', None))
            self.assertEqual(first.dataset('val', 64, False).resize_mode, 'letterbox')
            self.assertIsNot(lib.weld_train.WeldDataset, lib.ComparisonDataset)

    def test_explicit_qat_only_wraps_deployment(self):
        lib = self.lib
        with patch.object(lib, 'build_with_extra_losses', return_value=('model', 1, 2, 3)), \
                patch.dict(sys.modules, {'qat': Mock()}):
            for mode, deploy in [('qdq', False), ('ptq', True), ('qdq', True)]:
                exp = dict(self.exp, qat={'deploy': mode})
                lib.configure(exp, self.root, deployment=deploy).build('rtdetr')
            sys.modules['qat'].attach.assert_called_once_with('model')


if __name__ == '__main__':
    unittest.main()
