"""Structured pruning of the R18 student (prune.py) and the PR18-K50 / PR18-K25 / PR18-N50 entries.

Definitions: the start is the archived KDG18 seed-42 best EMA; the entries differ only in what they say. A small
real R18 student at 160x160 on the CPU (the KDG18 native config): the prunable groups are the 8 BasicBlocks and the
4 CSPRepLayers; keeping every channel reproduces the model exactly; keeping half removes parameters, keeps the
output shapes and the largest-|gamma| channels; the pruned shapes rebuilt from the plan load the pruned weights
strictly; RepVGG fusion (export) still matches after pruning; the training start loads, prunes and writes the plan
once."""
import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

ENTRIES = ('PR18-K50', 'PR18-K25', 'PR18-N50')
DESCRIPTIVE = {'id', 'title', 'change', 'role'}


def available(name):
    return importlib.util.find_spec(name) is not None


def rtdetr_available():
    if not available('torch'):
        return False
    sys.path.insert(0, str(common.REPO / 'rtdetr_pytorch'))
    try:
        import src.zoo.rtdetr  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(available('torch'), 'needs torch')
class DefinitionTests(unittest.TestCase):
    def test_entries_start_from_the_archived_kdg18_seed42_best_and_differ_only_in_what_they_say(self):
        import prune
        k50, k25, n50 = (common.experiment(e) for e in ENTRIES)
        provenance = json.loads((common.REPO / 'results/runs/rtdetr_vs_yolo26/KDG18_s42/'
                                 'best_validation_provenance.json').read_text())
        for e in (k50, k25, n50):
            with self.subTest(e['id']):
                prune.check_spec(e['prune'])
                self.assertEqual(e['weights'], 'outputs/rtdetr_vs_yolo26/KDG18_s42/best.pth')
                self.assertEqual(e['weights_sha256'], provenance['checkpoint_sha256'])
                self.assertEqual((e['epochs'], e['lr_drop'], e['early_stop_patience']), (120, 100, 20))
        kdg18 = common.experiment('KDG18')
        self.assertEqual(k50['distill'], kdg18['distill'])
        same = lambda d, *drop: {k: v for k, v in d.items() if k not in DESCRIPTIVE | set(drop)}  # noqa: E731
        self.assertEqual(same(k25, 'prune'), same(k50, 'prune'))
        self.assertEqual({**k25['prune'], 'keep': 0.5}, k50['prune'])
        self.assertEqual(k25['prune']['keep'], 0.25)
        self.assertNotIn('distill', n50)
        self.assertEqual(same(n50), same(k50, 'distill'))
        for k in ('train_config', 'native_config', 'resize', 'augment', 'scale'):
            self.assertEqual(k50[k], kdg18[k])

    def test_spec_check_and_kept_counts(self):
        import prune
        spec = common.experiment('PR18-K50')['prune']
        for bad in ({'keep': 0}, {'keep': 1.5}, {'keep': 1}, {'criterion': 'l1'}, {'round_to': 0},
                    {'scope': []}, {'scope': ['decoder']}, {'extra': 1}):
            with self.subTest(bad), self.assertRaises(ValueError):
                prune.check_spec({**spec, **bad})
        self.assertEqual([prune.kept(c, 0.5, 8) for c in (64, 128, 256, 512)], [32, 64, 128, 256])
        self.assertEqual([prune.kept(c, 0.25, 8) for c in (64, 128, 256, 512)], [16, 32, 64, 128])
        self.assertEqual(prune.kept(64, 1.0, 8), 64)
        self.assertEqual(prune.kept(16, 0.1, 8), 8)

    def test_configure_prunes_in_the_weight_hook_and_rebuilds_from_the_saved_plan(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import training_strategies

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'prune': Mock()}):
            prune = sys.modules['prune']
            directory = Path(tmp)
            plan = directory / 'prune_plan.json'
            model = object()
            exp = {'prune': {'keep': .5}}

            def configured(deploy):
                hooks = SimpleNamespace(paths=SimpleNamespace(config_dir=directory),
                                        build=lambda name: (model, 1, 2, 3))
                training_strategies.pruning(hooks, exp, deploy)
                return hooks

            training = configured(False)
            self.assertEqual(training.build('rtdetr'), (model, 1, 2, 3))
            prune.apply.assert_not_called()
            with self.assertRaisesRegex(FileNotFoundError, 'prune_plan'):
                configured(True).build('rtdetr')
            prune.start.side_effect = lambda model, exp, path: path.write_text('{}')
            training.load_coco_weights('rtdetr', model)
            prune.start.assert_called_once_with(model, exp, plan)
            for hooks in (configured(True), configured(False)):
                self.assertIs(hooks.build('rtdetr')[0], model)
                prune.load_plan.assert_called_with(plan)
                prune.apply.assert_called_with(model, prune.load_plan.return_value)
            self.assertEqual(prune.apply.call_count, 2)
            prune.start.assert_called_once()


@unittest.skipUnless(rtdetr_available(), 'needs torch and rtdetr_pytorch')
class ModelTests(unittest.TestCase):
    SIZE = 160

    @classmethod
    def setUpClass(cls):
        import torch
        from src.core import YAMLConfig
        cls.torch = torch
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = yaml.safe_load(common.repo_path(common.experiment('KDG18')['native_config']).read_text())
        for block in ('HybridEncoder', 'RTDETRTransformer'):
            if block in cfg:
                cfg[block]['eval_spatial_size'] = [cls.SIZE, cls.SIZE]
        cfg.setdefault('RTDETRTransformer', {}).setdefault('learnt_init_query', False)
        cls.config = Path(cls.tmp.name) / 'r18.yml'
        cls.config.write_text(yaml.safe_dump(cfg))
        cls.model = cls.build(seed=0)

    @classmethod
    def build(cls, seed):
        import torch
        from src.core import YAMLConfig
        torch.manual_seed(seed)
        model = YAMLConfig(str(cls.config)).model
        for head in [*model.decoder.dec_bbox_head, model.decoder.enc_bbox_head]:
            torch.nn.init.normal_(head.layers[-1].weight, std=0.05)
        for m in model.modules():  # distinct batch-norm scales and statistics, so selection and slicing matter
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.data.uniform_(0.2, 1.5)
                m.running_mean.uniform_(-0.1, 0.1)
                m.running_var.uniform_(0.5, 1.5)
        return model.eval()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def images(self, n=2, seed=3):
        g = self.torch.Generator().manual_seed(seed)
        return self.torch.rand(n, 3, self.SIZE, self.SIZE, generator=g)

    def outputs(self, model, x):
        with self.torch.no_grad():
            out = model(x)
        return out['pred_logits'], out['pred_boxes']

    def features(self, model, x):
        with self.torch.no_grad():
            return self.torch.cat([f.flatten() for f in model.encoder(model.backbone(x))])

    def spec(self, keep):
        return {**common.experiment('PR18-K50')['prune'], 'keep': keep}

    def test_groups_are_the_basic_blocks_and_csp_layers(self):
        import prune
        found = prune.groups(self.model)
        self.assertEqual(sum(k == 'basic' for _, k, _ in found), 8)
        self.assertEqual(sum(k == 'csp' for _, k, _ in found), 4)
        self.assertTrue(all(p.startswith('backbone.res_layers.') for p, k, _ in found if k == 'basic'))
        self.assertTrue(all(p.startswith(('encoder.fpn_blocks.', 'encoder.pan_blocks.'))
                            for p, k, _ in found if k == 'csp'))

    def test_keeping_every_channel_reproduces_the_model(self):
        import prune
        model = copy.deepcopy(self.model)
        plan = prune.plan(model, self.spec(1.0))
        pruned = prune.pruned_copy(model, plan)
        self.assertEqual(prune.parameters(pruned), prune.parameters(model))
        x = self.images()
        for a, b in zip(self.outputs(model, x), self.outputs(pruned, x)):
            self.assertTrue(self.torch.allclose(a, b, atol=1e-6, rtol=0))

    def test_half_pruning_removes_parameters_keeps_shapes_and_the_largest_scales(self):
        import prune
        model = copy.deepcopy(self.model)
        plan = prune.plan(model, self.spec(0.5))
        rows = {r['module']: r for r in plan['groups']}
        block = model.get_submodule('backbone.res_layers.1.blocks.0')
        gamma = block.branch2a.norm.weight.detach().abs()
        row = rows['backbone.res_layers.1.blocks.0']
        self.assertEqual(row['kept'], row['channels'] // 2)
        self.assertEqual(set(row['keep']),
                         set(int(i) for i in self.torch.argsort(gamma, descending=True)[:row['kept']]))
        pruned = prune.pruned_copy(model, plan)
        self.assertLess(prune.parameters(pruned), 0.8 * prune.parameters(model))
        self.assertEqual(pruned.get_submodule('backbone.res_layers.1.blocks.0').branch2a.conv.out_channels,
                         row['kept'])
        x = self.images()
        for a, b in zip(self.outputs(model, x), self.outputs(pruned, x)):
            self.assertEqual(a.shape, b.shape)
        with self.assertRaises(ValueError):  # already at the pruned width
            prune.apply(pruned, plan)

    def test_saved_plan_rebuilds_shapes_that_load_the_pruned_weights_strictly(self):
        import prune
        model = copy.deepcopy(self.model)
        plan = prune.plan(model, self.spec(0.5))
        pruned = prune.pruned_copy(model, plan)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'prune_plan.json'
            path.write_text(json.dumps(plan))
            fresh = prune.apply(self.build(seed=7), prune.load_plan(path))
        fresh.load_state_dict(pruned.state_dict(), strict=True)
        x = self.images()
        for a, b in zip(self.outputs(pruned, x), self.outputs(fresh.eval(), x)):
            self.assertTrue(self.torch.equal(a, b))

    def test_repvgg_fusion_for_export_still_matches_after_pruning(self):
        import prune
        model = copy.deepcopy(self.model)
        pruned = prune.pruned_copy(model, prune.plan(model, self.spec(0.5)))
        x = self.images()
        before = self.features(pruned, x)
        for m in pruned.modules():
            if type(m).__name__ == 'RepVggBlock':
                m.convert_to_deploy()
        after = self.features(pruned, x)
        self.assertTrue(self.torch.allclose(before, after, atol=1e-4, rtol=1e-4))

    def test_training_start_loads_the_pinned_ema_prunes_and_writes_the_plan_once(self):
        import prune
        torch = self.torch
        with tempfile.TemporaryDirectory() as tmp:
            weights, plan_path = Path(tmp) / 'best.pth', Path(tmp) / 'prune_plan.json'
            torch.save({'ema': self.model.state_dict(), 'epoch': 80}, weights)
            digest = hashlib.sha256(weights.read_bytes()).hexdigest()
            exp = {'prune': self.spec(0.5), 'weights': str(weights), 'weights_sha256': digest}
            model = self.build(seed=11)
            report = prune.start(model, exp, plan_path)
            self.assertEqual((report['sha256'], report['source_epoch']), (digest, 80))
            self.assertLess(report['parameters_after'], report['parameters_before'])
            record = prune.load_plan(plan_path)
            self.assertEqual(record['start']['sha256'], digest)
            want = prune.pruned_copy(copy.deepcopy(self.model), prune.plan(copy.deepcopy(self.model), self.spec(0.5)))
            x = self.images()
            for a, b in zip(self.outputs(want, x), self.outputs(model.eval(), x)):
                self.assertTrue(torch.equal(a, b))
            with self.assertRaises(RuntimeError):  # never twice into the same experiment_config
                prune.start(self.build(seed=11), exp, plan_path)
            with self.assertRaises(SystemExit):
                prune.start(self.build(seed=11), {**exp, 'weights_sha256': 'other'}, Path(tmp) / 'other.json')


if __name__ == '__main__':
    unittest.main()
