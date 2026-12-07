"""INT8 quantization-aware fine-tuning (qat.py, qat_train.py) and the QAT18-K / QAT18-KS / QAT18-RT entries.

Definitions: per-seed start weights and teacher pinned to the archived best checkpoints. Calibration: the
entropy criterion clips rare outliers and keeps a uniform range. Small real R18 models at 160x160 on the CPU:
RepVGG fusion is exact and survives a later deploy(), every convolution is wrapped, the fake quantization passes
straight-through gradients, a fused + quantized checkpoint reloads strictly into a freshly attached model, a
self-distillation training step with the FP32 model as teacher runs, and the fixed-budget update loop keeps its
EMA. Export: the Q/DQ graph of a QAT model has constant scales and int8 zero points, and ONNX Runtime 1.18
reproduces the PyTorch fake-quantized outputs (skipped without onnx / onnxruntime)."""
import copy
import hashlib
import importlib.util
import json
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

ENTRIES = ('QAT18-K', 'QAT18-KS', 'QAT18-RT')
# TensorRT layer names of the KDG18 seed-42 PTQ engine (#151): the ONNX Conv nodes the engine was built from
PTQ_LAYERS = common.REPO / 'results/runs/rtdetr_vs_yolo26/KDG18_s42/quant/int8_layers.json'
DECODER_DEFAULTS = {'learnt_init_query': False}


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
    def test_entries_resolve_per_seed_with_the_archived_best_checkpoints(self):
        import qat
        for exp_id in ENTRIES:
            exp = common.experiment(exp_id)
            start = exp['qat']['start']
            for seed in qat.SEEDS:
                with self.subTest(exp_id, seed=seed):
                    r = qat.resolve(exp, seed)
                    self.assertEqual(r['weights'], f'outputs/rtdetr_vs_yolo26/{start}_s{seed}/best.pth')
                    record = json.loads((common.REPO / f'results/runs/rtdetr_vs_yolo26/{start}_s{seed}/'
                                         'best_validation_provenance.json').read_text())
                    self.assertEqual(r['weights_sha256'], record['checkpoint_sha256'])
                    if r.get('distill'):
                        import distill
                        distill.check_spec(r['distill'])
                        t = r['distill']
                        teacher = 'KDG18' if exp_id == 'QAT18-KS' else 'A6'
                        tseed = seed if exp_id == 'QAT18-KS' else 42
                        provenance = json.loads((common.REPO / f'results/runs/rtdetr_vs_yolo26/{teacher}_s{tseed}/'
                                                 'best_validation_provenance.json').read_text())
                        self.assertEqual(t['teacher_weights'], f'outputs/rtdetr_vs_yolo26/{teacher}_s{tseed}/best.pth')
                        self.assertEqual(t['teacher_weights_sha256'], provenance['checkpoint_sha256'])
        with self.assertRaises(ValueError):
            qat.resolve(common.experiment('QAT18-K'), 45)

    def test_entries_change_only_what_they_say(self):
        k, ks, rt = (common.experiment(e) for e in ENTRIES)
        kdg18, r18a = common.experiment('KDG18'), common.experiment('R18A')
        self.assertNotIn('distill', k)
        self.assertEqual(ks['qat'], k['qat'])
        self.assertEqual({x: v for x, v in rt['qat'].items() if x not in ('start', 'start_sha256')},
                         {x: v for x, v in k['qat'].items() if x not in ('start', 'start_sha256')})
        self.assertEqual((k['qat']['start'], rt['qat']['start']), ('KDG18', 'R18A'))
        teacher_keys = ('teacher', 'teacher_native_config', 'teacher_weights', 'teacher_weights_sha256')
        same = lambda d: {x: v for x, v in d.items() if x not in teacher_keys}  # noqa: E731
        self.assertEqual(same(ks['distill']), same(kdg18['distill']))  # KD-DETR query distillation as in KDG18
        self.assertEqual(rt['distill'], kdg18['distill'])  # the R50 teacher of the FP32 distillation
        self.assertEqual((ks['distill']['teacher'], ks['distill']['teacher_native_config']),
                         ('KDG18', kdg18['native_config']))
        for e in (k, ks, rt):
            self.assertEqual((e['native_config'], e['train_config'], e['resize'], e['augment']),
                             (r18a['native_config'], r18a['train_config'], r18a['resize'], r18a['augment']))
            self.assertEqual(e['early_stop_patience'], 0)
        spec = k['qat']
        self.assertEqual((spec['updates'], spec['eval_steps'], spec['lr'], spec['lr_backbone'], spec['ema_decay']),
                         (3000, [0, 1500, 3000], 1e-5, 1e-6, 0.999))

    def test_spec_check(self):
        import qat
        spec = common.experiment('QAT18-K')['qat']
        qat.check_spec(spec)
        for bad in ({'updates': 0}, {'eval_steps': [0, 3000, 1500]}, {'eval_steps': [1500, 3000]},
                    {'lr': 1e-2}, {'ema_decay': 1.0}, {'calibration': {'method': 'minmax'}},
                    {'start_sha256': {42: 'x'}}, {'extra': 1}):
            with self.subTest(bad), self.assertRaises(ValueError):
                qat.check_spec({**spec, **bad})

    def test_stemfix_entries(self):
        # #192: stem-only / no-quantization fine-tuning, deployed as plain models (PTQ), starts pinned to the
        # archived best checkpoints of the same seed.
        import qat
        plan = {'NEU-STQ18A': ('NEU-R18A', 'stem', 'neu_det'), 'NEU-FT18A': ('NEU-R18A', 'none', 'neu_det'),
                'NEUC050-STQ18A': ('NEUC050-R18A', 'stem', 'neu_det_c050'),
                'NEUC050-FT18A': ('NEUC050-R18A', 'none', 'neu_det_c050'),
                'NEU-STQKDG18': ('NEU-KDG18', 'stem', 'neu_det'),
                # #196: equal-budget controls and the two weld datasets
                'NEU-FTKDG18': ('NEU-KDG18', 'none', 'neu_det'),
                'LW-STQKDG18': ('LW-KDG18', 'stem', 'lohi_weld'), 'LW-FTKDG18': ('LW-KDG18', 'none', 'lohi_weld'),
                'STQKDG18': ('KDG18', 'stem', 'weld'), 'FTKDG18': ('KDG18', 'none', 'weld')}
        self.assertEqual(set(common.matrix()['stemfix']), set(plan))
        base = common.matrix()['stemfix']['NEU-STQ18A']['qat']
        for exp_id, (start, scope, dataset) in plan.items():
            with self.subTest(exp_id):
                exp = common.entries()[exp_id]
                spec = qat.check_spec(exp['qat'])
                self.assertEqual((spec['start'], spec['scope'], spec['deploy'], common.dataset_of(exp_id)), (start, scope, 'ptq', dataset))
                self.assertEqual(common.dataset_of(start), dataset)
                self.assertFalse(common.explicit_qat(exp))
                self.assertNotIn('distill', exp)
                self.assertEqual({k: v for k, v in spec.items() if k not in ('start', 'start_sha256', 'scope')},
                                 {k: v for k, v in base.items() if k not in ('start', 'start_sha256', 'scope')})
                for seed in qat.SEEDS:
                    r = qat.resolve(exp, seed)
                    self.assertEqual(r['weights'], f'outputs/rtdetr_vs_yolo26/{start}_s{seed}/best.pth')
                    record = json.loads((common.REPO / f'results/runs/rtdetr_vs_yolo26/{start}_s{seed}/'
                                         'best_validation_provenance.json').read_text())
                    self.assertEqual(r['weights_sha256'], record['checkpoint_sha256'])
        self.assertEqual((base['lr'], base['lr_backbone'], base['updates']), (1e-5, 1e-5, 3000))
        self.assertTrue(common.explicit_qat(common.experiment('QAT18-K')))
        spec = common.experiment('QAT18-K')['qat']
        for good in ({'scope': 'stem', 'deploy': 'ptq'}, {'scope': 'none', 'deploy': 'ptq'}, {'scope': 'all'}):
            qat.check_spec({**spec, **good})
        for bad in ({'scope': 'stem'}, {'deploy': 'ptq'}, {'scope': 'stem', 'deploy': 'qdq'}, {'scope': 'head'}):
            with self.subTest(bad), self.assertRaises(ValueError):
                qat.check_spec({**spec, **bad})

    def test_trainer_hands_qat_entries_to_qat_train_before_the_coco_weights(self):
        src = (HERE / 'train_rtdetr.py').read_text()
        launch = src[src.index('def launch('):]
        self.assertLess(launch.index("exp.get('qat')"), launch.index('common.checked_weights(exp)'))


@unittest.skipUnless(available('torch'), 'needs torch')
class CalibrationTests(unittest.TestCase):
    def test_entropy_clips_rare_outliers_and_keeps_a_uniform_range(self):
        import qat
        rng = np.random.default_rng(0)
        x = np.abs(rng.standard_normal(200000))
        x[:5] = 40.0
        hist, _ = np.histogram(x, qat.BINS, (0, x.max()))
        self.assertLess(qat.entropy_amax(hist, x.max()), 8.0)  # MinMax would keep 40
        u = rng.uniform(0, 1, 100000)
        hist, _ = np.histogram(u, qat.BINS, (0, 1))
        self.assertAlmostEqual(qat.entropy_amax(hist, 1.0), 1.0, places=6)
        self.assertEqual(qat.entropy_amax(np.zeros(qat.BINS), 0.0), 1e-6)


@unittest.skipUnless(rtdetr_available(), 'needs torch and rtdetr_pytorch')
class ModelTests(unittest.TestCase):
    """A real R18 student (R18A / KDG18 config) at 160x160 on the CPU."""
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
        for key, value in DECODER_DEFAULTS.items():
            cfg.setdefault('RTDETRTransformer', {}).setdefault(key, value)
        cls.config = Path(cls.tmp.name) / 'r18.yml'
        cls.config.write_text(yaml.safe_dump(cfg))
        torch.manual_seed(0)
        built = YAMLConfig(str(cls.config))
        cls.model, cls.criterion, cls.post = built.model, built.criterion, built.postprocessor
        for head in [*cls.model.decoder.dec_bbox_head, cls.model.decoder.enc_bbox_head]:
            torch.nn.init.normal_(head.layers[-1].weight, std=0.05)
        for m in cls.model.modules():  # non-trivial batch-norm statistics, so the RepVGG fusion is exercised
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.1, 0.1)
                m.running_var.uniform_(0.5, 1.5)
        cls.weights = Path(cls.tmp.name) / 'r18.pth'
        torch.save({'ema': cls.model.state_dict(), 'epoch': 50, 'best_ap': 0.5}, cls.weights)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def images(self, n=2, seed=3):
        g = self.torch.Generator().manual_seed(seed)
        return self.torch.rand(n, 3, self.SIZE, self.SIZE, generator=g)

    def batch(self):
        torch = self.torch
        targets = [{'labels': torch.tensor([1, 4]), 'boxes': torch.tensor([[0.3, 0.4, 0.1, 0.1], [0.6, 0.5, 0.3, 0.2]])},
                   {'labels': torch.tensor([5]), 'boxes': torch.tensor([[0.5, 0.5, 0.4, 0.6]])}]
        return self.images(), targets

    def features(self, model, x):
        """Encoder outputs: where the RepVGG blocks and most convolutions are, before the top-k query choice."""
        return self.torch.cat([f.flatten() for f in model.encoder(model.backbone(x))])

    def quantized(self, calibrate=True):
        import qat
        model = copy.deepcopy(self.model).eval()
        qat.attach(model)
        if calibrate:
            qat.calibrate(model, lambda: iter([self.images(2, s) for s in (5, 6)]))
        return model

    def test_fusion_is_exact_survives_deploy_and_every_convolution_is_wrapped(self):
        import qat
        torch = self.torch
        reference = copy.deepcopy(self.model).eval()
        convs_before = sum(isinstance(m, torch.nn.Conv2d) for m in reference.modules())
        repvgg = sum(type(m).__name__ == 'RepVggBlock' for m in reference.modules())
        model = copy.deepcopy(self.model).eval()
        fused, wrapped = qat.attach(model)
        self.assertEqual(fused, repvgg)
        self.assertGreater(fused, 0)
        self.assertEqual(wrapped, convs_before - repvgg)  # two branch convolutions become one per block
        self.assertFalse(any(isinstance(m, torch.nn.Conv2d) and not isinstance(p, qat.QuantConv2d)
                             for p in model.modules() for m in p.children()))
        self.assertFalse(any(hasattr(m, 'conv1') for m in model.modules() if type(m).__name__ == 'RepVggBlock'))
        qat.set_enabled(model, False)
        x = self.images()
        with torch.no_grad():
            want, got = self.features(reference, x), self.features(model, x)
            self.assertTrue(torch.allclose(want, got, atol=1e-4, rtol=1e-4))
            block = next(m for m in model.modules() if type(m).__name__ == 'RepVggBlock')
            before = block.conv.conv.weight.clone()
            block.conv.conv.weight.add_(1.0)  # stands for trained weights
            model.deploy()
            self.assertTrue(torch.equal(block.conv.conv.weight, before + 1.0))
        with self.assertRaises(ValueError):
            qat.attach(model)

    def test_quantization_is_calibrated_close_and_passes_gradients(self):
        import qat
        torch = self.torch
        model = self.quantized()
        qat.check_calibrated(model)
        x = self.images()
        with torch.no_grad():
            q = self.features(model, x)
            qat.set_enabled(model, False)
            f = self.features(model, x)
            qat.set_enabled(model, True)
            self.assertTrue(torch.isfinite(model(x)['pred_logits']).all())
        self.assertTrue(torch.isfinite(q).all())
        self.assertFalse(torch.equal(q, f))
        self.assertGreater(float(torch.corrcoef(torch.stack([q, f]))[0, 1]), 0.95)
        model.train()
        qat.freeze_bn(model)
        bn = next(m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
        stats = bn.running_mean.clone()
        images, targets = self.batch()
        losses = self.criterion(model(images, targets), targets)
        sum(losses.values()).backward()
        self.assertTrue(torch.equal(bn.running_mean, stats))
        conv = next(m for m in model.modules() if isinstance(m, qat.QuantConv2d))
        self.assertTrue(conv.conv.weight.grad is not None and conv.conv.weight.grad.abs().sum() > 0)

    def test_stem_scope_wraps_only_the_stem_and_saves_a_plain_model(self):
        # #192: scope stem wraps backbone.conv1.* only, without RepVGG fusion; plain_state() reloads strictly into
        # the plain model and gives the same outputs with the quantization switched off.
        import qat
        torch = self.torch
        model = copy.deepcopy(self.model).eval()
        fused, wrapped = qat.attach(model, 'stem')
        self.assertEqual((fused, wrapped), (0, 3))
        self.assertTrue(all(n.startswith(qat.STEM_PREFIX) for n in qat.quant_names(model)))
        self.assertTrue(any(hasattr(m, 'conv1') for m in model.modules() if type(m).__name__ == 'RepVggBlock'))
        qat.calibrate(model, lambda: iter([self.images(2, s) for s in (5, 6)]))
        with torch.no_grad():
            model.backbone.conv1.conv1_1.conv.conv.weight.add_(0.01)  # stands for fine-tuned weights
        plain = copy.deepcopy(self.model).eval()
        plain.load_state_dict(qat.plain_state(model, model.state_dict()), strict=True)
        qat.set_enabled(model, False)
        x = self.images()
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x)['pred_logits'], plain(x)['pred_logits']))
        none = copy.deepcopy(self.model).eval()
        self.assertEqual(qat.attach(none, 'none'), (0, 0))
        self.assertEqual(set(qat.plain_state(none, none.state_dict())), set(self.model.state_dict()))
        full = copy.deepcopy(self.model).eval()
        qat.attach(full)
        with self.assertRaises(ValueError):
            qat.plain_state(full, full.state_dict())

    def test_quantized_checkpoint_reloads_strictly_into_a_fresh_attached_model(self):
        import qat
        torch = self.torch
        model = self.quantized()
        state = model.state_dict()
        self.assertTrue(any(k.endswith('input_amax') for k in state))
        fresh = copy.deepcopy(self.model).eval()
        qat.attach(fresh)
        fresh.load_state_dict(state, strict=True)
        qat.check_calibrated(fresh)
        x = self.images()
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x)['pred_logits'], fresh(x)['pred_logits']))
        qat.prepare_export(fresh)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x)['pred_logits'], fresh(x)['pred_logits']))

    def test_start_weights_resolve_against_the_server_root_from_another_directory(self):
        # #165: run.sh starts the trainer in rtdetr_vs_yolo26/, and the matrix paths are relative to the root.
        import os
        import shutil
        from unittest import mock
        import qat
        import qat_train
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as elsewhere:
            try:
                os.chdir(elsewhere)
                with mock.patch.object(common, 'ROOT', Path(root)):
                    for name in ENTRIES:
                        exp = qat.resolve(common.experiment(name), 42)
                        relative = Path(exp['weights'])
                        self.assertFalse(relative.is_absolute(), name)
                        target = Path(root) / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(self.weights, target)
                        digest = hashlib.sha256(target.read_bytes()).hexdigest()
                        model = copy.deepcopy(self.model)
                        report = qat_train.load_start(model, exp['weights'], digest)
                        self.assertEqual(report['path'], str(target))
                        self.assertEqual(report['sha256'], digest)
                        with self.assertRaisesRegex(SystemExit, 'sha256'):  # found, then checked against the pin
                            qat_train.load_start(model, exp['weights'], exp['weights_sha256'])
            finally:
                os.chdir(cwd)

    def test_tensorrt_layer_names_cover_every_wrapped_convolution(self):
        # qat_probe.py reads the PTQ engine's input ranges through these names: every wrapped convolution of the
        # R18 student must map onto exactly one Conv node of the exported graph.
        import qat
        layers = json.loads(PTQ_LAYERS.read_text())['Layers']
        nodes = {n for layer in layers for n in re.findall(r'(/model/\S+?/Conv)(?=\s|\)|$)', layer['Name'])}
        paths = {qat.onnx_module_path(n) for n in nodes}
        self.assertEqual(len(paths), len(nodes))
        model = self.quantized(calibrate=False)
        self.assertEqual(paths, set(qat.quant_names(model)))
        self.assertEqual(qat.onnx_module_path('/model/encoder/input_proj.0/input_proj.0.0/Conv'), 'encoder.input_proj.0.0')
        self.assertEqual(qat.onnx_module_path('/model/encoder/fpn_blocks.0/bottlenecks/bottlenecks.2/conv/Conv'),
                         'encoder.fpn_blocks.0.bottlenecks.2.conv')

    def test_input_and_weight_quantization_switch_independently(self):
        import torch.nn.functional as F
        import qat
        torch = self.torch
        model = self.quantized()
        m = qat.quant_modules(model)[5]
        x = self.torch.rand(1, m.conv.in_channels, 12, 12) * float(m.input_amax) * 1.5
        c = m.conv

        def conv(inp, w):
            return F.conv2d(inp, w, c.bias, c.stride, c.padding, c.dilation, c.groups)
        with torch.no_grad():
            both = m(x)
            m.quant_input = False
            weights = m(x)
            m.quant_input, m.quant_weight = True, False
            inputs = m(x)
            m.quant_weight = True
            self.assertTrue(torch.equal(weights, conv(x, m.quantize_weight())))
            self.assertTrue(torch.equal(inputs, conv(m.quantize_input(x), c.weight)))
            self.assertTrue(torch.equal(both, conv(m.quantize_input(x), m.quantize_weight())))
            self.assertFalse(torch.equal(inputs, c(x)))  # 1.5 x amax: the input range clips

    def test_self_distillation_step_and_fixed_budget_updates(self):
        import distill
        import qat
        import qat_train
        torch = self.torch
        spec = {**common.experiment('QAT18-KS')['distill'], 'teacher_native_config': str(self.config),
                'teacher_weights': str(self.weights),
                'teacher_weights_sha256': hashlib.sha256(self.weights.read_bytes()).hexdigest(), 'general_points': 40}
        d = distill.Distiller(spec)
        model = copy.deepcopy(self.model)
        qat_train.load_start(model, self.weights, spec['teacher_weights_sha256'])
        qat.attach(model)
        qat.calibrate(model, lambda: iter([self.images(2, 7)]))
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)

        def base_forward(name, m, x, t, args, training):
            return m(x, t if training else None), None

        def base_loss_for(name, crit, outputs, t, extra):
            return crit(outputs, t)

        forward, loss_for = d.wrap_forward(base_forward), d.wrap_loss(base_loss_for)
        images, targets = self.batch()
        loader = [(images, targets)] * 2
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        seen = []
        before = {k: v.clone() for k, v in ema.state_dict().items()}
        updates, skipped, epochs = qat_train.run_updates(
            model, ema, self.criterion, loader, optimizer, scaler, forward=forward, loss_for=loss_for,
            training_loss=lambda name, crit, losses: sum(losses.values()), args=None, accum=1, target=3, decay=0.5,
            clip=0.1, device=torch.device('cpu'), amp=False,
            on_update=lambda u, e, loss, parts: seen.append((u, e, set(parts))))
        self.assertEqual((updates, skipped, epochs), (3, 0, 2))
        self.assertEqual([u for u, _, _ in seen], [1, 2, 3])
        self.assertTrue({'loss_kd_cls', 'loss_kd_box'} <= seen[0][2])
        self.assertFalse(any(p.grad is not None for p in d.teacher.parameters()))
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in ema.state_dict().items() if v.is_floating_point()))
        self.assertTrue(all(torch.equal(before[k], v) for k, v in ema.state_dict().items() if k.endswith('input_amax')))


@unittest.skipUnless(rtdetr_available() and available('onnx') and available('onnxruntime'),
                     'needs torch, rtdetr_pytorch, onnx and onnxruntime')
class ExportTests(unittest.TestCase):
    def test_qdq_export_has_constant_scales_and_onnxruntime_matches(self):
        import onnx
        import onnxruntime
        import torch
        from onnx import numpy_helper
        import qat
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
                                  torch.nn.Conv2d(8, 4, 1)).eval()
        net[1].running_mean.uniform_(-0.2, 0.2)
        net[1].running_var.uniform_(0.5, 1.5)
        qat.attach(net)
        qat.calibrate(net, lambda: iter([torch.rand(2, 3, 32, 32) for _ in range(2)]))
        qat.prepare_export(net)
        x = torch.rand(1, 3, 32, 32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'q.onnx'
            with torch.no_grad():
                want = net(x).numpy()
                torch.onnx.export(net, (x,), str(path), input_names=['x'], output_names=['y'], opset_version=16)
            model = onnx.load(str(path))
            init = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
            const = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in model.graph.node
                     if n.op_type == 'Constant'}
            qdq = [n for n in model.graph.node if n.op_type in ('QuantizeLinear', 'DequantizeLinear')]
            self.assertEqual(sum(n.op_type == 'DequantizeLinear' for n in qdq), 4)  # 2 convolutions x (input, weight)
            for n in qdq:
                scale, zero = ({**init, **const}.get(n.input[1]), {**init, **const}.get(n.input[2]))
                self.assertIsNotNone(scale, f'{n.name}: scale is not a constant')
                self.assertIsNotNone(zero, f'{n.name}: zero point is not a constant')
                self.assertEqual(zero.dtype, np.int8)
                self.assertTrue((zero == 0).all() and (scale > 0).all())
            got = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider']).run(None, {'x': x.numpy()})[0]
        self.assertLess(float(np.abs(got - want).max()), 1e-3 * max(1.0, float(np.abs(want).max())))


@unittest.skipUnless(available('torch') and available('onnx'), 'needs torch and onnx')
class TensorRTScaleTests(unittest.TestCase):
    @staticmethod
    def exported_detector(tmp):
        """A two-convolution detector exported the way the PTQ engines were (wrapper attribute `model`), with a
        TensorRT-format calibration cache for its convolution inputs: (detector, onnx, cache, input tensors)."""
        import torch
        import qat

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input_proj = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1),
                                                                           torch.nn.BatchNorm2d(4))])

            def forward(self, x):
                return self.input_proj[0](x).relu()

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(4, 2, 3, padding=1)

            def forward(self, x):
                return self.conv(x)

        class Detector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder, self.decoder = Encoder(), Decoder()

            def forward(self, x):
                return self.decoder(self.encoder(x))

        class Export(torch.nn.Module):  # the official export wrapper keeps the detector as `model`
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, x):
                return self.model(x)

        detector = Detector().eval()
        path, cache = Path(tmp) / 'm.onnx', Path(tmp) / 'int8.cache'
        torch.onnx.export(Export(detector), (torch.rand(1, 3, 8, 8),), str(path), opset_version=16,
                          input_names=['images'])
        inputs = qat.conv_input_tensors(path)
        scales = {inputs['encoder.input_proj.0.0']: 0.02, inputs['decoder.conv']: 0.5, 'unused': 1.0}
        cache.write_text('TRT-100300-EntropyCalibration2\n' + ''.join(
            f'{name}: {struct.pack("!f", value).hex()}\n' for name, value in scales.items()))
        return detector, path, cache, inputs

    def test_engine_cache_scales_reach_the_wrapped_convolutions(self):
        import qat
        with tempfile.TemporaryDirectory() as tmp:
            detector, path, cache, inputs = self.exported_detector(tmp)
            self.assertEqual(set(inputs), {'encoder.input_proj.0.0', 'decoder.conv'})
            self.assertAlmostEqual(qat.read_tensorrt_cache(cache)[inputs['decoder.conv']], 0.5)
            qat.attach(detector)
            found, missing = qat.tensorrt_amax(detector, cache, path)
            with self.assertRaises(ValueError):
                qat.read_tensorrt_cache(path)  # not a cache
        self.assertEqual(missing, [])
        self.assertAlmostEqual(found['encoder.input_proj.0.0'], 0.02 * 127, places=5)
        self.assertAlmostEqual(found['decoder.conv'], 0.5 * 127, places=5)

    def test_qat_takes_the_ranges_of_the_start_runs_own_ptq_engine(self):
        # #165: the QAT input ranges are those of the start run's PTQ engine, which must come from these very
        # start weights, the registered entropy calibrator and the registered calibration list.
        from unittest import mock
        import qat
        import qat_train
        with tempfile.TemporaryDirectory() as tmp:
            detector, path, cache, _ = self.exported_detector(tmp)
            qat.attach(detector)
            run = Path(tmp) / 'KDG18_s42'
            (run / 'quant').mkdir(parents=True)
            calib_list = Path(tmp) / 'calib_images.txt'
            calib_list.write_text('a.jpg\nb.jpg\n')
            export = {'checkpoint_sha256': 'start-sha', 'weights_selection': 'best', 'weights': 'EMA',
                      'onnx': str(path), 'onnx_sha256': common.sha256(path)}
            build = {'calibrator': 'IInt8EntropyCalibrator2', 'calibration_list_sha256': common.sha256(calib_list),
                     'onnx_sha256': export['onnx_sha256'], 'calibration_cache': str(cache), 'engine_sha256': 'e',
                     'calibration_images': 500}
            exp = {'qat': {'start': 'KDG18'}, 'weights_sha256': 'start-sha'}

            def ranges(export_change=None, build_change=None):
                (run / 'quant/export.json').write_text(json.dumps({**export, **(export_change or {})}))
                (run / 'quant/int8_build.json').write_text(json.dumps({**build, **(build_change or {})}))
                with mock.patch.object(common, 'run_dir', lambda exp_id, seed: run if (exp_id, seed) == ('KDG18', 42)
                                       else None):
                    return qat_train.ptq_ranges(detector, exp, 42, list_path=calib_list)
            record = ranges()
            self.assertEqual((record['method'], record['modules'], record['cache_sha256']),
                             ('tensorrt_ptq', 2, common.sha256(cache)))
            amax = {n: float(m.input_amax) for n, m in zip(qat.quant_names(detector), qat.quant_modules(detector))}
            self.assertAlmostEqual(amax['encoder.input_proj.0.0'], 0.02 * 127, places=5)
            self.assertAlmostEqual(amax['decoder.conv'], 0.5 * 127, places=5)
            for export_change, build_change in (({'checkpoint_sha256': 'other'}, None),
                                                ({'weights_selection': 'last'}, None),
                                                (None, {'onnx_sha256': 'other'}),
                                                (None, {'calibrator': 'IInt8MinMaxCalibrator'}),
                                                (None, {'calibration_list_sha256': 'other'}),
                                                ({'onnx_sha256': 'other'}, {'onnx_sha256': 'other'})):
                with self.subTest(export=export_change, build=build_change), self.assertRaises(SystemExit):
                    ranges(export_change, build_change)
            cache.write_text(cache.read_text().splitlines()[0] + '\n')  # no ranges at all
            with self.assertRaises(SystemExit):
                ranges()


class QatEngineBindingTests(unittest.TestCase):
    """QAT (Q/DQ) exports skip the ONNX Runtime FP32 check (user decision 2026-11-28, #165); the engine must still
    be the explicit Q/DQ build of the run's unchanged export."""

    def test_qat_engine_needs_its_own_unchanged_export_and_explicit_build(self):
        from quant import fp32_verification as fv
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'QAT18-KS_s42'
            q = run / 'quant'
            q.mkdir(parents=True)
            onnx, engine = q / 'model.onnx', q / 'int8.engine'
            onnx.write_bytes(b'qdq graph')
            engine.write_bytes(b'engine')
            (q / 'export.json').write_text(json.dumps({'onnx': str(onnx), 'onnx_sha256': common.sha256(onnx)}))
            build = {'precision': 'int8', 'quantization': 'explicit_qdq', 'onnx_sha256': common.sha256(onnx),
                     'engine_sha256': common.sha256(engine)}

            def check(change=None):
                (q / 'int8_build.json').write_text(json.dumps({**build, **(change or {})}))
                return fv.require_qat_engine(run, 'int8')
            record = check()
            self.assertEqual((record['status'], record['full_validation']), ('skipped', False))
            self.assertEqual(record['bindings']['onnx']['sha256'], common.sha256(onnx))
            self.assertIn('#165', record['reason'])
            for change in ({'quantization': 'implicit_calibration'}, {'onnx_sha256': 'other'},
                           {'engine_sha256': 'other'}, {'precision': 'fp16'}):
                with self.subTest(change), self.assertRaises(ValueError):
                    check(change)
            onnx.write_bytes(b'changed graph')  # re-exported without a new export.json
            with self.assertRaises(ValueError):
                check()

    def test_engine_build_and_tensorrt_evaluation_take_the_qat_path_only_for_qat_runs(self):
        build = (HERE / 'quant/build_engine.py').read_text()
        self.assertIn("qat_export_binding(run) if explicit else require_verified_fp32(run, export['onnx'])", build)
        self.assertLess(build.index("explicit = common.explicit_qat(common.experiment"), build.index('qat_export_binding(run)'))
        evaluate = (HERE / 'quant/evaluate_backend.py').read_text()
        self.assertIn('qat_run = common.explicit_qat(common.experiment(', evaluate)
        self.assertIn('require_qat_engine(run, a.precision) if qat_run else', evaluate)


@unittest.skipUnless(available('torch'), 'needs torch')
class ProbeTests(unittest.TestCase):
    def test_each_configuration_gets_its_own_new_folder_in_an_empty_output(self):
        # #165: rtdetr_lib.evaluate writes validation_predictions.json into the folder it is given without creating
        # it; the probe starts from an empty output (it refuses a non-empty one), so it creates each folder itself.
        import qat_probe
        calls = []

        def fake_evaluate(folder):  # what rtdetr_lib.evaluate writes, without creating the folder
            calls.append(folder)
            (folder / 'validation_predictions.json').write_text('{"ids": [], "results": []}')
            (folder / 'validation_metrics.json').write_text('{"metrics": [0.5, 0.7, 0.6]}')
            return [0.5, 0.7, 0.6] + [0.0] * 9, 349
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'qat_probe' / 'KDG18_s42'
            out.mkdir(parents=True)
            self.assertEqual(list(out.iterdir()), [])
            for name in qat_probe.CONFIGS[:2]:
                row = qat_probe.evaluate_config(out, name, fake_evaluate)
                self.assertEqual((row['ap50_95'], row['ap50'], row['ap75'], row['images']), (0.5, 0.7, 0.6, 349))
                self.assertFalse((out / name / 'validation_predictions.json').exists())
                self.assertTrue((out / name / 'validation_metrics.json').exists())
            self.assertEqual(calls, [out / n for n in qat_probe.CONFIGS[:2]])
            with self.assertRaises(FileExistsError):  # a configuration never reuses a folder
                qat_probe.evaluate_config(out, qat_probe.CONFIGS[0], fake_evaluate)


if __name__ == '__main__':
    unittest.main()
