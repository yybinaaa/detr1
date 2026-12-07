"""#195: test-time contrast domains, natural-contrast bins, weight-bit dose, stem CLE and the COCO probe (CPU only)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import public_data  # noqa: E402
from quant import precision_segments as ps  # noqa: E402


def toy_stem():
    """conv-BN-ReLU, conv-ReLU, conv(no bias)-ReLU, max pool, named like the PResNet stem (as in #194's test)."""
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(5)
    p = '/model/backbone/conv1/'
    inits, nodes = [], []

    def add(name, value):
        inits.append(numpy_helper.from_array(np.asarray(value, np.float32), name))
        return name

    nodes.append(helper.make_node('Conv', ['images', add('w1', rng.standard_normal((4, 3, 3, 3)) * [[[[1.0]]], [[[8.0]]], [[[0.2]]], [[[1.0]]]]),
                                           add('b1', rng.standard_normal(4))],
                                  ['y1'], name=p + 'conv1_1/conv/Conv', strides=[2, 2], pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('BatchNormalization', ['y1', add('g', rng.uniform(0.5, 2, 4)), add('be', rng.standard_normal(4)),
                                  add('mn', rng.standard_normal(4)), add('vr', rng.uniform(0.5, 2, 4))], ['z1'],
                                  name=p + 'conv1_1/norm/BN'))
    nodes.append(helper.make_node('Relu', ['z1'], ['a1'], name=p + 'conv1_1/act/Relu'))
    nodes.append(helper.make_node('Conv', ['a1', add('w2', rng.standard_normal((4, 4, 3, 3))), add('b2', rng.standard_normal(4))],
                                  ['y2'], name=p + 'conv1_2/conv/Conv', pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Relu', ['y2'], ['a2'], name=p + 'conv1_2/act/Relu'))
    nodes.append(helper.make_node('Conv', ['a2', add('w3', rng.standard_normal((6, 4, 3, 3)))],
                                  ['y3'], name=p + 'conv1_3/conv/Conv', pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node('Relu', ['y3'], ['a3'], name=p + 'conv1_3/act/Relu'))
    nodes.append(helper.make_node('MaxPool', ['a3'], ['out'], name='/model/backbone/MaxPool', kernel_shape=[3, 3],
                                  strides=[2, 2], pads=[1, 1, 1, 1]))
    graph = helper.make_graph(nodes, 'stem', [helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 16, 16])],
                              [helper.make_tensor_value_info('out', TensorProto.FLOAT, [1, 6, 4, 4])], inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])


class ContrastModeTests(unittest.TestCase):
    def test_haze_dark_noisy_match(self):
        rng = np.random.default_rng(0)
        img = rng.integers(40, 200, (32, 32), dtype=np.uint8)
        haze = public_data.contrast_image(img, 'haze', 0.5).astype(float)
        expected = np.round(0.5 * img + 0.5 * public_data.HAZE_AIRLIGHT)
        self.assertTrue(np.array_equal(haze, expected))
        self.assertGreater(haze.mean(), img.mean())  # the veil brightens
        self.assertAlmostEqual(haze.std(), 0.5 * img.std(), delta=0.5)
        a = public_data.contrast_image(img, 'dark', 0.25, rng=public_data.image_rng('test', 'x.jpg'))
        b = public_data.contrast_image(img, 'dark', 0.25, rng=public_data.image_rng('test', 'x.jpg'))
        self.assertTrue(np.array_equal(a, b))  # the noise is fixed by split and file name
        self.assertLess(a.mean(), img.mean() * 0.7)
        noisy = public_data.contrast_image(img, 'noisy', 0.25, rng=public_data.image_rng('test', 'x.jpg'))
        self.assertAlmostEqual(noisy.astype(float).mean(), img.mean(), delta=6)
        self.assertGreater(np.abs(noisy.astype(float) - img).mean(), 1.0)
        with self.assertRaises(ValueError):
            public_data.contrast_image(img, 'dark', 0.25)
        matched = public_data.contrast_image(img, 'match', None, ref=(120.0, 50.0)).astype(float)
        self.assertAlmostEqual(matched.mean(), 120.0, delta=1.5)
        self.assertAlmostEqual(matched.std(), 50.0, delta=1.5)
        rgb = np.stack([img, img // 2, img // 3], axis=-1)
        try:
            import cv2  # noqa: F401
        except ImportError:
            return
        for mode in ('he', 'clahe'):
            for x in (img, rgb):
                out = public_data.contrast_image(x, mode, None)
                self.assertEqual((out.shape, out.dtype), (x.shape, np.uint8))
        he = public_data.contrast_image(img, 'he', None)
        self.assertGreater(int(he.max()) - int(he.min()), int(img.max()) - int(img.min()))  # spread to the full range

    def test_registry_and_family(self):
        self.assertEqual({n: v[0] for n, v in public_data.CONTRAST_VARIANTS.items()}, common.CONTRAST_SOURCE)
        self.assertEqual(common.contrast_family('neu_det_c050_he'), 'neu_det')
        self.assertEqual(common.contrast_family('lohi_weld_c030_match'), 'lohi_weld')
        self.assertEqual(common.contrast_family('neu_det_haze050'), 'neu_det')
        self.assertIn('neu_det_c030', public_data.TEST_ONLY)
        self.assertNotIn('lohi_weld_c030', public_data.TEST_ONLY)
        self.assertNotIn('neu_det_c050', public_data.TEST_ONLY)
        for name in public_data.TEST_ONLY:
            with self.subTest(name):
                self.assertTrue(common.DATASETS[name].get('test_images_only'))
                self.assertEqual(common.DATASETS[name]['root'], f'data/public/{name}')
                src = common.DATASETS[common.contrast_family(name)]
                self.assertEqual((common.DATASETS[name]['classes'], common.DATASETS[name]['input_size']),
                                 (src['classes'], src['input_size']))

    def test_test_only_copy_writes_the_test_images(self):
        from PIL import Image
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / 'src', Path(tmp) / 'out'
            for split in public_data.SPLITS:
                (src / 'images' / split).mkdir(parents=True)
                (src / 'labels' / split).mkdir(parents=True)
                Image.fromarray(np.full((8, 8), 100 + len(split), np.uint8), 'L').save(src / 'images' / split / 'a.png')
                (src / 'labels' / split / 'a.txt').write_text('0 0.5 0.5 0.2 0.2\n')
            (src / 'annotations').mkdir()
            for split in public_data.SPLITS:
                (src / 'annotations' / f'instances_{split}.json').write_text('{}')
            (src / 'data.yaml').write_text(yaml.safe_dump({'path': str(src), 'names': {0: 'x'}}))
            (src / 'conversion_report.json').write_text('{}')
            report = public_data.write_contrast_variant(src, out, 'haze', 0.5, splits=('test',))
            self.assertEqual(sorted(report['splits']), ['test'])
            self.assertTrue((out / 'images/test/a.png').is_file())
            self.assertFalse((out / 'images/train').exists())
            self.assertEqual(sorted(p.name for p in (out / 'annotations').iterdir()),
                             [f'instances_{s}.json' for s in sorted(public_data.SPLITS)])
            self.assertEqual(report['model_constants']['haze_airlight'], public_data.HAZE_AIRLIGHT)


class WeightBitsTests(unittest.TestCase):
    def test_fake_quant_bits(self):
        rng = np.random.default_rng(1)
        w = rng.standard_normal((5, 3, 3, 3))
        self.assertTrue(np.array_equal(ps.fake_quant_weight(w), ps.fake_quant_weight(w, bits=8)))
        errors = [np.abs(ps.fake_quant_weight(w, bits=b) - w).mean() for b in (4, 6, 8)]
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        w4 = ps.fake_quant_weight(w, bits=4)
        for c in range(5):  # 7 levels per sign
            step = np.abs(w[c]).max() / 7
            self.assertTrue(np.allclose(w4[c] / step, np.round(w4[c] / step)))
        with self.assertRaises(ValueError):
            ps.fake_quant_weight(w, bits=9)
        from quant import bias_correction as bc
        k = np.ones(5)
        self.assertTrue(np.allclose(bc.weight_error(w, k, 6), ps.fake_quant_weight(w, bits=6) - w))


class StemCleTests(unittest.TestCase):
    def test_cle_is_exact_and_equalizes(self):
        try:
            import onnx
            import onnxruntime as ort
        except ImportError:
            self.skipTest('onnx / onnxruntime not installed')
        from quant import stem_cle
        base = toy_stem()
        model, ranges = stem_cle.rewrite(base, iterations=20)
        onnx.checker.check_model(model)
        self.assertFalse([n for n in model.graph.node if n.op_type == 'BatchNormalization'])
        run = lambda m, x: ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider']).run(None, {'images': x})[0]
        rng = np.random.default_rng(2)
        for x in ((0.3 + 0.02 * rng.standard_normal((1, 3, 16, 16))).astype(np.float32),
                  rng.uniform(0, 1, (1, 3, 16, 16)).astype(np.float32)):
            ref = run(base, x)
            self.assertTrue(np.allclose(run(model, x), ref, rtol=1e-4, atol=1e-4 * np.abs(ref).max()))
        # conv1_1's channel ranges are deliberately unequal; CLE brings them closer.
        self.assertLess(ranges['after'][0]['max_over_min'], ranges['before'][0]['max_over_min'])
        self.assertEqual(stem_cle.tag_of(True), 'stemcleb')


class ContrastBinTests(unittest.TestCase):
    def test_bins_classes_and_rank_correlation(self):
        from quant import contrast_bins as cb
        self.assertEqual(cb.equal_bins([5, 1, 3, 2, 4, 0, 7, 6], 4).tolist(), [2, 0, 1, 1, 2, 0, 3, 3])
        gt = {'annotations': [{'image_id': 1, 'category_id': 2}, {'image_id': 1, 'category_id': 2},
                              {'image_id': 1, 'category_id': 0}, {'image_id': 2, 'category_id': 3},
                              {'image_id': 2, 'category_id': 1}, {'image_id': 3, 'category_id': 0, 'iscrowd': 1}]}
        self.assertEqual(cb.dominant_class(gt, [1, 2, 3]), {1: 2, 2: 1, 3: None})
        stats = {i: {'rho': r, 'sigma': s} for i, r, s in [(1, 0.1, 9), (2, 0.4, 1), (3, 0.2, 2), (4, 0.3, 3)]}
        bins = cb.assign(stats, {1: 'a', 2: 'a', 3: 'b', 4: 'b'}, 2)
        self.assertEqual(bins['within_class_rho'], {1: 0, 2: 1, 3: 0, 4: 1})
        self.assertEqual(bins['rho'], {1: 0, 2: 1, 3: 0, 4: 1})
        self.assertEqual(bins['sigma'], {1: 1, 2: 0, 3: 0, 4: 1})
        self.assertAlmostEqual(cb.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(cb.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        mu, sigma, rho = cb.image_stats(np.array([0.2, 0.4]))
        self.assertAlmostEqual(rho, sigma / mu)


class CocoContrastTests(unittest.TestCase):
    def test_models_levels_and_report(self):
        from quant import coco_contrast as cc
        entries = common.entries()
        for model, (family, entry) in cc.MODELS.items():
            with self.subTest(model):
                self.assertEqual(entries[entry]['family'], family)
                self.assertTrue(entries[entry]['weights_sha256'])
        self.assertTrue(cc.RTDETR_CONFIG.is_file())
        self.assertEqual(cc.LEVELS['c050'], ('scale', 0.5))
        arr = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        self.assertIs(cc.contrast_fn('c100')(arr), arr)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'split.json').write_text('{}')
            metrics = out / 'rtdetr-r18' / 'metrics'
            metrics.mkdir(parents=True)
            for tag, aps in {'fp16': (40.0, 38.0), 'int8': (39.0, 34.0), 'int8_biascorr-stem': (39.5, 36.0)}.items():
                for level, ap in zip(('c100', 'c050'), aps):
                    (metrics / f'{tag}_{level}.json').write_text(json.dumps({'tag': tag, 'level': level, 'ap': ap}))
            (metrics / 'int8_c030.json').write_text(json.dumps({'tag': 'int8', 'level': 'c030', 'ap': 1, 'limit': 50}))
            with mock.patch.object(cc, 'OUT', out):
                cc.report(None)
            summary = json.loads((out / 'report/summary.json').read_text())['rtdetr-r18']
            self.assertEqual(summary['loss'], {'c100': 1.0, 'c050': 4.0})
            self.assertAlmostEqual(summary['recovery']['int8_biascorr-stem']['c050'], 0.5)
            self.assertNotIn('c030', summary['ap']['int8'])  # smoke runs (--limit) are left out
            self.assertTrue((out / 'report/summary.md').read_text().startswith('# COCO'))



class FreezeStemTests(unittest.TestCase):
    """#197: training with the stem fixed at its loaded weights."""

    def test_entries(self):
        mx = common.matrix()
        guard = mx['stemguard']
        self.assertEqual(set(guard), {'NEU-FS18A', 'NEUC050-FS18A', 'NEU-FSKDG18'})
        pairs = {'NEU-FS18A': 'NEU-R18A', 'NEUC050-FS18A': 'NEUC050-R18A', 'NEU-FSKDG18': 'NEU-KDG18'}
        entries = common.entries()
        descriptive = {'title', 'base', 'change', 'role', 'freeze_stem'}
        for exp_id, base in pairs.items():
            with self.subTest(exp_id):
                exp, ref = entries[exp_id], entries[base]
                self.assertIs(exp['freeze_stem'], True)
                self.assertEqual({k: v for k, v in exp.items() if k not in descriptive},
                                 {k: v for k, v in ref.items() if k not in descriptive})

    def test_freeze_stem_keeps_the_stem_fixed(self):
        try:
            import copy
            import torch
            import torch.nn as nn
            import rtdetr_lib
        except Exception as e:  # torch or the trainer missing in this environment
            self.skipTest(f'rtdetr_lib not importable: {e}')

        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU())
                self.res = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1), nn.BatchNorm2d(4))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = Backbone()

            def forward(self, x):
                return self.backbone.res(self.backbone.conv1(x))

        torch.manual_seed(0)
        model = Model()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        info = rtdetr_lib.freeze_stem(model)
        self.assertEqual(info, {'parameters': 4 * 3 * 9 + 4 + 8, 'batchnorms': 1})
        ema = copy.deepcopy(model)
        model.train()
        self.assertFalse(model.backbone.conv1[1].training)
        self.assertTrue(model.backbone.res[1].training)
        opt = torch.optim.AdamW(model.parameters(), lr=0.1)
        for _ in range(3):
            opt.zero_grad()
            model(torch.rand(2, 3, 8, 8) * 5).sum().backward()
            opt.step()
        after = model.state_dict()
        for k, v in before.items():
            if k.startswith('backbone.conv1.'):
                self.assertTrue(torch.equal(after[k], v), k)
        self.assertFalse(torch.equal(after['backbone.res.0.weight'], before['backbone.res.0.weight']))
        Model().load_state_dict(after)  # an ordinary model loads it strictly
        ema.train()
        self.assertFalse(ema.backbone.conv1[1].training)

    def test_ema_keeps_the_frozen_stem_exact(self):
        """The trainer's EMA blend drifts a constant tensor by rounding (Codex, #197: 1.2e-7 after 1,000 steps);
        copy_frozen_stem must leave the EMA stem bit-identical to the model across the warm-up."""
        try:
            import copy
            import sys as _sys
            import torch
            import torch.nn as nn
            import rtdetr_lib
            _sys.path.insert(0, str(common.REPO / 'benchmarks/weld_only'))
            from training_updates import amp_step_with_ema
        except Exception as e:
            self.skipTest(f'trainer not importable: {e}')

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Module()
                self.backbone.conv1 = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
                self.head = nn.Linear(2, 2)

        torch.manual_seed(1)
        model = Model()
        with torch.no_grad():  # values whose blend is not exact in float32
            for p in model.backbone.conv1.parameters():
                p.copy_(torch.rand_like(p) * 3.3 + 0.1)
            model.backbone.conv1[1].running_var.copy_(torch.rand(4) + 0.37)
        rtdetr_lib.freeze_stem(model)
        ema = copy.deepcopy(model)
        start = {k: v.clone() for k, v in model.state_dict().items()}

        class Scaler:
            def get_scale(self):
                return 1.0

            def step(self, optimizer):
                pass

            def update(self):
                pass
        cfg = {'ema_decay': 0.9999, 'ema_warmups': 2000}
        updates, drift = 0, False
        for _ in range(3000):
            updates = amp_step_with_ema(None, Scaler(), model, ema, updates, cfg)
            drift = drift or any(not torch.equal(ema.state_dict()[k], start[k]) for k in start if 'conv1' in k)
            self.assertEqual(rtdetr_lib.copy_frozen_stem(model, ema), 7)  # 2 conv + 5 BN tensors
            for k, v in start.items():
                if 'backbone.conv1.' in k:
                    self.assertTrue(torch.equal(ema.state_dict()[k], v), k)
        self.assertTrue(drift)  # without the copy, the blend alone would have moved the stem


if __name__ == '__main__':
    unittest.main()
