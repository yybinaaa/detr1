"""N1, N2, F4 and NF4 differ from A6 only where their entries say, NWD matches its formula, and F4's COCO
initialisation puts every pretrained per-level module on the level it was trained on."""
import importlib.util
import math
import sys
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

A6_NATIVE = common.REPO / 'benchmarks/weld_only/configs/rtdetr_native.yml'
CONFIGS = HERE / 'configs'
DESCRIPTIVE = {'id', 'title', 'role', 'base', 'change', 'native_config'}


def native(path):
    return yaml.safe_load(Path(path).read_text())


def real_nwd_module():
    """nwd_criterion from the real rtdetr_pytorch package (DETR environment only)."""
    if importlib.util.find_spec('torch') is None:
        return None
    sys.path.insert(0, str(common.REPO / 'rtdetr_pytorch'))
    try:
        import nwd_criterion
    except Exception:  # torchvision other than the server's 0.15 cannot import rtdetr_pytorch's data package
        return None
    return nwd_criterion


class DefinitionTests(unittest.TestCase):
    def test_n1_adds_only_the_nwd_loss(self):
        a6, n1 = native(A6_NATIVE), native(CONFIGS / 'rtdetr_native_nwd_loss.yml')
        self.assertEqual((a6.pop('criterion'), n1.pop('criterion')), ('SetCriterion', 'NWDSetCriterion'))
        a6_loss, n1_loss = a6.pop('SetCriterion'), n1.pop('NWDSetCriterion')
        self.assertEqual(a6, n1)
        self.assertEqual(n1_loss.pop('weight_dict'), {**a6_loss.pop('weight_dict'), 'loss_nwd': 2})
        self.assertEqual((n1_loss.pop('nwd_constant'), n1_loss.pop('nwd_scale')), (12.8, 1280))
        self.assertEqual(n1_loss, a6_loss)  # losses, alpha, gamma and the matcher unchanged

    def test_n2_is_n1_with_nwd_in_the_matcher(self):
        n1, n2 = native(CONFIGS / 'rtdetr_native_nwd_loss.yml'), native(CONFIGS / 'rtdetr_native_nwd.yml')
        m1, m2 = n1['NWDSetCriterion'].pop('matcher'), n2['NWDSetCriterion'].pop('matcher')
        self.assertEqual(n1, n2)
        self.assertEqual((m1.pop('type'), m2.pop('type')), ('HungarianMatcher', 'NWDHungarianMatcher'))
        self.assertEqual(m2.pop('weight_dict'), {**m1.pop('weight_dict'), 'cost_nwd': 2})
        self.assertEqual((m2.pop('nwd_constant'), m2.pop('nwd_scale')), (12.8, 1280))
        self.assertEqual(m1, m2)

    def test_f4_changes_only_the_feature_levels(self):
        a6, f4 = native(A6_NATIVE), native(CONFIGS / 'rtdetr_native_stride4.yml')
        self.assertEqual(f4['PResNet'].pop('return_idx'), [0, 1, 2, 3])
        a6['PResNet'].pop('return_idx')
        self.assertEqual(f4['HybridEncoder'].pop('in_channels'), [256, 512, 1024, 2048])
        self.assertEqual(f4['HybridEncoder'].pop('feat_strides'), [4, 8, 16, 32])
        self.assertEqual(f4['HybridEncoder'].pop('use_encoder_idx'), [3])  # AIFI stays on stride 32
        for key in ('in_channels', 'feat_strides', 'use_encoder_idx'):
            a6['HybridEncoder'].pop(key)
        self.assertEqual(f4['RTDETRTransformer'].pop('feat_channels'), [256] * 4)
        self.assertEqual(f4['RTDETRTransformer'].pop('feat_strides'), [4, 8, 16, 32])
        self.assertEqual(f4['RTDETRTransformer'].pop('num_levels'), 4)
        for key in ('feat_channels', 'feat_strides', 'num_levels'):
            a6['RTDETRTransformer'].pop(key)
        self.assertEqual(a6, f4)

    def test_nf4_is_f4_model_with_n2_criterion(self):
        f4, n2 = native(CONFIGS / 'rtdetr_native_stride4.yml'), native(CONFIGS / 'rtdetr_native_nwd.yml')
        nf4 = native(CONFIGS / 'rtdetr_native_nwd_stride4.yml')
        self.assertEqual(nf4.pop('NWDSetCriterion'), n2.pop('NWDSetCriterion'))
        self.assertEqual(nf4.pop('criterion'), n2.pop('criterion'))
        f4.pop('SetCriterion'), f4.pop('criterion')
        self.assertEqual(nf4, f4)

    def test_entries_differ_from_a6_only_where_stated(self):
        a6 = common.experiment('A6')
        for exp_id, extra in (('N1', {}), ('N2', {}),
                              ('F4', {'train_config': 'rtdetr_vs_yolo26/configs/rtdetr_r50_stride4.json',
                                      'init_remap': 'stride4'}),
                              ('NF4', {'train_config': 'rtdetr_vs_yolo26/configs/rtdetr_r50_stride4.json',
                                       'init_remap': 'stride4'})):
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertNotIn(exp_id, common.matrix()['experiments'])
                self.assertEqual(e['base'], 'A6')
                self.assertEqual({**{k: v for k, v in a6.items() if k not in DESCRIPTIVE}, **extra},
                                 {k: v for k, v in e.items() if k not in DESCRIPTIVE})
                self.assertTrue(common.repo_path(e['native_config']).is_file())

    def test_f4_train_config_keeps_effective_batch_6(self):
        import json
        a6 = json.loads((CONFIGS / 'rtdetr_r50.json').read_text())
        f4 = json.loads((CONFIGS / 'rtdetr_r50_stride4.json').read_text())
        self.assertEqual((f4.pop('batch_size'), f4['effective_batch_size']), (3, 6))
        a6.pop('batch_size')
        self.assertEqual(a6, f4)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'needs torch')
class Stride4RemapTests(unittest.TestCase):
    def setUp(self):
        import torch
        import stride4_init
        self.torch, self.s4 = torch, stride4_init

    def test_per_level_modules_move_up_one_level(self):
        torch = self.torch
        state = {'encoder.input_proj.0.0.weight': torch.zeros(1), 'encoder.input_proj.2.1.bias': torch.ones(1),
                 'encoder.downsample_convs.1.conv.weight': torch.zeros(2), 'encoder.pan_blocks.0.conv1.conv.weight': torch.zeros(3),
                 'encoder.lateral_convs.1.conv.weight': torch.zeros(4), 'encoder.fpn_blocks.0.cv.weight': torch.zeros(5),
                 'encoder.encoder.0.layers.0.linear1.weight': torch.zeros(6), 'decoder.input_proj.2.conv.weight': torch.zeros(7),
                 'backbone.conv1.weight': torch.zeros(8)}
        self.assertEqual(sorted(self.s4.remap(state)), sorted([
            'encoder.input_proj.1.0.weight', 'encoder.input_proj.3.1.bias', 'encoder.downsample_convs.2.conv.weight',
            'encoder.pan_blocks.1.conv1.conv.weight', 'encoder.lateral_convs.1.conv.weight', 'encoder.fpn_blocks.0.cv.weight',
            'encoder.encoder.0.layers.0.linear1.weight', 'decoder.input_proj.3.conv.weight', 'backbone.conv1.weight']))

    def test_attention_rows_get_a_copy_of_stride8_in_front(self):
        torch = self.torch
        heads, levels, points = 8, 3, 4
        old = torch.arange(heads * levels * points * 2 * 5, dtype=torch.float32).reshape(-1, 5)
        key = 'decoder.decoder.layers.0.cross_attn.sampling_offsets.weight'
        new = self.s4.remap({key: old})[key]
        self.assertEqual(tuple(new.shape), (heads * 4 * points * 2, 5))
        o, n = old.reshape(heads, levels, -1, 5), new.reshape(heads, 4, -1, 5)
        self.assertTrue(torch.equal(n[:, 1:], o))
        self.assertTrue(torch.equal(n[:, 0], o[:, 0]))
        bias = torch.arange(heads * levels * points, dtype=torch.float32)
        bkey = 'decoder.decoder.layers.5.cross_attn.attention_weights.bias'
        nb = self.s4.remap({bkey: bias})[bkey].reshape(heads, 4, points)
        self.assertTrue(torch.equal(nb[:, 1:], bias.reshape(heads, levels, points)))

    def test_fresh_keys_are_only_the_new_level(self):
        fresh = self.s4.is_fresh
        for key in ('encoder.input_proj.0.0.weight', 'encoder.downsample_convs.0.conv.weight', 'encoder.pan_blocks.0.cv1.conv.weight',
                    'encoder.lateral_convs.2.conv.weight', 'encoder.fpn_blocks.2.conv1.conv.weight', 'decoder.input_proj.0.conv.weight'):
            self.assertTrue(fresh(key), key)
        for key in ('encoder.input_proj.1.0.weight', 'encoder.lateral_convs.0.conv.weight', 'encoder.pan_blocks.1.cv1.conv.weight',
                    'decoder.input_proj.3.conv.weight', 'decoder.decoder.layers.0.cross_attn.sampling_offsets.weight',
                    'decoder.enc_score_head.weight'):
            self.assertFalse(fresh(key), key)


@unittest.skipUnless(real_nwd_module(), 'needs torch and the server rtdetr_pytorch environment')
class NWDTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch, self.m = torch, real_nwd_module()

    def test_nwd_matches_formula(self):
        torch = self.torch
        a = torch.tensor([[0.5, 0.5, 10 / 1280, 10 / 1280]])
        b = torch.tensor([[0.5 + 3 / 1280, 0.5 - 4 / 1280, 12 / 1280, 10 / 1280]])  # 5 px off, 2 px wider
        expected = math.exp(-math.sqrt(25 + 4 / 4) / 12.8)
        self.assertAlmostEqual(self.m.nwd(a, b).item(), expected, places=5)
        self.assertAlmostEqual(self.m.nwd(a, a).item(), 1.0, places=4)
        far = torch.tensor([[0.9, 0.9, 10 / 1280, 10 / 1280]])
        self.assertLess(self.m.nwd(a, far).item(), 1e-6)

    def test_loss_and_matcher(self):
        torch = self.torch
        matcher = self.m.NWDHungarianMatcher({'cost_class': 1, 'cost_bbox': 0, 'cost_giou': 0, 'cost_nwd': 1},
                                             use_focal_loss=True)
        crit = self.m.NWDSetCriterion(matcher, {'loss_bbox': 5, 'loss_giou': 2, 'loss_nwd': 2}, ['boxes'], num_classes=3)
        # two disjoint candidates for a 10 px target: IoU is 0 for both and the class cost is equal, NWD prefers the nearer one
        pred = torch.tensor([[[0.5 + 30 / 1280, 0.5, 10 / 1280, 10 / 1280], [0.5 + 12 / 1280, 0.5, 10 / 1280, 10 / 1280]]])
        outputs = {'pred_logits': torch.zeros(1, 2, 3), 'pred_boxes': pred}
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[0.5, 0.5, 10 / 1280, 10 / 1280]])}]
        (src, tgt), = matcher(outputs, targets)
        self.assertEqual((src.tolist(), tgt.tolist()), ([1], [0]))
        losses = crit.get_loss('boxes', outputs, targets, [(src, tgt)], 1.0)
        self.assertEqual(set(losses), {'loss_bbox', 'loss_giou', 'loss_nwd'})
        self.assertAlmostEqual(losses['loss_nwd'].item(), 1 - math.exp(-12 / 12.8), places=4)


if __name__ == '__main__':
    unittest.main()
