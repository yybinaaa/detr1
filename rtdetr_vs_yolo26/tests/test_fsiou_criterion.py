"""L1 = A6 with FSIoU instead of GIoU: the loss matches its formula, and nothing else differs from A6."""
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
L1_NATIVE = HERE / 'configs/rtdetr_native_fsiou.yml'


def real_fsiou_module():
    """fsiou_criterion from the real rtdetr_pytorch package (DETR environment only)."""
    if importlib.util.find_spec('torch') is None:
        return None
    sys.path.insert(0, str(common.REPO / 'rtdetr_pytorch'))
    try:
        import fsiou_criterion
    except Exception:  # torchvision other than the server's 0.15 cannot import rtdetr_pytorch's data package
        return None
    return fsiou_criterion


class L1DefinitionTests(unittest.TestCase):
    def test_native_config_differs_from_a6_only_in_the_box_loss(self):
        a6, l1 = yaml.safe_load(A6_NATIVE.read_text()), yaml.safe_load(L1_NATIVE.read_text())
        self.assertEqual((a6.pop('criterion'), l1.pop('criterion')), ('SetCriterion', 'FSIoUSetCriterion'))
        a6_loss, l1_loss = a6.pop('SetCriterion'), l1.pop('FSIoUSetCriterion')
        self.assertEqual(a6, l1)
        self.assertEqual(l1_loss['matcher'], a6_loss['matcher'])
        self.assertEqual(l1_loss['losses'], a6_loss['losses'])
        self.assertEqual(l1_loss['weight_dict'], {'loss_vfl': 1, 'loss_bbox': 5, 'loss_fsiou': 2})
        self.assertEqual((l1_loss['alpha'], l1_loss['gamma']), (a6_loss['alpha'], a6_loss['gamma']))
        self.assertEqual((l1_loss['focaler_d'], l1_loss['focaler_u'], l1_loss['shape_scale']), (0.0, 0.95, 0.0))

    def test_l1_is_a6_with_only_the_native_config_changed(self):
        a6, l1 = common.experiment('A6'), common.experiment('L1')
        self.assertNotIn('L1', common.matrix()['experiments'])  # the frozen selection matrix is untouched
        self.assertEqual(l1['base'], 'A6')
        descriptive = {'id', 'title', 'role', 'base', 'change', 'native_config'}
        self.assertEqual({k: v for k, v in a6.items() if k not in descriptive},
                         {k: v for k, v in l1.items() if k not in descriptive})
        self.assertEqual(common.repo_path(l1['native_config']), L1_NATIVE)


@unittest.skipUnless(real_fsiou_module(), 'needs torch and the server rtdetr_pytorch environment')
class FSIoULossTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch, self.mod = torch, real_fsiou_module()

    def test_perfect_box_has_zero_loss(self):
        box = self.torch.tensor([[0.5, 0.5, 0.2, 0.1]])
        self.assertAlmostEqual(self.mod.fsiou_loss(box, box).item(), 0.0, places=5)

    def test_loss_matches_formula(self):
        src = self.torch.tensor([[0.52, 0.5, 0.2, 0.2]])
        tgt = self.torch.tensor([[0.5, 0.5, 0.2, 0.25]])
        # overlap 0.18 x 0.2; union 0.04 + 0.05 - 0.036; enclosing box 0.22 x 0.25
        iou = 0.036 / (0.09 - 0.036)
        distance = 0.02 ** 2 / (0.22 ** 2 + 0.25 ** 2)            # scale 0 -> ww = hh = 1
        shape = (1 - math.exp(-0.05 / 0.25)) ** 4               # widths equal; heights differ by 0.05
        expected = 1 - iou / 0.95 + distance + 0.5 * shape
        self.assertAlmostEqual(self.mod.fsiou_loss(src, tgt).item(), expected, places=5)

    def test_box_losses_replace_giou_only(self):
        torch = self.torch
        crit = self.mod.FSIoUSetCriterion(matcher=None, weight_dict={}, losses=['boxes'], num_classes=3)
        outputs = {'pred_logits': torch.zeros(1, 2, 3), 'pred_boxes': torch.full((1, 2, 4), 0.25)}
        targets = [{'labels': torch.tensor([0]), 'boxes': torch.tensor([[0.25, 0.25, 0.25, 0.25]])}]
        indices = [(torch.tensor([1]), torch.tensor([0]))]
        boxes = crit.get_loss('boxes', outputs, targets, indices, 1.0)
        self.assertEqual(set(boxes), {'loss_bbox', 'loss_fsiou'})
        self.assertAlmostEqual(boxes['loss_bbox'].item(), 0.0, places=6)
        self.assertAlmostEqual(boxes['loss_fsiou'].item(), 0.0, places=5)


if __name__ == '__main__':
    unittest.main()
