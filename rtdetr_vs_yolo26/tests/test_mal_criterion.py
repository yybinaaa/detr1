"""C1 = A6 with DEIM's MAL instead of VFL: the loss matches its formula, and nothing else differs from A6."""
import importlib.util
import sys
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

A6_NATIVE = common.REPO / 'benchmarks/weld_only/configs/rtdetr_native.yml'
C1_NATIVE = HERE / 'configs/rtdetr_native_mal.yml'


def real_rtdetr_criterion():
    """MALSetCriterion from the real rtdetr_pytorch package (DETR environment only)."""
    if importlib.util.find_spec('torch') is None:
        return None
    sys.path.insert(0, str(common.REPO / 'rtdetr_pytorch'))
    try:
        import mal_criterion
    except Exception:  # torchvision other than the server's 0.15 cannot import rtdetr_pytorch's data package
        return None
    return mal_criterion.MALSetCriterion


class C1DefinitionTests(unittest.TestCase):
    def test_native_config_differs_from_a6_only_in_the_criterion(self):
        a6, c1 = yaml.safe_load(A6_NATIVE.read_text()), yaml.safe_load(C1_NATIVE.read_text())
        self.assertEqual((a6.pop('criterion'), c1.pop('criterion')), ('SetCriterion', 'MALSetCriterion'))
        a6_loss, c1_loss = a6.pop('SetCriterion'), c1.pop('MALSetCriterion')
        self.assertEqual(a6, c1)
        self.assertEqual(c1_loss['matcher'], a6_loss['matcher'])
        self.assertEqual(c1_loss['losses'], ['mal', 'boxes'])
        self.assertEqual(c1_loss['weight_dict'], {'loss_mal': 1, 'loss_bbox': 5, 'loss_giou': 2})
        self.assertEqual((c1_loss['gamma'], c1_loss['mal_alpha']), (1.5, None))

    def test_c1_is_a6_with_only_the_native_config_changed(self):
        a6, c1 = common.experiment('A6'), common.experiment('C1')
        self.assertNotIn('C1', common.matrix()['experiments'])  # the frozen selection matrix is untouched
        self.assertEqual(c1['base'], 'A6')
        descriptive = {'id', 'title', 'role', 'base', 'change', 'native_config'}
        self.assertEqual({k: v for k, v in a6.items() if k not in descriptive},
                         {k: v for k, v in c1.items() if k not in descriptive})
        self.assertEqual(common.repo_path(c1['native_config']), C1_NATIVE)


@unittest.skipUnless(real_rtdetr_criterion(), 'needs torch and the server rtdetr_pytorch environment')
class MALLossTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.criterion = real_rtdetr_criterion()(matcher=None, weight_dict={'loss_mal': 1}, losses=['mal'],
                                                 gamma=1.5, num_classes=3)

    def test_loss_matches_formula(self):
        torch, F = self.torch, self.torch.nn.functional
        logits = torch.tensor([[[0.5, -1.0, 0.2], [-2.0, 1.0, 0.0]]])
        pred = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]]])
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.tensor([[0.52, 0.5, 0.2, 0.2]])}]
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        loss = self.criterion.get_loss('mal', {'pred_logits': logits, 'pred_boxes': pred}, targets, indices, 1.0)
        iou = (0.18 * 0.2) / (2 * 0.04 - 0.18 * 0.2)  # boxes shifted by 0.02 along x
        target = torch.zeros(1, 2, 3)
        target[0, 0, 1] = iou ** 1.5
        weight = torch.sigmoid(logits).pow(1.5)
        weight[0, 0, 1] = 1.0  # every positive gets full weight in MAL
        expected = F.binary_cross_entropy_with_logits(logits, target, weight=weight, reduction='none')
        expected = expected.mean(1).sum() * 2 / 1.0
        self.assertAlmostEqual(loss['loss_mal'].item(), expected.item(), places=5)

    def test_other_losses_still_dispatch(self):
        torch = self.torch
        outputs = {'pred_logits': torch.zeros(1, 2, 3), 'pred_boxes': torch.full((1, 2, 4), 0.25)}
        targets = [{'labels': torch.tensor([0]), 'boxes': torch.tensor([[0.25, 0.25, 0.25, 0.25]])}]
        indices = [(torch.tensor([1]), torch.tensor([0]))]
        boxes = self.criterion.get_loss('boxes', outputs, targets, indices, 1.0)
        self.assertEqual(set(boxes), {'loss_bbox', 'loss_giou'})
        self.assertAlmostEqual(boxes['loss_bbox'].item(), 0.0, places=6)


if __name__ == '__main__':
    unittest.main()
