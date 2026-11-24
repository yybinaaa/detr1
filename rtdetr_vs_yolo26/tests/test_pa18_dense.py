import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa18_dense import DenseSupervision, anchor_grid, assign_atss, select_round_robin


class ProbeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 2)
        self.calls = []

    def forward(self, content, ref, memory, shapes, starts, *heads, attn_mask):
        self.calls.append(ref.detach().sigmoid())
        self.asserted_mask = attn_mask
        content = content + memory.mean(1, keepdim=True)
        return (torch.stack([(ref + content).sigmoid()] * 3),
                torch.stack([self.proj(content)] * 3))


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat_strides = [8, 16, 32]
        self.hidden_dim = 4
        self.num_classes = 2
        self.decoder = ProbeDecoder()
        self.dec_bbox_head = self.dec_score_head = self.query_pos_head = None


class FixedTargetCriterion:
    weight_dict = {"loss_vfl": 1., "loss_bbox": 5., "loss_giou": 2.}

    def __init__(self):
        self.records = []

    def get_loss(self, key, out, targets, indices, count):
        query, gt = indices[0]
        self.records.append((key, query, gt, count))
        if key == "vfl":
            logits = out["pred_logits"][0, query, targets[0]["labels"][gt]]
            return {"loss_vfl": -logits.sum() / count}
        gap = out["pred_boxes"][0, query] - targets[0]["boxes"][gt]
        return {"loss_bbox": gap.abs().sum() / count, "loss_giou": gap.square().sum() / count}


class DenseTests(unittest.TestCase):
    def setUp(self):
        self.dec = Detector()
        self.feats = [torch.randn(2, 4, n, n, requires_grad=True) for n in (8, 4, 2)]
        self.cache = {"feats": self.feats, "memory": torch.cat([f.flatten(2) for f in self.feats], 2).transpose(1, 2),
                      "shapes": [(8, 8), (4, 4), (2, 2)], "starts": [0, 64, 80]}
        self.hits = torch.tensor([[.4375, .4375, .5, .5]])
        self.empty = {"labels": torch.empty(0, dtype=torch.long), "boxes": torch.empty(0, 4)}
        self.targets = [{"labels": torch.tensor([1]), "boxes": self.hits}, self.empty]

    def module(self, cap):
        return DenseSupervision(self.dec, {"custom_queries": cap, "weight": .5, "custom_weight": .5})

    def test_assignment_uses_centers_conflict_iou_and_deterministic_tie(self):
        anchors, sizes, wh = anchor_grid(self.feats, self.dec.feat_strides)
        self.assertEqual(sizes, [64, 16, 4])
        self.assertEqual(wh, (64, 64))
        torch.testing.assert_close(anchors[0], torch.tensor([.0625, .0625, .5, .5]))
        gt = torch.cat((self.hits * torch.tensor([1., 1., .9, .9]), self.hits, self.hits))
        owners, conflicts = assign_atss(anchors, sizes, gt, wh)
        self.assertGreater(int(conflicts), 0)
        self.assertEqual(owners[3 * 8 + 3].item(), 1)  # exact IoU 1; tie with GT index 2
        self.assertFalse((owners == 2).any())
        tiny, conflicts = assign_atss(anchors, sizes, torch.tensor([[.005, .005, .01, .01]]), wh)
        self.assertEqual(int(conflicts), 0)
        self.assertTrue((tiny == -1).all())

    def test_round_robin_uses_distinct_anchors_and_enforces_both_caps(self):
        owners = torch.tensor([-1, 2, 0, 0, 0, 1, 1, 2, 2])
        self.assertEqual(select_round_robin(owners, 5).tolist(), [2, 5, 1, 3, 6])
        many = torch.arange(160) % 8
        for cap in (32, 64):
            got = select_round_robin(many, cap)
            self.assertEqual(len(got.unique()), cap)
            self.assertEqual(many[got].bincount().tolist(), [cap // 8] * 8)

    def test_c2_anchor_refs_known_targets_per_layer_and_gradients(self):
        aux = self.module(64)
        payload = aux(self.dec, self.cache, {}, self.targets)
        owners = payload["owners"][0]
        ids = select_round_robin(owners, 64)
        self.assertGreater(len(ids), 0)
        self.assertEqual(len(self.dec.decoder.calls), 1)  # empty second image has no padded queries
        torch.testing.assert_close(self.dec.decoder.calls[0][0], payload["anchors"][ids])
        self.assertIsNone(self.dec.decoder.asserted_mask)
        criterion = FixedTargetCriterion()
        losses = aux.losses(criterion, payload, self.targets)
        self.assertEqual(len(losses), 12)  # ATSS and 3 components on each of 3 decoder layers
        for _, query, gt, denom in criterion.records:
            torch.testing.assert_close(query, torch.arange(len(ids)))
            torch.testing.assert_close(gt, owners[ids])
            self.assertEqual(denom, len(ids))
        self.assertEqual(payload["stats"]["custom_queries"].item(), len(ids))
        self.assertEqual(sum(v.item() for k, v in payload["stats"].items() if k.startswith("atss_s")),
                         int((owners >= 0).sum()))
        sum(losses.values()).backward()
        for param in (aux.classifier.weight, aux.box.weight, aux.center.weight, aux.project.weight,
                      self.dec.decoder.proj.weight, self.feats[0]):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_c1_and_all_background_losses(self):
        aux = self.module(0)
        self.assertFalse(hasattr(aux, "project"))
        zero_anchor_gt = {"boxes": torch.tensor([[.005, .005, .01, .01]]), "labels": torch.tensor([0])}
        targets = [self.empty, zero_anchor_gt]
        payload = aux(self.dec, self.cache, {}, targets)
        losses = aux.losses(None, payload, targets)
        self.assertFalse(self.dec.decoder.calls)
        self.assertEqual(payload["stats"]["zero_positive_gt"].item(), 1)
        self.assertEqual(losses["loss_atss_giou"].item(), 0)
        self.assertEqual(losses["loss_atss_center"].item(), 0)
        self.assertGreater(losses["loss_atss_cls"].item(), 0)
        sum(losses.values()).backward()
        self.assertTrue(torch.isfinite(aux.classifier.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
