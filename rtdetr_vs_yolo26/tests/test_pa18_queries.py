"""Query ownership, independent groups, DN isolation and hybrid capacity on CPU tensors."""
import sys
import unittest
from pathlib import Path
try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("Query tests need PyTorch")
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa18_queries import QuerySupervision, ms_assignment


class BoxHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4)])

    def forward(self, x):
        return self.layers[0](x)


class SmallDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_queries = 2
        self.enc_score_head = nn.Linear(4, 2)
        self.enc_bbox_head = BoxHead()
        self.dec_score_head = nn.ModuleList([nn.Linear(4, 2) for _ in range(3)])
        self.dec_bbox_head = nn.ModuleList([BoxHead() for _ in range(3)])
        self.query_pos_head = nn.Identity()
        self.calls = []

    def _generate_anchors(self, shapes, device):
        return torch.zeros(1, 5, 4, device=device), torch.tensor([[[1], [1], [1], [1], [0]]], device=device).bool()

    def decoder(self, content, ref, memory, shapes, starts, box_heads, score_heads, pos_head, attn_mask):
        self.calls.append(content.detach().clone())
        assert attn_mask is None
        hidden = content + content.mean(1, keepdim=True) + memory.mean(1, keepdim=True)
        return (torch.stack([(head(hidden) + ref).sigmoid() for head in box_heads]),
                torch.stack([head(hidden) for head in score_heads]))


class SmallCriterion:
    """Expose exactly which targets, denominators and predictions reached native loss dispatch."""
    losses = ["boxes"]
    weight_dict = {"loss_bbox": 5}

    def __init__(self):
        self.calls = []

    def matcher(self, pred, targets):
        return [(torch.arange(min(pred["pred_boxes"].shape[1], len(t["boxes"]))),) * 2 for t in targets]

    def get_loss(self, loss, pred, targets, indices, denominator):
        self.calls.append((pred["pred_boxes"].shape[1], sum(len(t["labels"]) for t in targets), denominator))
        return {"loss_bbox": (pred["pred_logits"].square().sum() + pred["pred_boxes"].sum()) / denominator}


class QueriesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.dec = SmallDecoder()
        feat = torch.randn(2, 5, 4, requires_grad=True)
        # Sample 0 picks two valid main cells. Sample 1 picks one invalid cell, as native top-k can.
        scores = torch.tensor([[8, 7, 6, 5, 4], [8, 7, 6, 5, 9]], dtype=torch.float32)
        self.cache = {"memory_out": feat, "enc_logits": scores[:, :, None].expand(-1, -1, 2),
                      "memory": feat, "shapes": [[1, 5]], "starts": [0], "enc_box": torch.zeros_like(feat)}
        self.gt = [{"labels": torch.tensor([0, 1]), "boxes": torch.full((2, 4), 0.4)},
                   {"labels": torch.empty(0, dtype=torch.long), "boxes": torch.empty(0, 4)}]

    def test_ms_locks_main_ties_use_lower_indices_and_empty_has_no_positives(self):
        gt = self.gt[0]
        pred = torch.full((5, 4), 0.4)
        logits = torch.ones(5, 2)
        locked = (torch.tensor([3, 0]), torch.tensor([0, 1]))
        (q, g), stats = ms_assignment(logits, pred, gt, locked, 2, 0.4)
        self.assertEqual((q.tolist(), g.tolist()), ([0, 1, 3], [1, 0, 0]))
        self.assertEqual(stats["top"].tolist(), [2, 2])
        self.assertEqual(stats["assigned"].tolist(), [2, 1])
        self.assertEqual(stats["conflicts"].item(), 2)
        pair, stats = ms_assignment(logits, pred, gt, locked, 2, 1)
        self.assertEqual(pair[1].tolist(), [1, 0])
        self.assertEqual(stats["passed"].sum(), 0)
        pair, _ = ms_assignment(logits, pred, self.gt[1], ([], []), 2, 0)
        self.assertEqual(len(pair[0]), 0)

    def test_ms_only_ordinary_queries_and_three_decoder_layers_receive_supervision(self):
        model = QuerySupervision(self.dec, {"method": "ms", "topk": 2, "threshold": 0.3, "weight": 0.5})
        layers = [(torch.randn(2, 6, 4, requires_grad=True), torch.full((2, 6, 4), 0.4)) for _ in range(3)]
        primary = {"pred_boxes": torch.full((2, 2, 4), 0.4), "pred_logits": torch.ones(2, 2, 2)}
        outputs = {**primary, "aux_outputs": [primary, primary, {"encoder": True}]}
        payload = model(self.dec, {"layers": layers}, outputs, self.gt)
        losses = model.losses(SmallCriterion(), payload, self.gt)
        self.assertEqual(len(losses), 3)
        sum(losses.values()).backward()
        for hidden, _ in layers:
            self.assertEqual(hidden.grad[:, :4].abs().sum(), 0)
            self.assertGreater(hidden.grad[:, 4:].abs().sum(), 0)

    def test_group_heads_independent_encoder_and_three_layers_use_group_weight(self):
        model = QuerySupervision(self.dec, {"method": "group", "groups": 3})
        self.assertFalse(torch.equal(model.scores[0].weight, model.scores[1].weight))
        payload = model(self.dec, self.cache, {}, self.gt)
        self.assertEqual([x.shape[1] for x in self.dec.calls], [2, 2])
        losses = model.losses(SmallCriterion(), payload, self.gt)
        expected = [(p["pred_logits"].square().sum() + p["pred_boxes"].sum()) * 5 / 2 / 3
                    for _, _, layers in payload["pools"] for p in layers]
        self.assertEqual(len(expected), 8)
        torch.testing.assert_close(sum(losses.values()), sum(expected))
        sum(losses.values()).backward()
        self.assertTrue(all(head.weight.grad.abs().sum() > 0 for head in model.scores))
        self.assertTrue(all(head.weight.grad.abs().sum() > 0 for head in self.dec.dec_score_head))
        single = QuerySupervision(self.dec, {"method": "group", "groups": 1})
        self.assertFalse(single.losses(SmallCriterion(), single(self.dec, {}, {}, self.gt), self.gt))

    def test_hybrid_excludes_main_and_invalid_cells_and_repeats_gt_once_per_layer(self):
        model = QuerySupervision(self.dec, {"method": "hybrid", "extra_queries": 4, "repeats": 3, "weight": 0.5})
        payload = model(self.dec, self.cache, {}, self.gt)
        all_mem = self.cache["memory_out"].detach()
        torch.testing.assert_close(self.dec.calls[0], all_mem[0:1, [2, 3]])
        torch.testing.assert_close(self.dec.calls[1], all_mem[1:2, [1, 2, 3]])
        self.assertEqual(payload["stats"]["unassigned_copies"], 4)
        self.assertEqual(payload["stats"]["capacity_limited_images"], 1)
        crit = SmallCriterion()
        losses = model.losses(crit, payload, self.gt)
        self.assertEqual(crit.calls, [(2, 6, 6)] * 3 + [(3, 0, 6)] * 3)
        self.assertEqual(len(losses), 3)
        sum(losses.values()).backward()
        self.assertGreater(self.cache["memory"].grad.abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
