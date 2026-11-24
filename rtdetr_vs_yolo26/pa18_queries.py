"""Training-only MS, Group and hybrid query supervision for the KDG18 decoder."""
from copy import deepcopy

import torch
from torch import nn

from distill import gather_rows, pairwise_iou


def _prediction(logits, boxes):
    return {"pred_logits": logits.float(), "pred_boxes": boxes.float()}


def _fresh_heads(score, box):
    """Independent classification rankings, native 1% prior and zero initial box residual."""
    score, box = deepcopy(score), deepcopy(box)
    score.reset_parameters()
    nn.init.constant_(score.bias, -4.59511985013459)
    for layer in box.layers:
        layer.reset_parameters()
    nn.init.zeros_(box.layers[-1].weight)
    nn.init.zeros_(box.layers[-1].bias)
    return score, box


@torch.no_grad()
def ms_assignment(logits, boxes, target, main, topk, threshold):
    """Lock the one-to-one owner, then resolve extra proposals by score, GT and query index."""
    labels, gt = target["labels"], target["boxes"]
    n, m = logits.shape[0], len(labels)
    if not m:
        empty = torch.empty(0, dtype=torch.long, device=logits.device)
        return (empty, empty), {"top": empty, "passed": empty, "assigned": empty,
                                "conflicts": empty.sum()}
    scores = 0.3 * logits.float().sigmoid()[:, labels] + 0.7 * pairwise_iou(boxes.float(), gt.float())
    # Stable descending sort preserves the lower original query index on a tie.
    top = scores.argsort(dim=0, descending=True, stable=True)[:min(topk, n)]
    chosen = torch.zeros_like(scores, dtype=torch.bool)
    chosen.scatter_(0, top, True)
    passed = chosen & (scores >= threshold)
    best_score, owner = scores.masked_fill(~passed, -torch.inf).max(dim=1)
    owner = owner.masked_fill(~torch.isfinite(best_score), -1)
    q, g = (idx.to(logits.device) for idx in main)
    owner[q] = g
    src = (owner >= 0).nonzero().flatten()
    final = owner[src]
    conflicts = passed.clone()
    conflicts[q, g] = True
    return (src, final), {"top": chosen.sum(0), "passed": passed.sum(0),
                          "assigned": torch.bincount(final, minlength=m),
                          "conflicts": (conflicts.sum(1) > 1).sum()}


def _weighted_losses(criterion, predictions, targets, indices, normalizer, factor):
    result = {}
    for loss in criterion.losses:
        for key, value in criterion.get_loss(loss, predictions, targets, indices, max(1, normalizer)).items():
            if key in criterion.weight_dict:
                result[key] = value * (criterion.weight_dict[key] * factor)
    return result


def _accumulate(losses, new, name):
    for key, value in new.items():
        key = f"{key}_pa18_{name}"
        losses[key] = losses.get(key, 0) + value


def _repeat_targets(targets, repeats):
    return [{"labels": target["labels"].repeat(repeats),
             "boxes": target["boxes"].repeat(repeats, 1)} for target in targets]


def _size_masks(target):
    # Targets are normalized on the 1280 input. Use the project's COCO small/medium/large limits.
    area = target["boxes"][:, 2:].float().prod(-1) * 1280 ** 2
    return {"small": area < 32 ** 2, "medium": (area >= 32 ** 2) & (area < 96 ** 2),
            "large": area >= 96 ** 2}


def _add_stat(stats, key, value):
    stats[key] = stats.get(key, 0) + value


class QuerySupervision(nn.Module):
    def __init__(self, dec, spec):
        super().__init__()
        self.spec = dict(spec)
        self.method = spec["method"]
        if self.method == "ms":
            pairs = [_fresh_heads(score, box) for score, box in zip(dec.dec_score_head, dec.dec_bbox_head)]
        elif self.method == "group":
            pairs = [_fresh_heads(dec.enc_score_head, dec.enc_bbox_head) for _ in range(spec["groups"] - 1)]
        elif self.method == "hybrid":
            pairs = []
        else:
            raise ValueError(f"Unknown PA18 query supervision: {self.method}")
        self.scores = nn.ModuleList(score for score, _ in pairs)
        self.boxes = nn.ModuleList(box for _, box in pairs)

    def forward(self, dec, cache, outputs, targets):
        if self.method == "ms":
            return self._ms_forward(dec, cache, outputs)
        payload = {"pools": [], "stats": {}}
        if self.method == "group" and self.spec["groups"] == 1:
            return payload
        memory, logits = cache["memory_out"], cache["enc_logits"]
        anchors, valid = dec._generate_anchors(cache["shapes"], device=memory.device)
        valid = valid.squeeze(-1).expand_as(logits[..., 0])
        # Same operation and tie ordering as RTDETRTransformer._get_decoder_input.
        main = logits.amax(-1).topk(dec.num_queries, dim=1).indices
        if self.method == "group":
            self._groups_forward(dec, cache, anchors, valid, main, payload)
        else:
            self._hybrid_forward(dec, cache, anchors, valid, main, targets, payload)
        return payload

    def _ms_forward(self, dec, cache, outputs):
        primary = [*outputs["aux_outputs"][:-1], outputs]  # encoder is the last auxiliary entry
        if len(cache["layers"]) != len(self.scores) or len(primary) != len(self.scores):
            raise ValueError("MS-DETR needs ordinary query states and primary predictions for every decoder layer")
        aux = []
        for (state, ref), score, box in zip(cache["layers"], self.scores, self.boxes):
            state = state[:, -dec.num_queries:]
            ref = ref[:, -dec.num_queries:].float().clamp(0, 1)
            ref_unact = torch.log(ref.clamp_min(1e-5) / (1 - ref).clamp_min(1e-5))
            aux.append(_prediction(score(state), (box(state) + ref_unact).sigmoid()))
        return {"aux": aux, "primary": [_prediction(p["pred_logits"], p["pred_boxes"]) for p in primary],
                "stats": {}}

    def _decode(self, dec, cache, index, ref, batch=None):
        # Each pool has its own attention call, so neither main/DN nor other groups can be attended.
        content, memory = cache["memory_out"], cache["memory"]
        if batch is not None:
            content, memory = content[batch], memory[batch]
        boxes, logits = dec.decoder(gather_rows(content, index).detach(), ref.detach(), memory,
                                    cache["shapes"], cache["starts"], dec.dec_bbox_head,
                                    dec.dec_score_head, dec.query_pos_head, attn_mask=None)
        return [_prediction(logit, box) for logit, box in zip(logits, boxes)]

    def _groups_forward(self, dec, cache, anchors, valid, main, payload):
        if valid.shape[1] < dec.num_queries or (valid.sum(1) < dec.num_queries).any():
            raise ValueError("Group DETR needs at least Q valid encoder positions for each group")
        used = torch.zeros_like(valid).scatter_(1, main, True)
        previous = [used]
        for g, (score_head, box_head) in enumerate(zip(self.scores, self.boxes), start=1):
            logits = score_head(cache["memory_out"])
            rank = logits.amax(-1).masked_fill(~valid, -torch.inf)
            index = rank.topk(dec.num_queries, dim=1).indices
            # This native box MLP acts independently on each location; only Top-Q rows are supervised.
            selected = gather_rows(cache["memory_out"], index)
            ref = box_head(selected) + gather_rows(anchors.expand(len(selected), -1, -1), index)
            pred = self._decode(dec, cache, index, ref)
            pred.append(_prediction(gather_rows(logits, index), ref.sigmoid()))
            payload["pools"].append((f"g{g}", None, pred))
            for earlier, mask in enumerate(previous):
                payload["stats"][f"g{earlier}_g{g}_shared_positions"] = mask.gather(1, index).sum()
            previous.append(torch.zeros_like(valid).scatter_(1, index, True))
        payload["stats"]["positions_per_group"] = main.numel()

    def _hybrid_forward(self, dec, cache, anchors, valid, main, targets, payload):
        width = self.spec["extra_queries"]
        allowed = valid.clone().scatter_(1, main, False)
        counts = allowed.sum(1).clamp(max=width)
        rank = cache["enc_logits"].amax(-1).masked_fill(~allowed, -torch.inf)
        ordered = rank.topk(min(width, rank.shape[1]), dim=1).indices
        refs = cache["enc_box"] + anchors
        copies = counts.new_tensor([len(t["labels"]) * self.spec["repeats"] for t in targets])
        payload["stats"].update(valid_queries=counts.sum(), gt_copies=copies.sum(),
                                unassigned_copies=(copies - counts).clamp_min(0).sum(),
                                capacity_limited_images=(counts < copies).sum(), images=len(targets))
        # Preserve the joint per-image distribution without storing thousands of image-level GPU tensors.
        for capacity, needed in torch.stack([counts, copies], dim=-1).tolist():
            _add_stat(payload["stats"], f"hybrid_images_t{capacity}_copies{needed}", 1)
        # Batch together images with the same valid T. Padding never enters attention or classification.
        widths = counts.unique().tolist()
        for size in widths:
            if not size:
                continue
            if len(widths) == 1:
                index = ordered[:, :size]
                ref = gather_rows(refs, index)
                payload["pools"].append(("hybrid", None, self._decode(dec, cache, index, ref)))
            else:
                batch = (counts == size).nonzero().flatten()
                index = ordered[batch, :size]
                ref = gather_rows(refs[batch], index)
                payload["pools"].append(("hybrid", batch.tolist(), self._decode(dec, cache, index, ref, batch)))

    def losses(self, criterion, payload, targets):
        losses, stats = {}, payload["stats"]
        if self.method == "ms":
            for layer, (aux, primary) in enumerate(zip(payload["aux"], payload["primary"])):
                locked = criterion.matcher(primary, targets)
                indices = []
                for b, gt in enumerate(targets):
                    pair, info = ms_assignment(aux["pred_logits"][b], aux["pred_boxes"][b], gt, locked[b],
                                               self.spec["topk"], self.spec["threshold"])
                    indices.append(pair)
                    for size, mask in _size_masks(gt).items():
                        _add_stat(stats, f"ms_l{layer}_{size}_gt", mask.sum())
                        for stage in ("top", "passed", "assigned"):
                            _add_stat(stats, f"ms_l{layer}_{size}_{stage}", info[stage][mask].sum())
                    _add_stat(stats, f"ms_l{layer}_gt", len(gt["labels"]))
                    _add_stat(stats, f"ms_l{layer}_queries", aux["pred_boxes"].shape[1])
                    _add_stat(stats, f"ms_l{layer}_no_positive", (info["assigned"] == 0).sum())
                    _add_stat(stats, f"ms_l{layer}_conflicts", info["conflicts"])
                npos = sum(len(q) for q, _ in indices)
                new = _weighted_losses(criterion, aux, targets, indices, npos, self.spec["weight"])
                _accumulate(losses, new, f"ms_l{layer}")
            return losses

        if self.method == "hybrid":
            targets = _repeat_targets(targets, self.spec["repeats"])
            factor = self.spec["weight"]
        else:
            factor = 1 / self.spec["groups"]
        # Use one denominator across all valid-width buckets, including unmatched GT copies.
        denominator = sum(len(t["labels"]) for t in targets)
        for name, batch, layers in payload["pools"]:
            selected = targets if batch is None else [targets[b] for b in batch]
            for layer, pred in enumerate(layers):
                indices = criterion.matcher(pred, selected)
                new = _weighted_losses(criterion, pred, selected, indices, denominator, factor)
                _accumulate(losses, new, f"{name}_l{layer}")
                _add_stat(stats, f"{name}_l{layer}_positives", sum(len(q) for q, _ in indices))
        return losses
