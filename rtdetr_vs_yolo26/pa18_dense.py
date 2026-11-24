"""Training-only ATSS targets and positive-coordinate decoder queries for PA18-C1/2/3."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from distill import box_cxcywh_to_xyxy, paired_giou, pairwise_iou


def anchor_grid(features, strides):
    """One square of side 4 * stride at each feature-cell center, normalized to the canvas."""
    height = features[0].shape[-2] * strides[0]
    width = features[0].shape[-1] * strides[0]
    grids = []
    for feature, stride in zip(features, strides):
        h, w = feature.shape[-2:]
        if h * stride != height or w * stride != width:
            raise ValueError("PA18 dense supervision needs three aligned feature levels")
        device = feature.device
        y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                              torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
        grids.append(torch.stack(((x + 0.5) * stride / width, (y + 0.5) * stride / height,
                                  torch.full_like(x, 4 * stride / width),
                                  torch.full_like(y, 4 * stride / height)), -1).reshape(-1, 4))
    return torch.cat(grids), [len(grid) for grid in grids], (width, height)


@torch.no_grad()
def assign_atss(anchors, level_sizes, gt, canvas_wh):
    """Closest nine per level, sample mean + std IoU, center inside; ties prefer lower GT ID."""
    if not len(gt):
        owners = torch.full((len(anchors),), -1, dtype=torch.long, device=anchors.device)
        return owners, owners.new_zeros(())
    gt = gt.float()
    centers = anchors[:, :2]
    scale = anchors.new_tensor(canvas_wh)
    distance = ((centers[:, None] - gt[None, :, :2]) * scale).square().sum(-1)
    candidates = []
    offset = 0
    for count in level_sizes:
        nearest = distance[offset:offset + count].argsort(dim=0, stable=True)[:9]
        candidates.append(nearest + offset)
        offset += count
    candidates = torch.cat(candidates)
    overlaps = pairwise_iou(anchors, gt)
    scores = overlaps.gather(0, candidates)
    std = scores.std(dim=0, unbiased=scores.shape[0] > 1)
    threshold = scores.mean(0) + std
    corners = box_cxcywh_to_xyxy(gt)
    locations = centers[candidates]
    inside = ((locations > corners[:, :2]) & (locations < corners[:, 2:])).all(-1)
    accepted = inside & (scores >= threshold)
    overlaps.fill_(-1).scatter_(0, candidates, scores.masked_fill(~accepted, -1))
    conflicts = ((overlaps >= 0).sum(1) > 1).sum()
    best, owners = overlaps.max(1)
    return owners.masked_fill(best < 0, -1), conflicts


def select_round_robin(owners, limit):
    """First positive anchor per represented GT, then each GT's second anchor, etc."""
    anchors = torch.where(owners >= 0)[0]
    if len(anchors) == 0 or limit == 0:
        return anchors[:0]
    grouped = anchors[owners[anchors].argsort(stable=True)]
    positions = torch.arange(len(grouped), device=owners.device)
    starts = torch.ones_like(positions, dtype=torch.bool)
    starts[1:] = owners[grouped[1:]] != owners[grouped[:-1]]
    ordinal = positions - torch.where(starts, positions, 0).cummax(0).values
    return grouped[ordinal.argsort(stable=True)[:limit]]


def _centerness(centers, boxes):
    corners = box_cxcywh_to_xyxy(boxes)
    left_top, right_bottom = centers - corners[:, :2], corners[:, 2:] - centers
    ratios = torch.minimum(left_top, right_bottom) / torch.maximum(left_top, right_bottom).clamp_min(1e-8)
    return ratios.clamp(0, 1).prod(-1).sqrt()


class DenseSupervision(nn.Module):
    def __init__(self, dec, spec):
        super().__init__()
        self.strides = tuple(dec.feat_strides)
        if self.strides != (8, 16, 32):
            raise ValueError("PA18 ATSS expects strides 8, 16, 32")
        self.limit = spec["custom_queries"]
        self.weight = spec["weight"]
        self.custom_weight = spec["custom_weight"]
        if self.limit not in (0, 32, 64):
            raise ValueError("PA18 custom query cap must be 0, 32 or 64")
        # Shared pointwise heads on the already fused multi-scale feature maps.
        self.classifier = nn.Conv2d(dec.hidden_dim, dec.num_classes, 1)
        self.box = nn.Conv2d(dec.hidden_dim, 4, 1)
        self.center = nn.Conv2d(dec.hidden_dim, 1, 1)
        nn.init.constant_(self.classifier.bias, math.log(0.01 / 0.99))
        nn.init.zeros_(self.box.weight)
        nn.init.zeros_(self.box.bias)
        if self.limit:
            self.project = nn.Linear(dec.hidden_dim, dec.hidden_dim)

    def forward(self, dec, cache, outputs, targets):
        feats = cache["feats"]
        if len(feats) != len(self.strides) or len(targets) != feats[0].shape[0]:
            raise ValueError("Inconsistent PA18 feature or training target batch")
        anchors, sizes, canvas = anchor_grid(feats, self.strides)
        assignments = [assign_atss(anchors, sizes, t["boxes"], canvas) for t in targets]
        owners = torch.stack([row for row, _ in assignments])

        def predict(head):
            return torch.cat([head(f).flatten(2).transpose(1, 2) for f in feats], 1)

        custom = []
        if self.limit:
            features = torch.cat([f.flatten(2).transpose(1, 2) for f in feats], 1)
            for i, image_owners in enumerate(owners):
                keep = select_round_robin(image_owners, self.limit)
                if len(keep) == 0:
                    continue
                # Running only real queries per image excludes padding from attention and loss.
                content = self.project(features[i:i + 1, keep])
                refs = torch.logit(anchors[keep].unsqueeze(0), eps=1e-5)
                boxes, logits = dec.decoder(content, refs, cache["memory"][i:i + 1], cache["shapes"],
                                            cache["starts"], dec.dec_bbox_head, dec.dec_score_head,
                                            dec.query_pos_head, attn_mask=None)
                custom.append((i, image_owners[keep], boxes, logits))
        stats = self._counts(owners, sizes, canvas, targets)
        stats["conflicting_anchors"] = torch.stack([conflicts for _, conflicts in assignments]).sum()
        stats["custom_queries"] = owners.new_tensor(sum(len(row[1]) for row in custom))
        return {"anchors": anchors, "owners": owners, "classes": predict(self.classifier),
                "deltas": predict(self.box), "centers": predict(self.center).squeeze(-1),
                "custom": custom, "stats": stats}

    @torch.no_grad()
    def _counts(self, owners, sizes, canvas, targets):
        # GT area on the actual, augmented training canvas.
        levels = torch.arange(len(sizes), device=owners.device).repeat_interleave(owners.new_tensor(sizes))
        histogram = owners.new_zeros(9)
        empty_gt = owners.new_zeros(())
        conflict_free_positive = owners >= 0
        for i, target in enumerate(targets):
            boxes = target["boxes"].float()
            gt_id = owners[i, conflict_free_positive[i]]
            empty_gt += (torch.bincount(gt_id, minlength=len(boxes)) == 0).sum()
            area = boxes[gt_id, 2:].prod(1) * (canvas[0] * canvas[1])
            area_bin = (area >= 32 ** 2).long() + (area >= 96 ** 2).long()
            histogram += torch.bincount(levels[conflict_free_positive[i]] * 3 + area_bin, minlength=9)
        stats = {"zero_positive_gt": empty_gt, "gt_count": owners.new_tensor(sum(len(t["boxes"]) for t in targets)),
                 "positive_anchors": histogram.sum()}
        for level, stride in enumerate(self.strides):
            for size, name in enumerate(("small", "medium", "large")):
                stats[f"atss_s{stride}_{name}"] = histogram[level * 3 + size]
        return stats

    def losses(self, criterion, payload, targets):
        # Compute positive-only regression in FP32; background still contributes to dense focal loss.
        owners = payload["owners"]
        batch, anchor_id = torch.where(owners >= 0)
        labels = torch.cat([t["labels"][row[row >= 0]] for row, t in zip(owners, targets)])
        gt = torch.cat([t["boxes"][row[row >= 0]] for row, t in zip(owners, targets)]).float()
        logits = payload["classes"].float()
        positive_classes = torch.zeros_like(logits)
        positive_classes[batch, anchor_id, labels] = 1.
        prob = logits.sigmoid()
        pt = torch.where(positive_classes.bool(), prob, 1 - prob)
        alpha = torch.where(positive_classes.bool(), 0.25, 0.75)
        bce = F.binary_cross_entropy_with_logits(logits, positive_classes, reduction="none")
        count = max(len(anchor_id), 1)
        focal = (alpha * (1 - pt).square() * bce).sum() / count

        pos = payload["anchors"][anchor_id]
        delta = payload["deltas"][batch, anchor_id].float()
        pred = torch.cat((pos[:, :2] + delta[:, :2] * pos[:, 2:],
                          pos[:, 2:] * torch.exp(delta[:, 2:].clamp(-8, 8))), -1)
        center = _centerness(pos[:, :2], gt)
        box_loss = ((1 - paired_giou(pred, gt)) * center).sum() / center.sum().clamp_min(1e-8)
        center_loss = F.binary_cross_entropy_with_logits(
            payload["centers"][batch, anchor_id].float(), center, reduction="sum") / count
        losses = {"loss_atss_cls": self.weight * focal, "loss_atss_giou": self.weight * 2 * box_loss,
                  "loss_atss_center": self.weight * center_loss}
        custom_count = sum(len(ids) for _, ids, _, _ in payload["custom"])
        for image, gt_id, boxes, scores in payload["custom"]:
            indices = [(torch.arange(len(gt_id), device=gt_id.device), gt_id)]
            for layer, (layer_boxes, layer_logits) in enumerate(zip(boxes, scores)):
                out = {"pred_boxes": layer_boxes.float(), "pred_logits": layer_logits.float()}
                for component in ("vfl", "boxes"):
                    terms = criterion.get_loss(component, out, [targets[image]], indices, custom_count)
                    for term, value in terms.items():
                        key = f"{term}_custom_l{layer}"
                        losses[key] = losses.get(key, 0.) + value * criterion.weight_dict[term] * self.custom_weight
        return losses
