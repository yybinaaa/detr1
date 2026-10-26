"""NWD (normalized Gaussian Wasserstein distance) box terms for RT-DETR, for tiny porosity boxes.

Wang et al., "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection" (arXiv 2110.13389).
A box (cx, cy, w, h) is modelled as a 2-D Gaussian N((cx, cy), diag(w^2/4, h^2/4)); between two boxes
    W2^2 = (cx1 - cx2)^2 + (cy1 - cy2)^2 + ((w1 - w2)^2 + (h1 - h2)^2) / 4
    NWD  = exp(-sqrt(W2^2) / C)
with C a size constant in pixels (12.8 in the paper, the mean object size of AI-TOD). Unlike IoU, NWD
changes smoothly with a few pixels of offset and is not zero for disjoint boxes, so a 10 px box that
is 3 px off still gets a useful gradient and a fair matching cost.

Why here: porosity is ~10 px at 1280 (median sqrt(area)), and in the score ranking (results/
dfine_weld_ranking_2026-10-18) removing porosity detections with 0.1 <= IoU < 0.5 would raise its AP50
by 12-14 points, more than any other false-positive kind. GIoU is unforgiving at that size.

Boxes in the criterion are cxcywh normalised to the square input canvas (A6 stretches every image to
nwd_scale x nwd_scale), so W2 is computed in canvas pixels by multiplying by nwd_scale.

NWDSetCriterion adds `loss_nwd` = 1 - NWD next to RT-DETR's L1 and GIoU losses (for every decoder
layer and the denoising groups, like the other box losses). NWDHungarianMatcher adds cost_nwd * (1 - NWD)
to the matching cost. For large boxes (weld, undercut, hundreds of px) NWD is ~0 at any realistic offset,
so the extra terms are flat there and L1/GIoU keep doing the work.
"""
import torch
from scipy.optimize import linear_sum_assignment

from src.core import register
from src.zoo.rtdetr.matcher import HungarianMatcher
from src.zoo.rtdetr.rtdetr_criterion import SetCriterion


def nwd(a, b, constant=12.8, scale=1280.0, eps=1e-7):
    """NWD of cxcywh boxes a and b (normalised, broadcastable), computed in float32 canvas pixels."""
    a, b = a.float() * scale, b.float() * scale
    center = (a[..., 0] - b[..., 0]) ** 2 + (a[..., 1] - b[..., 1]) ** 2
    shape = ((a[..., 2] - b[..., 2]) ** 2 + (a[..., 3] - b[..., 3]) ** 2) / 4
    return torch.exp(-torch.sqrt(center + shape + eps) / constant)


@register
class NWDSetCriterion(SetCriterion):
    __share__ = ['num_classes', ]
    __inject__ = ['matcher', ]

    def __init__(self, matcher, weight_dict, losses, alpha=0.2, gamma=2.0, eos_coef=1e-4, num_classes=80,
                 nwd_constant=12.8, nwd_scale=1280):
        super().__init__(matcher, weight_dict, losses, alpha, gamma, eos_coef, num_classes)
        self.nwd_constant = float(nwd_constant)
        self.nwd_scale = float(nwd_scale)

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        losses = super().loss_boxes(outputs, targets, indices, num_boxes)
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        losses['loss_nwd'] = (1 - nwd(src_boxes, target_boxes, self.nwd_constant, self.nwd_scale)).sum() / num_boxes
        return losses


@register
class NWDHungarianMatcher(HungarianMatcher):
    __share__ = ['use_focal_loss', ]

    def __init__(self, weight_dict, use_focal_loss=False, alpha=0.25, gamma=2.0, nwd_constant=12.8, nwd_scale=1280):
        super().__init__(weight_dict, use_focal_loss, alpha, gamma)
        self.cost_nwd = weight_dict.get('cost_nwd', 0)
        self.nwd_constant = float(nwd_constant)
        self.nwd_scale = float(nwd_scale)

    @torch.no_grad()
    def cost_matrix(self, outputs, targets):
        """The parent's cost (focal class + L1 + GIoU) plus cost_nwd * (1 - NWD), [bs, queries, all targets]."""
        from src.zoo.rtdetr.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
        bs, num_queries = outputs['pred_logits'].shape[:2]
        logits = outputs['pred_logits'].flatten(0, 1)
        out_prob = logits.sigmoid() if self.use_focal_loss else logits.softmax(-1)
        out_bbox = outputs['pred_boxes'].flatten(0, 1)
        tgt_ids = torch.cat([v['labels'] for v in targets])
        tgt_bbox = torch.cat([v['boxes'] for v in targets])
        if self.use_focal_loss:
            out_prob = out_prob[:, tgt_ids]
            neg = (1 - self.alpha) * (out_prob ** self.gamma) * (-(1 - out_prob + 1e-8).log())
            pos = self.alpha * ((1 - out_prob) ** self.gamma) * (-(out_prob + 1e-8).log())
            cost_class = pos - neg
        else:
            cost_class = -out_prob[:, tgt_ids]
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))
        cost_nwd = 1 - nwd(out_bbox[:, None, :], tgt_bbox[None, :, :], self.nwd_constant, self.nwd_scale)
        C = (self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
             + self.cost_nwd * cost_nwd)
        return C.view(bs, num_queries, -1)

    @torch.no_grad()
    def forward(self, outputs, targets):
        C = self.cost_matrix(outputs, targets).cpu()
        sizes = [len(v['boxes']) for v in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]
