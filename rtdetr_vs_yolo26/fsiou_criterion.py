"""FSIoU box loss for RT-DETR: Focaler-IoU's IoU remapping combined with Shape-IoU's shape terms.

Taken from COTTON-DETR (Gao, Shihezi University thesis 2026, eq. 3-19 to 3-25), which replaces
RT-DETR's GIoU loss with
    L_FSIoU = 1 - IoU_focaler + distance_shape + 0.5 * Omega_shape
    IoU_focaler = clamp((IoU - d) / (u - d), 0, 1)                      (Focaler-IoU, Zhang & Zhang 2024)
    distance_shape, Omega_shape as in Shape-IoU (Zhang & Zhang 2023): centre distance and width/height
    mismatch weighted by the ground-truth box's own aspect (ww, hh from w_gt ** scale, h_gt ** scale).
The thesis does not give d, u or scale; the defaults follow the two papers' reference code
(d 0.0, u 0.95, scale 0.0, theta 4). The terms follow Shape-IoU's official implementation
(https://github.com/malagoutou/Shape-IoU), where the x distance and the width mismatch are weighted by hh.

Only the GIoU term changes: the L1 loss, classification loss (VFL), matcher (which still uses GIoU cost)
and denoising are inherited from SetCriterion. The loss is reported as `loss_fsiou` and weighted like
GIoU in A6 (2). A native config selects it with `criterion: FSIoUSetCriterion`
(rtdetr_vs_yolo26/configs/rtdetr_native_fsiou.yml).
"""
import torch
import torch.nn.functional as F

from src.core import register
from src.zoo.rtdetr.box_ops import box_cxcywh_to_xyxy
from src.zoo.rtdetr.rtdetr_criterion import SetCriterion


def fsiou_loss(src, tgt, d=0.0, u=0.95, scale=0.0, theta=4.0, eps=1e-7):
    """Per-pair FSIoU loss for matched boxes in normalised (cx, cy, w, h); src and tgt are [N, 4]."""
    b1, b2 = box_cxcywh_to_xyxy(src), box_cxcywh_to_xyxy(tgt)
    w1, h1 = src[:, 2], src[:, 3]
    w2, h2 = tgt[:, 2], tgt[:, 3]

    inter_w = (torch.min(b1[:, 2], b2[:, 2]) - torch.max(b1[:, 0], b2[:, 0])).clamp(min=0)
    inter_h = (torch.min(b1[:, 3], b2[:, 3]) - torch.max(b1[:, 1], b2[:, 1])).clamp(min=0)
    inter = inter_w * inter_h
    iou = inter / (w1 * h1 + w2 * h2 - inter + eps)

    ww = 2 * w2.pow(scale) / (w2.pow(scale) + h2.pow(scale))
    hh = 2 * h2.pow(scale) / (w2.pow(scale) + h2.pow(scale))
    cw = torch.max(b1[:, 2], b2[:, 2]) - torch.min(b1[:, 0], b2[:, 0])
    ch = torch.max(b1[:, 3], b2[:, 3]) - torch.min(b1[:, 1], b2[:, 1])
    c2 = cw ** 2 + ch ** 2 + eps
    distance = (hh * (src[:, 0] - tgt[:, 0]) ** 2 + ww * (src[:, 1] - tgt[:, 1]) ** 2) / c2

    omega_w = hh * (w1 - w2).abs() / torch.max(w1, w2)
    omega_h = ww * (h1 - h2).abs() / torch.max(h1, h2)
    shape = (1 - torch.exp(-omega_w)).pow(theta) + (1 - torch.exp(-omega_h)).pow(theta)

    iou_focaler = ((iou - d) / (u - d)).clamp(0, 1)
    return 1 - iou_focaler + distance + 0.5 * shape


@register
class FSIoUSetCriterion(SetCriterion):
    __share__ = ['num_classes', ]
    __inject__ = ['matcher', ]

    def __init__(self, matcher, weight_dict, losses, alpha=0.2, gamma=2.0, eos_coef=1e-4, num_classes=80,
                 focaler_d=0.0, focaler_u=0.95, shape_scale=0.0):
        super().__init__(matcher, weight_dict, losses, alpha, gamma, eos_coef, num_classes)
        self.focaler_d, self.focaler_u, self.shape_scale = focaler_d, focaler_u, shape_scale

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        loss_fsiou = fsiou_loss(src_boxes, target_boxes, self.focaler_d, self.focaler_u, self.shape_scale)
        return {'loss_bbox': loss_bbox.sum() / num_boxes, 'loss_fsiou': loss_fsiou.sum() / num_boxes}
