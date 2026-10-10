"""MAL (matchability-aware loss) for RT-DETR, from DEIM (Huang et al., CVPR 2025).

RT-DETR's VFL already uses the IoU of a matched query as its classification target, but weights a
positive by that IoU, so a well-placed box with a low score gets a weak push upwards. MAL keeps the
target soft (IoU ** gamma) and gives every positive full weight; negatives are down-weighted by
their own score ** gamma as in VFL, without VFL's alpha. In our error breakdown (issue #27) the
largest miss source is exactly that case: a same-class box with IoU >= 0.5 scored below threshold.

The loss body is copied from DEIM's DEIMCriterion.loss_labels_mal (engine/deim/deim_criterion.py,
https://github.com/ShihuaHuang95/DEIM); gamma 1.5 and mal_alpha None follow configs/base/rt_deim.yml.
Only the loss changes: matcher, box losses, denoising and the rest of SetCriterion are inherited.
The class is registered with the rtdetr_pytorch config system, so a native config selects it with
`criterion: MALSetCriterion` (rtdetr_vs_yolo26/configs/rtdetr_native_mal.yml).
"""
import torch
import torch.nn.functional as F

from src.core import register
from src.zoo.rtdetr.box_ops import box_cxcywh_to_xyxy, box_iou
from src.zoo.rtdetr.rtdetr_criterion import SetCriterion


@register
class MALSetCriterion(SetCriterion):
    __share__ = ['num_classes', ]
    __inject__ = ['matcher', ]

    def __init__(self, matcher, weight_dict, losses, alpha=0.2, gamma=1.5, eos_coef=1e-4, num_classes=80,
                 mal_alpha=None):
        super().__init__(matcher, weight_dict, losses, alpha, gamma, eos_coef, num_classes)
        self.mal_alpha = mal_alpha

    def loss_labels_mal(self, outputs, targets, indices, num_boxes, log=True):
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        ious, _ = box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
        ious = torch.diag(ious).detach()

        src_logits = outputs['pred_logits']
        target_classes_o = torch.cat([t['labels'][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        target_score_o[idx] = ious.to(target_score_o.dtype)
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = F.sigmoid(src_logits).detach()
        target_score = target_score.pow(self.gamma)
        if self.mal_alpha is not None:
            weight = self.mal_alpha * pred_score.pow(self.gamma) * (1 - target) + target
        else:
            weight = pred_score.pow(self.gamma) * (1 - target) + target

        loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {'loss_mal': loss}

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        if loss == 'mal':
            return self.loss_labels_mal(outputs, targets, indices, num_boxes, **kwargs)
        return super().get_loss(loss, outputs, targets, indices, num_boxes, **kwargs)
