#!/usr/bin/env python
"""Ground truth fed in as predictions must score AP close to 100 (doc 4.2 B2 and checklist 3, 7).

    python gt_selfcheck.py --mode coco                       # unified evaluator alone
    python gt_selfcheck.py --mode rtdetr --resize stretch    # A1 val transform + post-processing
    python gt_selfcheck.py --mode rtdetr --resize letterbox  # B2 val transform + un-letterboxing
    python gt_selfcheck.py --mode official-aug --samples 50  # A6 training transform sanity

For --mode rtdetr the validation targets produced by the run's transform (normalised cxcywh on the
1280 canvas) become fake decoder outputs, go through RTDETRPostProcessor and the same
canvas->original mapping as training-time validation and predict_rtdetr.py, then through the
unified evaluator. A missing un-padding step shows up here as a large AP drop.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import common

PASS_AP = 0.99


def coco_check(annotations):
    gt = json.loads(Path(annotations).read_text())
    results = [{'image_id': a['image_id'], 'category_id': a['category_id'], 'bbox': a['bbox'], 'score': 1.0}
               for a in gt['annotations'] if not a.get('iscrowd', 0)]
    return {'ids': [im['id'] for im in gt['images']], 'results': results}


def rtdetr_check(resize, limit):
    import torch
    import rtdetr_lib
    sys.path.insert(0, str(common.ROOT / 'rtdetr_pytorch'))
    from src.zoo.rtdetr.rtdetr_postprocessor import RTDETRPostProcessor
    rtdetr_lib.ComparisonDataset.resize_mode = resize
    rtdetr_lib.ComparisonDataset.augment_mode = 'native'
    dataset = rtdetr_lib.ComparisonDataset('val', common.INPUT_SIZE, training=False, normalize=False)
    post = RTDETRPostProcessor(num_classes=len(common.CLASSES), use_focal_loss=True, num_top_queries=300)
    queries = 300
    results, ids, truncated = [], [], 0
    n = len(dataset) if not limit else min(limit, len(dataset))
    for i in range(n):
        _, target = dataset[i]
        boxes, labels = target['boxes'], target['labels']
        if len(boxes) > queries:
            truncated += 1
            boxes, labels = boxes[:queries], labels[:queries]
        logits = torch.full((1, queries, len(common.CLASSES)), -20.0)
        pred_boxes = torch.tensor([[0.5, 0.5, 0.01, 0.01]]).repeat(queries, 1)
        logits[0, torch.arange(len(labels)), labels] = 20.0
        pred_boxes[:len(boxes)] = boxes
        outputs = {'pred_logits': logits, 'pred_boxes': pred_boxes[None]}
        results.extend(rtdetr_lib.postprocess_batch(post, outputs, [target], common.INPUT_SIZE, len(common.CLASSES)))
        ids.append(int(target['image_id']))
    return {'ids': ids, 'results': results}, truncated, n


def official_aug_check(samples):
    import torch
    import rtdetr_lib
    rtdetr_lib.ComparisonDataset.resize_mode = 'stretch'
    rtdetr_lib.ComparisonDataset.augment_mode = 'official'
    dataset = rtdetr_lib.ComparisonDataset('train', common.INPUT_SIZE, training=True, normalize=False)
    kept = total = 0
    for i in range(min(samples, len(dataset))):
        image, target = dataset[i]
        assert image.shape == (3, common.INPUT_SIZE, common.INPUT_SIZE), image.shape
        b = target['boxes']
        assert torch.isfinite(b).all() and len(b) == len(target['labels']) == len(target['iscrowd'])
        if len(b):
            assert (b[:, 2:] > 0).all(), b
            xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
            assert (xyxy > -1e-4).all() and (xyxy < 1 + 1e-4).all(), xyxy
        kept += len(b)
        total += len(dataset.annotations.get(dataset.images[i]['id'], []))
    return {'samples': min(samples, len(dataset)), 'boxes_before': total, 'boxes_after': kept}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['coco', 'rtdetr', 'official-aug'], required=True)
    p.add_argument('--resize', choices=['stretch', 'letterbox'], default='stretch')
    p.add_argument('--limit', type=int, default=0, help='first N validation images (0 = all)')
    p.add_argument('--samples', type=int, default=50)
    a = p.parse_args()
    if a.mode == 'official-aug':
        report = official_aug_check(a.samples)
        print('OFFICIAL_AUG_OK', json.dumps(report))
        return
    import unified_eval
    truncated = 0
    if a.mode == 'coco':
        predictions = coco_check(common.annotation_path('val'))
    else:
        predictions, truncated, n = rtdetr_check(a.resize, a.limit)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'gt_predictions.json'
        path.write_text(json.dumps(predictions))
        report = unified_eval.evaluate(path, common.annotation_path('val'), fast=bool(a.limit))
    ap = report['metrics'][0]
    summary = {'mode': a.mode, 'resize': a.resize if a.mode == 'rtdetr' else None, 'images': report['images'],
               'ap50_95': ap, 'ap50': report['metrics'][1], 'images_with_more_than_300_boxes': truncated}
    print('GT_SELFCHECK', json.dumps(summary))
    if ap < PASS_AP and not truncated:
        raise SystemExit(f'GT self-check failed: AP50:95 {ap:.4f} < {PASS_AP}')
    print('GT_SELFCHECK_PASS' if ap >= PASS_AP else 'GT_SELFCHECK_CHECK_TRUNCATION')


if __name__ == '__main__':
    main()
