#!/usr/bin/env python
"""Extract overall and category AP/AR from the unchanged COCO matching protocol."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

ROOT = Path('/home/seu/Desktop/detr')
NAMES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']


def valid_mean(values):
    values = np.asarray(values)
    selected = values[values >= 0]
    return float(selected.mean()) if selected.size else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--reference-metrics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=['yolo', 'rtdetr', 'detr', 'deformable_detr', 'dab_detr', 'dn_detr', 'dino'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--prediction-provenance', type=Path, help='Verified best-epoch prediction snapshot metadata')
    args = parser.parse_args()
    annotation = ROOT / 'data/weld_only/annotations/instances_val.json'
    data = json.loads(annotation.read_text())
    prediction = json.loads(args.predictions.read_text())
    checkpoint_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    annotation_sha = hashlib.sha256(annotation.read_bytes()).hexdigest()
    provenance = None
    if args.prediction_provenance:
        provenance = json.loads(args.prediction_provenance.read_text())
        expected = {'model': args.model, 'seed': args.seed, 'checkpoint_sha256': checkpoint_sha,
                    'validation_annotation_sha256': annotation_sha,
                    'predictions_sha256': hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
                    'metrics_sha256': hashlib.sha256(args.reference_metrics.read_bytes()).hexdigest()}
        if any(provenance.get(key) != value for key, value in expected.items()):
            raise ValueError('Best-epoch prediction provenance mismatch')
    if [c['name'] for c in sorted(data['categories'], key=lambda c: c['id'])] != NAMES:
        raise ValueError('Class list changed')
    if len(data['images']) != 349 or set(prediction['ids']) != {i['id'] for i in data['images']}:
        raise ValueError('Details must cover the same complete 349-image validation split')
    if len(prediction['ids']) != len(set(prediction['ids'])):
        raise ValueError('Duplicate prediction image IDs')
    spec = importlib.util.spec_from_file_location('stable_coco_details', ROOT / 'rtdetr_pytorch/src/data/coco/stable_coco_eval.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    coco = COCO(str(annotation))
    if prediction['results']:
        detections = coco.loadRes(prediction['results'])
    else:
        detections = COCO()
        detections.dataset = {**copy.deepcopy(coco.dataset), 'annotations': []}
        detections.createIndex()
    evaluator = module.StableCOCOeval(coco, detections, 'bbox')
    evaluator.params.imgIds = prediction['ids']
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    reference = json.loads(args.reference_metrics.read_text())['metrics']
    if not np.allclose(evaluator.stats, reference, rtol=0, atol=1e-12):
        raise ValueError('Detailed evaluation differs from the existing COCO summary')
    parameters = evaluator.params
    area = parameters.areaRngLbl.index('all')
    max_detections = parameters.maxDets.index(100)
    iou50 = int(np.flatnonzero(np.isclose(parameters.iouThrs, .5))[0])
    precision = evaluator.eval['precision'][:, :, :, area, max_detections]
    recall = evaluator.eval['recall'][:, :, area, max_detections]
    per_class = []
    for index, category_id in enumerate(parameters.catIds):
        annotations = [a for a in data['annotations'] if a['category_id'] == category_id]
        per_class.append({
            'category_id': int(category_id), 'class': coco.cats[category_id]['name'],
            'images_with_class': len({a['image_id'] for a in annotations}),
            'instances': len(annotations),
            'AP50_95': valid_mean(precision[:, :, index]),
            'AP50': valid_mean(precision[iou50, :, index]),
            'AR100': valid_mean(recall[:, index]),
            'AR50_100': valid_mean(recall[iou50, index]),
        })
    overall = {
        'mAP50_95': float(evaluator.stats[0]), 'mAP50': float(evaluator.stats[1]),
        'AR100': float(evaluator.stats[8]), 'AR50_100': valid_mean(recall[iou50, :]),
    }
    for key, class_key in [('mAP50_95', 'AP50_95'), ('mAP50', 'AP50'), ('AR100', 'AR100'), ('AR50_100', 'AR50_100')]:
        category_values = [c[class_key] for c in per_class if c[class_key] is not None]
        if not np.isclose(np.mean(category_values), overall[key], rtol=0, atol=1e-12):
            raise ValueError(f'Overall/category consistency failed for {key}')
    result = {
        'status': 'success', 'model': args.model, 'seed': args.seed,
        'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': checkpoint_sha,
        'validation_annotation_sha256': annotation_sha,
        'prediction_source': provenance['prediction_source'] if provenance else 'fresh_best_checkpoint_inference',
        'prediction_provenance': provenance,
        'validation_images': len(data['images']), 'validation_instances': len(data['annotations']),
        'overall': overall, 'per_class': per_class, 'coco_summary': evaluator.stats.tolist(),
        'protocol': {
            'evaluator': 'StableCOCOeval, identical to seed-42 experiment',
            'units': 'All AP and AR fields are proportions in [0, 1]',
            'checkpoint_selection': 'Ultralytics native fitness best.pt' if args.model == 'yolo' else 'Best validation mAP50_95, EMA weights',
            'area': 'all', 'max_detections': 100,
            'AP50_95': '101 recall points, IoU 0.50:0.05:0.95',
            'AP50': '101 recall points, IoU 0.50',
            'AR100': 'COCO maximum recall averaged across IoU 0.50:0.05:0.95, maxDets=100',
            'AR50_100': 'COCO maximum recall at IoU 0.50, maxDets=100',
            'score_threshold': 0.001 if args.model == 'yolo' else None,
            'overall_aggregation': 'Unweighted category mean over valid categories',
            'recall_note': 'AR is a COCO maximum-recall metric, not recall at a fixed confidence threshold',
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(args.output)
    print(json.dumps({'status': 'success', 'model': args.model, 'seed': args.seed, 'overall': overall}), flush=True)


if __name__ == '__main__':
    main()
