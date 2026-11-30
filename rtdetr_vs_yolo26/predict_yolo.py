#!/usr/bin/env python
"""Validation-set predictions of a finished YOLO26 run, in original-image COCO coordinates.

    python predict_yolo.py --exp A4 --seed 42                 # weights/last.pt = last-epoch EMA
    python predict_yolo.py --exp A4 --seed 42 --weights best  # weights/best.pt (Ultralytics fitness)

Inference: imgsz common.INPUT_SIZE (1280 weld, 640 public) square letterbox (rect=False, same as training), FP32, batch 1,
conf 0.001, max_det 300, default end-to-end (NMS-free) YOLO26 head (doc 3.4).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import common


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--weights', default='last', help='last | best | path to a .pt file')
    p.add_argument('--output')
    p.add_argument('--device', default='0')
    p.add_argument('--allow-incomplete', action='store_true')
    p.add_argument('--split', default='val', help='val, or test for the public datasets (PUBLIC.md; test_ prefix)')
    a = p.parse_args()
    if a.split not in common.SPLITS or a.split == 'train':
        raise SystemExit(f'--split must be one of {[s for s in common.SPLITS if s != "train"]} for {common.DATASET}')
    fingerprint = common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    meta = json.loads((run / 'comparison_run.json').read_text()) if (run / 'comparison_run.json').exists() else {}
    if a.exp is not None and a.exp != meta.get('experiment', {}).get('id'):
        raise SystemExit('Requested experiment differs from the run metadata')
    if a.seed is not None and a.seed != meta.get('seed'):
        raise SystemExit('Requested seed differs from the run metadata')
    weights = {'last': run / 'weights/last.pt', 'best': run / 'weights/best.pt'}.get(a.weights, Path(a.weights))
    results_csv = run / 'results.csv'
    epochs_done = sum(1 for _ in csv.DictReader(results_csv.open())) if results_csv.exists() else None
    planned = meta.get('epochs')
    if a.weights == 'last' and planned and epochs_done != planned and not a.allow_incomplete:
        raise SystemExit(f'{run} has {epochs_done} epochs in results.csv, planned {planned}')

    from ultralytics import YOLO
    gt = json.loads(common.annotation_path(a.split).read_text())
    cat_by_name = {c['name']: c['id'] for c in gt['categories']}
    images = sorted(gt['images'], key=lambda x: x['id'])
    model = YOLO(str(weights))
    names = [model.names[k] for k in sorted(model.names)]
    if names != common.CLASSES:
        raise SystemExit(f'Checkpoint classes {names} != {common.CLASSES}')
    head = model.model.model[-1]
    end2end = bool(getattr(head, 'end2end', False))
    results, ids, shape_errors = [], [], []
    started = time.time()
    for n, info in enumerate(images, 1):
        path = common.DATA_ROOT / 'images' / a.split / info['file_name']
        result = next(iter(model.predict(source=str(path), imgsz=common.INPUT_SIZE, rect=False, half=False,
                                         batch=1, device=a.device, conf=0.001, max_det=300,
                                         verbose=False, save=False, stream=True)))
        if tuple(result.orig_shape) != (info['height'], info['width']):
            shape_errors.append({'file': info['file_name'], 'decoded_hw': list(result.orig_shape),
                                 'coco_hw': [info['height'], info['width']]})
        ids.append(info['id'])
        if result.boxes is not None:
            for (x1, y1, x2, y2), cls, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(),
                                                    result.boxes.conf.cpu().tolist()):
                results.append({'image_id': info['id'], 'category_id': cat_by_name[model.names[int(cls)]],
                                'bbox': [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], 'score': float(score)})
        if n % 50 == 0:
            print('PREDICT', n, len(images), flush=True)
    if shape_errors:
        # Ultralytics decodes with OpenCV (EXIF rotation applied); COCO sizes come from the raw file.
        raise SystemExit(f'{len(shape_errors)} images decode to a different size than COCO, e.g. {shape_errors[:3]}; '
                         'see freeze_split.py exif_rotation/size_mismatch')
    tag = a.weights if a.weights in ('last', 'best') else 'custom'
    tag = tag if a.split == 'val' else f'{a.split}_{tag}'  # run.sh evaluate --split test reads test_<weights>_*
    out = common.resolve(a.output) if a.output else run / 'eval' / f'{tag}_predictions.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'ids': ids, 'results': results, 'experiment': meta.get('experiment', {}).get('id'), 'seed': meta.get('seed'),
        'checkpoint': str(weights), 'epochs_in_results_csv': epochs_done, 'weights': 'EMA (Ultralytics checkpoint)',
        'checkpoint_sha256': common.sha256(weights), 'split_fingerprint': fingerprint, 'split': a.split,
        'split_manifest_sha256': common.split_manifest_sha256(),
        'end2end_head': end2end, 'inference': {'imgsz': common.INPUT_SIZE, 'rect': False, 'precision': 'fp32',
                                               'conf': 0.001, 'max_det': 300, 'batch': 1},
        'elapsed_seconds': time.time() - started}))
    print('PREDICTIONS', out, len(results), 'end2end' if end2end else 'nms', flush=True)


if __name__ == '__main__':
    main()
