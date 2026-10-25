#!/usr/bin/env python
"""Validation predictions of a YOLO26 run with SAHI + adaptive re-slicing + V4E re-check.

    python predict.py --run outputs/yolo26_sahi/yolo26n_s42 --weights last
    python predict.py --run outputs/yolo26_sahi/yolo26n_s42 --weights epoch170
    python predict.py --run outputs/rtdetr_vs_yolo26/A3_s42 --weights last --tag a3   # full-image model with SAHI

Writes three COCO prediction files (original-image pixels) for rtdetr_vs_yolo26/unified_eval.py:
  eval/<weights>_sahi_base_predictions.json   fixed tiles + whole image, score >= 0.18, NMS 0.50
  eval/<weights>_v3e_predictions.json         + adaptive re-slicing
  eval/<weights>_v4e_predictions.json         + dual-scale re-check of weak regions
and eval/<weights>_sahi_trace.json with views, re-slices, regions and timing per image.
Scores below 0.18 (0.10 for re-check boxes) are not kept, so AP is not directly comparable with
the conf 0.001 full-image predictions of predict_yolo.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'rtdetr_vs_yolo26'))
import common  # noqa: E402
import sahi_v4e  # noqa: E402

STAGES = ['sahi_base', 'v3e', 'v4e']


class YoloDetector:
    """Ultralytics YOLO26 as a sahi_v4e detector: BGR crops in, (N, 6) arrays in crop pixels out."""

    def __init__(self, weights, mc, conf, max_det, view_nms_iou, device):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        names = [self.model.names[k] for k in sorted(self.model.names)]
        if names != common.CLASSES:
            raise SystemExit(f'Checkpoint classes {names} != {common.CLASSES}')
        self.kw = dict(imgsz=int(mc['imgsz']), conf=float(conf), iou=float(view_nms_iou), max_det=int(max_det),
                       half=bool(mc['half']), device=device, end2end=bool(mc['end2end']), verbose=False, save=False)
        self.calls = 0

    def __call__(self, crops):
        self.calls += len(crops)
        results = self.model.predict(source=list(crops), batch=len(crops), **self.kw)
        out = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                out.append(np.zeros((0, 6)))
                continue
            out.append(np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None],
                                       r.boxes.cls.cpu().numpy()[:, None]], axis=1))
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(HERE / 'config.yaml'))
    p.add_argument('--run', required=True)
    p.add_argument('--weights', default='last', help='last | best | epochN | path to a .pt file')
    p.add_argument('--tag', help='file prefix instead of the weights name')
    p.add_argument('--device', default='0')
    p.add_argument('--limit', type=int, help='first N validation images (smoke test; unified_eval needs --subset)')
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    mc, ic = cfg['model'], sahi_v4e.merged_config(cfg['inference'])
    run = common.resolve(a.run)
    if a.weights in ('last', 'best') or a.weights.startswith('epoch'):
        weights = run / 'weights' / f'{a.weights}.pt'
        tag = a.tag or a.weights
    else:
        weights, tag = Path(a.weights), a.tag or 'custom'
    if not weights.exists():
        raise SystemExit(f'Missing {weights}')

    fingerprint = common.verify_split(allow_unfrozen=bool(a.limit))
    import cv2
    gt = json.loads(common.annotation_path('val').read_text())
    cat_by_name = {c['name']: c['id'] for c in gt['categories']}
    images = sorted(gt['images'], key=lambda x: x['id'])[:a.limit]
    fr = ic['first_round']
    # The detector returns everything from the lowest threshold any stage uses; stages filter further.
    detector = YoloDetector(weights, mc, min(fr['conf'], ic['recheck']['conf']), fr['max_det'], fr['view_nms_iou'],
                            a.device)
    results = {s: [] for s in STAGES}
    traces, ids = [], []
    started = time.time()
    for n, info in enumerate(images, 1):
        path = common.DATA_ROOT / 'images/val' / info['file_name']
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (info['height'], info['width']):
            raise SystemExit(f'{path} decodes to {None if image is None else image.shape[:2]}, '
                             f'COCO says {(info["height"], info["width"])}')
        t0 = time.time()
        stages, trace = sahi_v4e.run(detector, image, ic, batch=int(mc['batch']))
        trace.update(image_id=info['id'], file_name=info['file_name'], seconds=round(time.time() - t0, 3))
        traces.append(trace)
        ids.append(info['id'])
        for stage, dets in stages.items():
            for x1, y1, x2, y2, score, cls, _ in dets:
                results[stage].append({'image_id': info['id'], 'category_id': cat_by_name[common.CLASSES[int(cls)]],
                                       'bbox': [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], 'score': float(score)})
        if n % 20 == 0:
            print('PREDICT', n, len(images), f'{(time.time() - started) / n:.2f}s/img', flush=True)

    out_dir = run / 'eval'
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {'checkpoint': str(weights), 'checkpoint_sha256': common.sha256(weights), 'model': mc,
            'inference': ic, 'sahi_config_sha256': common.sha256(a.config), 'limit': a.limit,
            'split_fingerprint': fingerprint, 'split_manifest_sha256': common.split_manifest_sha256(),
            'elapsed_seconds': round(time.time() - started, 1)}
    for stage in STAGES:
        path = out_dir / f'{tag}_{stage}_predictions.json'
        path.write_text(json.dumps({'ids': ids, 'results': results[stage], 'stage': stage, **meta}))
        print('PREDICTIONS', path, len(results[stage]), flush=True)
    views = [t['base_views'] + t['reslices'] + 2 * len(t['regions']) for t in traces]
    summary = {
        'images': len(traces), 'seconds_per_image': round(float(np.mean([t['seconds'] for t in traces])), 3),
        'views_per_image': {'mean': round(float(np.mean(views)), 2), 'max': int(np.max(views))},
        'base_views_per_image': round(float(np.mean([t['base_views'] for t in traces])), 2),
        'reslices_per_image': round(float(np.mean([t['reslices'] for t in traces])), 3),
        'regions_per_image': round(float(np.mean([len(t['regions']) for t in traces])), 3),
        'v4e_added_boxes': int(sum(t['v4e_added'] for t in traces)),
        'boxes': {s: len(results[s]) for s in STAGES}, 'detector_crops': detector.calls,
    }
    common.save_json(out_dir / f'{tag}_sahi_summary.json', {**meta, 'summary': summary})
    (out_dir / f'{tag}_sahi_trace.json').write_text(json.dumps(traces))
    print('SUMMARY', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
