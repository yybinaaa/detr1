#!/usr/bin/env python
"""Validation-set predictions of a finished D-FINE run, in original-image COCO coordinates.

    python predict_dfine.py --config configs/dfine_l_weld.yml --run <run dir>                 # last.pth EMA
    python predict_dfine.py --config configs/dfine_l_weld.yml --run <run dir> --weights best  # best_stg1.pth EMA

The output has the same layout as rtdetr_vs_yolo26/predict_rtdetr.py ({'ids', 'results', ...}),
so rtdetr_vs_yolo26/unified_eval.py, iou_breakdown.py and error_breakdown.py read it unchanged.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DFINE_ROOT = HERE.parent / 'repos' / 'd_fine'
sys.path.insert(0, str(DFINE_ROOT))

from src.core import YAMLConfig, yaml_utils  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def to_coco(image_id, w, h, boxes, scores, labels, num_classes):
    out = []
    boxes = boxes.clone()
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
    for (x1, y1, x2, y2), s, c in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
        if not 0 <= int(c) < num_classes:
            raise SystemExit(f'label {c} outside 0..{num_classes - 1}')
        out.append({'image_id': int(image_id), 'category_id': int(c),
                    'bbox': [x1, y1, max(x2 - x1, 0.0), max(y2 - y1, 0.0)], 'score': float(s)})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--run', required=True, help='training output directory (holds last.pth, best_stg1.pth)')
    p.add_argument('--weights', default='last', help='last | best | path to a D-FINE checkpoint')
    p.add_argument('--output', help='default: <run>/eval/<weights>_predictions.json')
    p.add_argument('--exp', default='')
    p.add_argument('--seed', type=int)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--allow-incomplete', action='store_true', help='evaluate a run that has not finished')
    p.add_argument('--max-images', type=int, help='smoke test only')
    p.add_argument('-u', '--update', nargs='+', help='override config keys as in train.py, e.g. val_dataloader.num_workers=0')
    a = p.parse_args()

    run = Path(a.run)
    update = yaml_utils.parse_cli(a.update)
    update = yaml_utils.merge_dict(update, {'val_dataloader': {'total_batch_size': a.batch_size}})
    cfg = YAMLConfig(a.config, **update)
    ck_path = {'last': run / 'last.pth', 'best': run / 'best_stg1.pth'}.get(a.weights, Path(a.weights))
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    epoch = int(ck['last_epoch']) + 1
    stopped = run / 'early_stop.json'
    stopped_epoch = json.loads(stopped.read_text())['stopped_epoch'] if stopped.is_file() else None
    if a.weights == 'last' and epoch not in (int(cfg.epochs), stopped_epoch) and not a.allow_incomplete:
        raise SystemExit(f'{ck_path} is epoch {epoch}, run planned {cfg.epochs} epochs')
    if 'ema' not in ck:
        raise SystemExit(f'{ck_path} has no EMA state')

    model = cfg.model
    model.load_state_dict(ck['ema']['module'], strict=True)
    model = model.to(a.device).eval()
    post = cfg.postprocessor.to(a.device).eval()
    num_classes = int(cfg.yaml_cfg['num_classes'])
    loader = cfg.val_dataloader
    ann_file = cfg.yaml_cfg['val_dataloader']['dataset']['ann_file']

    results, ids = [], []
    started = time.time()
    with torch.inference_mode():
        for step, (images, targets) in enumerate(loader):
            outputs = model(images.to(a.device))
            sizes = torch.stack([t['orig_size'] for t in targets]).to(a.device)
            for t, det in zip(targets, post(outputs, sizes)):
                w, h = [int(v) for v in t['orig_size']]
                image_id = int(t['image_id'])
                results.extend(to_coco(image_id, w, h, det['boxes'].cpu(), det['scores'].cpu(),
                                       det['labels'].cpu(), num_classes))
                ids.append(image_id)
            if step % 25 == 0:
                print('PREDICT', len(ids), len(loader.dataset), flush=True)
            if a.max_images and len(ids) >= a.max_images:
                break

    tag = a.weights if a.weights in ('last', 'best') else 'custom'
    out = Path(a.output) if a.output else run / 'eval' / f'{tag}_predictions.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'ids': ids, 'results': results, 'experiment': a.exp, 'seed': a.seed, 'checkpoint': str(ck_path),
        'checkpoint_epoch': epoch, 'weights': 'EMA', 'resize': 'stretch', 'device': a.device,
        'checkpoint_sha256': sha256(ck_path), 'config': str(Path(a.config).resolve()),
        'annotation_sha256': sha256(ann_file), 'precision': 'fp32',
        'elapsed_seconds': time.time() - started}))
    print('PREDICTIONS', out, len(results), flush=True)


if __name__ == '__main__':
    main()
