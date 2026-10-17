#!/usr/bin/env python
"""Build the tile + whole-image YOLO training set for the SAHI scheme.

    python make_slice_dataset.py                       # -> <root>/data/weld_only_sahi1024
    python make_slice_dataset.py --output DIR --limit 20

Every training image is cut into 1024x1024 tiles on the same grid as inference (20% overlap,
step 819, last tile shifted back to the image edge) and is also added once as a whole image.
A box crossing a tile edge is clipped and kept when at least min_area_ratio of it is inside.
All tiles are kept, including tiles without defects. Validation stays the original full images
(per-epoch Ultralytics validation; the reported numbers come from evaluate with SAHI).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'rtdetr_vs_yolo26'))
import common  # noqa: E402
import sahi_v4e  # noqa: E402

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def read_labels(path, width, height):
    """YOLO txt -> (N, 5) array of class, x1, y1, x2, y2 in pixels."""
    rows = []
    if path.exists():
        for line in path.read_text().split('\n'):
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
            rows.append([c, (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
    return np.array(rows, dtype=float).reshape(-1, 5)


def clip_to_tile(labels, x0, y0, w, h, min_area_ratio, min_side):
    """Labels in tile pixels; a box is kept if enough of it lies inside the tile."""
    if len(labels) == 0:
        return labels
    boxes = labels[:, 1:5]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    clipped = np.stack([np.clip(boxes[:, 0], x0, x0 + w), np.clip(boxes[:, 1], y0, y0 + h),
                        np.clip(boxes[:, 2], x0, x0 + w), np.clip(boxes[:, 3], y0, y0 + h)], axis=1)
    cw, ch = clipped[:, 2] - clipped[:, 0], clipped[:, 3] - clipped[:, 1]
    keep = (cw >= min_side) & (ch >= min_side) & (cw * ch >= min_area_ratio * np.maximum(area, 1e-9))
    out = np.concatenate([labels[keep, :1], clipped[keep] - [x0, y0, x0, y0]], axis=1)
    return out


def yolo_lines(labels, width, height):
    lines = []
    for c, x1, y1, x2, y2 in labels:
        lines.append(f'{int(c)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} '
                     f'{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}')
    return '\n'.join(lines) + ('\n' if lines else '')


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(HERE / 'config.yaml'))
    p.add_argument('--source', default=str(common.DATA_ROOT))
    p.add_argument('--output', default=str(common.ROOT / 'data/weld_only_sahi1024'))
    p.add_argument('--limit', type=int, help='first N training images only (smoke test)')
    a = p.parse_args()
    import cv2

    sc = yaml.safe_load(Path(a.config).read_text())['slice_dataset']
    src, out = Path(a.source), Path(a.output)
    if (out / 'manifest.json').exists():
        raise SystemExit(f'{out} already exists; remove it or pass another --output')
    for sub in ['images/train', 'labels/train', 'annotations']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    step = sahi_v4e.tile_step(sc['size'], sc['overlap'])
    images = sorted(p for p in (src / 'images/train').iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if a.limit:
        images = images[:a.limit]
    coco = {'images': [], 'annotations': [],
            'categories': [{'id': i, 'name': n} for i, n in enumerate(common.CLASSES)]}
    stats = {'source_images': len(images), 'tiles': 0, 'empty_tiles': 0, 'full_images': 0,
             'source_boxes': 0, 'tile_boxes': 0}
    started = time.time()
    for n, path in enumerate(images, 1):
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f'Cannot read {path}')
        height, width = image.shape[:2]
        labels = read_labels(src / 'labels/train' / f'{path.stem}.txt', width, height)
        stats['source_boxes'] += len(labels)
        entries = []
        if sc['full_image']:
            entries.append((f'{path.stem}__full{path.suffix}', None, labels, width, height))
        for y0 in sahi_v4e.grid_starts(height, sc['size'], step):
            for x0 in sahi_v4e.grid_starts(width, sc['size'], step):
                w, h = min(sc['size'], width), min(sc['size'], height)
                tile_labels = clip_to_tile(labels, x0, y0, w, h, sc['min_area_ratio'], sc['min_side_px'])
                entries.append((f'{path.stem}__x{x0}_y{y0}.jpg', (x0, y0, w, h), tile_labels, w, h))
        for name, crop, lab, w, h in entries:
            target = out / 'images/train' / name
            if crop is None:
                link(path.resolve(), target)
                stats['full_images'] += 1
            else:
                x0, y0, cw, ch = crop
                cv2.imwrite(str(target), image[y0:y0 + ch, x0:x0 + cw], [cv2.IMWRITE_JPEG_QUALITY, sc['jpeg_quality']])
                stats['tiles'] += 1
                stats['empty_tiles'] += int(len(lab) == 0)
                stats['tile_boxes'] += len(lab)
            (out / 'labels/train' / f'{Path(name).stem}.txt').write_text(yolo_lines(lab, w, h))
            image_id = len(coco['images']) + 1
            coco['images'].append({'id': image_id, 'file_name': name, 'width': w, 'height': h,
                                   'source': path.name, 'crop': list(crop) if crop else None})
            for c, x1, y1, x2, y2 in lab:
                coco['annotations'].append({'id': len(coco['annotations']) + 1, 'image_id': image_id,
                                            'category_id': int(c), 'bbox': [x1, y1, x2 - x1, y2 - y1],
                                            'area': (x2 - x1) * (y2 - y1), 'iscrowd': 0})
        if n % 100 == 0:
            print('SLICE', n, len(images), stats['tiles'], flush=True)
    stats['tile_boxes_per_source_box'] = round(stats['tile_boxes'] / max(stats['source_boxes'], 1), 3)
    (out / 'annotations/instances_train.json').write_text(json.dumps(coco))
    # Validation: original images, labels and COCO file, unchanged.
    for sub in ['images/val', 'labels/val']:
        link((src / sub).resolve(), out / sub)
    link((src / 'annotations/instances_val.json').resolve(), out / 'annotations/instances_val.json')
    (out / 'data.yaml').write_text(yaml.safe_dump({
        'path': str(out), 'train': 'images/train', 'val': 'images/val',
        'names': {i: n for i, n in enumerate(common.CLASSES)}}, sort_keys=False))
    common.save_json(out / 'manifest.json', {
        'source': str(src), 'settings': sc, 'step': step, 'stats': stats,
        'source_annotation_sha256': common.sha256(src / 'annotations/instances_train.json'),
        'elapsed_seconds': round(time.time() - started, 1), 'command': sys.argv})
    print('SLICED', json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
