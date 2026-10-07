#!/usr/bin/env python
"""Tiny synthetic weld dataset with the server's layout, for CPU checks without the real data.

    python tests/make_fake_dataset.py /tmp/fake_root && DETR_ROOT=/tmp/fake_root python gt_selfcheck.py --mode coco

Images are 4:3 and 3:4 at a few resolutions; boxes include very elongated ones (aspect > 10)
and one image has more boxes than RT-DETR has queries is NOT created (keeps the check exact).
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']
SIZES = [(640, 480), (480, 640), (800, 600), (1024, 768)]
REPO = Path(__file__).resolve().parents[2]


def make(root, n_train=12, n_val=8, seed=0):
    rng = random.Random(seed)
    data = root / 'data/weld_only'
    for split, count in [('train', n_train), ('val', n_val)]:
        (data / 'images' / split).mkdir(parents=True, exist_ok=True)
        (data / 'labels' / split).mkdir(parents=True, exist_ok=True)
        images, anns = [], []
        for i in range(count):
            w, h = SIZES[i % len(SIZES)]
            name = f'{split}_{i:03d}.jpg'
            pixels = np.random.default_rng(seed * 1000 + i + (0 if split == 'train' else 500)).integers(0, 255, (h, w, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(data / 'images' / split / name, quality=90)
            image_id = i + (0 if split == 'train' else 10000)
            images.append({'id': image_id, 'file_name': name, 'width': w, 'height': h})
            lines = []
            for k in range(rng.randint(1, 8)):
                cls = rng.randrange(len(CLASSES))
                if cls in (4, 5):  # undercut / weld: thin and long
                    bw, bh = rng.uniform(0.4, 0.9) * w, rng.uniform(0.01, 0.04) * h
                else:
                    bw, bh = rng.uniform(0.02, 0.3) * w, rng.uniform(0.02, 0.3) * h
                x, y = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
                x, y, bw, bh = [round(v, 2) for v in (x, y, bw, bh)]
                anns.append({'id': len(anns) + 1, 'image_id': image_id, 'category_id': cls,
                             'bbox': [x, y, bw, bh], 'area': bw * bh, 'iscrowd': 0})
                lines.append(f'{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}')
            (data / 'labels' / split / name.replace('.jpg', '.txt')).write_text('\n'.join(lines) + '\n')
        (data / 'annotations').mkdir(exist_ok=True)
        (data / 'annotations' / f'instances_{split}.json').write_text(json.dumps({
            'images': images, 'annotations': anns,
            'categories': [{'id': i, 'name': n} for i, n in enumerate(CLASSES)]}))
    (data / 'data.yaml').write_text(f'path: {data}\ntrain: images/train\nval: images/val\nnames:\n' +
                                    ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    link = root / 'rtdetr_pytorch'
    if not link.exists():
        link.symlink_to(REPO / 'rtdetr_pytorch')


if __name__ == '__main__':
    make(Path(sys.argv[1]))
    print('FAKE_ROOT', sys.argv[1])
