"""Sliced inference for tiny defects: the full image plus a grid of overlapping tiles cut from the original.

Why: the originals are 4096x3072 to 5712x4284. Stretched to the 1280 canvas, a pore of median 36 px
shrinks to about 10 px (results/rtdetr_vs_yolo26_nwd_errors_2026-10-28/error_breakdown/error_breakdown.md),
and F4 (a stride-4 level) and N1/N2 (NWD) could not recover what the resize removed. A 2x2 grid with 20%
overlap makes each tile about 0.56 of the image side, so the same pore reaches the network at about 18 px
with the detail of the original. Training already shows the model zoomed crops of that scale
(RandomIoUCrop, p=0.8), only upsampled from the 1280 image.

Merging, per image:
  * classes in tile_classes (default porosity and slag, median 36 px and 117 px in the original): full-image
    and tile detections together, then per-class NMS at merge_iou. A tile detection that touches a tile side
    lying inside the image is dropped first: the object is cut there and appears whole in the neighbouring
    tile, which overlaps by hundreds of pixels;
  * the other classes (overlap, spatter, undercut, weld: hundreds of px, often larger than a tile) come
    from the full image only.
The output is the usual COCO list in original pixels, at most 300 per image, scored by unified_eval.py.
"""
import math

import numpy as np

MAX_DETECTIONS = 300


def tile_windows(width, height, grid, overlap):
    """grid x grid integer windows (x0, y0, x1, y1) covering the image, neighbours sharing `overlap` of a tile.

    Tiles keep the image's aspect ratio, so stretching one to the square canvas distorts it exactly as the
    full image is distorted in training.
    """
    if grid < 1 or not 0 <= overlap < 1:
        raise ValueError('grid must be >= 1 and overlap in [0, 1)')

    def spans(n):
        if grid == 1:
            return [(0, n)]
        size = min(n, math.ceil(n / (grid - (grid - 1) * overlap)))
        step = (n - size) / (grid - 1)
        return [(round(i * step), round(i * step) + size) for i in range(grid)]
    return [(x0, y0, x1, y1) for y0, y1 in spans(height) for x0, x1 in spans(width)]


def touches_inner_side(bbox, window, width, height, margin_x, margin_y):
    """bbox (xywh, original pixels) reaches a window side that is not an image side, within the margin."""
    x, y, w, h = bbox
    x0, y0, x1, y1 = window
    return ((x0 > 0 and x <= x0 + margin_x) or (y0 > 0 and y <= y0 + margin_y)
            or (x1 < width and x + w >= x1 - margin_x) or (y1 < height and y + h >= y1 - margin_y))


def nms(boxes_xywh, scores, iou):
    """Indices kept by greedy NMS, highest score first (ties keep the earlier box)."""
    b = np.asarray(boxes_xywh, dtype=np.float64).reshape(-1, 4)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = x1 + b[:, 2], y1 + b[:, 3]
    area = b[:, 2] * b[:, 3]
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind='stable')
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(int(i))
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        order = rest[inter / np.maximum(area[i] + area[rest] - inter, 1e-12) <= iou]
    return keep


def merge_image(full, tiles, tile_classes, merge_iou, max_detections=MAX_DETECTIONS):
    """One image: full-image detections plus edge-filtered tile detections (COCO dicts, original pixels)."""
    tile_classes = set(tile_classes)
    out = [d for d in full if d['category_id'] not in tile_classes]
    for cls in sorted(tile_classes):
        cand = [d for d in full if d['category_id'] == cls] + [d for d in tiles if d['category_id'] == cls]
        out += [cand[i] for i in nms([d['bbox'] for d in cand], [d['score'] for d in cand], merge_iou)]
    return sorted(out, key=lambda d: -d['score'])[:max_detections]


def merge(full, tiles, windows, sizes, tile_classes, merge_iou, edge_px, canvas):
    """All images.

    full: COCO dicts of the full-image pass. tiles: {tile index: COCO dicts in tile pixels}. windows: tile
    index -> (image_id, window). sizes: image_id -> (width, height). edge_px: the border margin in canvas
    pixels, converted per tile to original pixels.
    """
    per_image = {}
    for t, dets in tiles.items():
        image_id, (x0, y0, x1, y1) = windows[t]
        width, height = sizes[image_id]
        mx, my = edge_px * (x1 - x0) / canvas, edge_px * (y1 - y0) / canvas
        for d in dets:
            bx, by, bw, bh = d['bbox']
            moved = {**d, 'image_id': image_id, 'bbox': [bx + x0, by + y0, bw, bh]}
            if not touches_inner_side(moved['bbox'], (x0, y0, x1, y1), width, height, mx, my):
                per_image.setdefault(image_id, []).append(moved)
    by_image = {}
    for d in full:
        by_image.setdefault(d['image_id'], []).append(d)
    results = []
    for image_id in sizes:
        results += merge_image(by_image.get(image_id, []), per_image.get(image_id, []), tile_classes, merge_iou)
    return results
