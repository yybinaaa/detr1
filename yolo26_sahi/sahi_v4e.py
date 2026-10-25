"""SAHI + adaptive re-slicing + V4E dual-scale re-check, independent of the detector.

Stages (parameters in config.yaml, defaults below are the historical preliminary-round values):

  1. base SAHI      fixed 1024 tiles (20% overlap, step 819, last tile shifted back inside the image)
                    plus one whole-image view; candidates kept from score 0.05, NMS 0.70 inside each view
  2. re-slicing     low-score (0.08 <= s < 0.25) and tile-border (<= 96 px from an inner tile edge,
                    0.10 <= s < 0.50) candidates get a new 1024 crop centred on the box; at most 4 per image
     -> V3E         first-round + re-slice candidates with score >= 0.18, class-wise NMS 0.50
  3. weak regions   0.05 <= s < 0.18 candidates not covered by V3E (same-class IoU < 0.30), clustered per
                    class (IoU >= 0.25 or IoM >= 0.55); at most 2 regions per image
  4. re-check       640 and 1280 crops around each region, both run at the model's input size; a box is
                    confirmed at score >= 0.10 when it has the class of a weak candidate in the region and
                    IoU >= 0.10 or IoM >= 0.50 with it; either view is enough
     -> V4E         all V3E boxes, plus confirmed boxes (class-wise NMS 0.50) whose IoU with every same-class
                    box already kept is < 0.50

A detector is any callable ``detector(crops) -> list of (N, 6) arrays``: one array per crop, rows
``x1, y1, x2, y2, score, class`` in that crop's pixels. Thresholds, view NMS and offsets are applied here,
so the same pipeline runs with YOLO26 (predict.py) or a fake detector (tests).

The historical script and a later standalone re-implementation differ in clustering and region
de-duplication. This file follows the descriptions given for the historical script: greedy clustering
against each cluster's representative (highest-score member) and crop de-duplication by start
offsets within 192 px on both axes. Region merging by centre distance is class-agnostic here and the
merged region keeps the weak candidates of both clusters (the historical behaviour is not documented).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

DEFAULTS = {
    'tile': {'size': 1024, 'overlap': 0.20, 'full_image': True},
    'first_round': {'conf': 0.05, 'view_nms_iou': 0.70, 'max_det': 1000},
    'reslice': {
        'enabled': True, 'low_score': [0.08, 0.25], 'border_score': [0.10, 0.50], 'border_px': 96,
        'border_priority': 2.0, 'low_priority': 1.0, 'dedupe_px': 192, 'max_per_image': 4, 'size': 1024,
    },
    'v3e': {'conf': 0.18, 'nms_iou': 0.50},
    'weak': {
        'enabled': True, 'score': [0.05, 0.18], 'covered_iou': 0.30, 'cluster_iou': 0.25, 'cluster_iom': 0.55,
        'support_bonus': 0.025, 'support_cap': 3, 'merge_px': 192, 'max_regions': 2,
    },
    'recheck': {
        'sizes': [640, 1280], 'conf': 0.05, 'confirm_conf': 0.10, 'match_iou': 0.10, 'match_iom': 0.50,
    },
    'final': {'confirmed_nms_iou': 0.50, 'append_iou': 0.50},
}


def merged_config(overrides=None):
    cfg = copy.deepcopy(DEFAULTS)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and key in cfg:
            cfg[key].update(value)
        else:
            cfg[key] = value
    return cfg


@dataclass
class View:
    """One crop sent to the detector, in original-image pixels."""
    id: int
    kind: str  # tile | full | reslice | recheck_<size>
    x0: int
    y0: int
    w: int
    h: int
    region: int | None = None
    inner_edges: dict = field(default_factory=dict)  # side -> coordinate of tile edges inside the image

    def as_dict(self):
        return {'id': self.id, 'kind': self.kind, 'xywh': [self.x0, self.y0, self.w, self.h], 'region': self.region}


# ----------------------------------------------------------------------------- geometry

def grid_starts(length, size, step):
    """Tile starts along one axis; the last tile is shifted back so it ends at the image edge."""
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, step))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def tile_step(size, overlap):
    return int(size * (1.0 - overlap))  # 1024, 0.20 -> 819


def centred_crop(cx, cy, size, width, height):
    """Square crop centred on (cx, cy), shifted back inside the image; shrinks only if the image is smaller."""
    w, h = min(size, width), min(size, height)
    x0 = int(round(cx - w / 2.0))
    y0 = int(round(cy - h / 2.0))
    x0 = min(max(x0, 0), width - w)
    y0 = min(max(y0, 0), height - h)
    return x0, y0, w, h


def _areas(b):
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def _intersection(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    wh = np.clip(rb - lt, 0, None)
    return wh[..., 0] * wh[..., 1], _areas(a), _areas(b)


def box_iou(a, b):
    inter, aa, ab = _intersection(a, b)
    union = aa[:, None] + ab[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def box_iom(a, b):
    """Intersection over the smaller box: finds boxes of different size where one contains the other."""
    inter, aa, ab = _intersection(a, b)
    small = np.minimum(aa[:, None], ab[None, :])
    return np.where(small > 0, inter / np.maximum(small, 1e-12), 0.0)


# ----------------------------------------------------------------------------- detections
# Detections are (N, 7) float arrays: x1, y1, x2, y2, score, class, view id (original-image pixels).

def empty():
    return np.zeros((0, 7), dtype=float)


def nms(dets, iou_threshold):
    """Class-wise greedy NMS; returns the kept rows sorted by score (descending)."""
    if len(dets) == 0:
        return dets[:0]
    order = np.argsort(-dets[:, 4], kind='stable')
    dets = dets[order]
    keep = np.ones(len(dets), dtype=bool)
    iou = box_iou(dets[:, :4], dets[:, :4])
    same = dets[:, 5][:, None] == dets[:, 5][None, :]
    for i in range(len(dets)):
        if not keep[i]:
            continue
        suppress = (iou[i] > iou_threshold) & same[i]
        suppress[: i + 1] = False
        keep &= ~suppress
    return dets[keep]


def run_views(detector, image, views, conf, view_nms_iou, max_det, batch=4):
    """Run the detector on each view; threshold, NMS inside the view, then shift to image pixels."""
    out = []
    # Batches hold crops of one shape, so letterbox padding matches single-image inference.
    by_shape = {}
    for view in views:
        by_shape.setdefault((view.w, view.h), []).append(view)
    for group in by_shape.values():
        for start in range(0, len(group), batch):
            chunk = group[start:start + batch]
            crops = [image[v.y0:v.y0 + v.h, v.x0:v.x0 + v.w] for v in chunk]
            for view, raw in zip(chunk, detector(crops)):
                raw = np.asarray(raw, dtype=float).reshape(-1, 6)
                raw = raw[raw[:, 4] >= conf]
                if len(raw) == 0:
                    continue
                dets = np.concatenate([raw, np.full((len(raw), 1), view.id, dtype=float)], axis=1)
                dets = nms(dets, view_nms_iou)[:max_det]
                dets[:, [0, 2]] += view.x0
                dets[:, [1, 3]] += view.y0
                out.append(dets)
    return np.concatenate(out) if out else empty()


# ----------------------------------------------------------------------------- stage 1: base SAHI

def base_views(width, height, cfg):
    size, step = cfg['tile']['size'], tile_step(cfg['tile']['size'], cfg['tile']['overlap'])
    views = []
    for y0 in grid_starts(height, size, step):
        for x0 in grid_starts(width, size, step):
            w, h = min(size, width), min(size, height)
            inner = {}
            if x0 > 0:
                inner['left'] = x0
            if x0 + w < width:
                inner['right'] = x0 + w
            if y0 > 0:
                inner['top'] = y0
            if y0 + h < height:
                inner['bottom'] = y0 + h
            views.append(View(len(views), 'tile', x0, y0, w, h, inner_edges=inner))
    if cfg['tile']['full_image']:
        views.append(View(len(views), 'full', 0, 0, width, height))
    return views


def inner_edge_distance(box, view):
    """Distance in pixels from a box to the nearest tile edge that lies inside the image (inf if none)."""
    x1, y1, x2, y2 = box[:4]
    gaps = []
    edges = view.inner_edges
    if 'left' in edges:
        gaps.append(x1 - edges['left'])
    if 'right' in edges:
        gaps.append(edges['right'] - x2)
    if 'top' in edges:
        gaps.append(y1 - edges['top'])
    if 'bottom' in edges:
        gaps.append(edges['bottom'] - y2)
    return min(gaps) if gaps else float('inf')


# ----------------------------------------------------------------------------- stage 2: re-slicing

def reslice_views(first, views, width, height, cfg, next_id):
    """New 1024 crops centred on low-score and tile-border candidates (highest priority first)."""
    rc = cfg['reslice']
    by_id = {v.id: v for v in views}
    fixed_starts = {(v.x0, v.y0) for v in views if v.kind == 'tile'}
    proposals = []
    for det in first:
        score, view = det[4], by_id[int(det[6])]
        priority = None
        if view.kind == 'tile' and rc['border_score'][0] <= score < rc['border_score'][1] \
                and inner_edge_distance(det, view) <= rc['border_px']:
            priority = rc['border_priority'] + score
        elif rc['low_score'][0] <= score < rc['low_score'][1]:
            priority = rc['low_priority'] + score
        if priority is None:
            continue
        cx, cy = (det[0] + det[2]) / 2.0, (det[1] + det[3]) / 2.0
        x0, y0, w, h = centred_crop(cx, cy, rc['size'], width, height)
        if (x0, y0) in fixed_starts:
            continue
        proposals.append((priority, x0, y0, w, h))
    proposals.sort(key=lambda p: -p[0])
    chosen = []
    for priority, x0, y0, w, h in proposals:
        if any(abs(x0 - c[1]) <= rc['dedupe_px'] and abs(y0 - c[2]) <= rc['dedupe_px'] for c in chosen):
            continue
        chosen.append((priority, x0, y0, w, h))
        if len(chosen) >= rc['max_per_image']:
            break
    return [View(next_id + i, 'reslice', x0, y0, w, h) for i, (_, x0, y0, w, h) in enumerate(chosen)], \
        [round(p[0], 4) for p in chosen]


# ----------------------------------------------------------------------------- stage 3: weak regions

def weak_regions(pool, v3e, cfg):
    """Clusters of weak candidates that V3E does not cover, ranked and limited per image."""
    wc = cfg['weak']
    weak = pool[(pool[:, 4] >= wc['score'][0]) & (pool[:, 4] < wc['score'][1])]
    if len(weak) and len(v3e):
        iou = box_iou(weak[:, :4], v3e[:, :4])
        same = weak[:, 5][:, None] == v3e[:, 5][None, :]
        weak = weak[~((iou >= wc['covered_iou']) & same).any(axis=1)]
    weak = weak[np.argsort(-weak[:, 4], kind='stable')]
    clusters = []  # each: list of rows; row 0 is the representative (highest score)
    for det in weak:
        for members in clusters:
            rep = members[0]
            if rep[5] != det[5]:
                continue
            if box_iou(rep[:4], det[:4])[0, 0] >= wc['cluster_iou'] or box_iom(rep[:4], det[:4])[0, 0] >= wc['cluster_iom']:
                members.append(det)
                break
        else:
            clusters.append([det])
    regions = []
    for members in clusters:
        rep = members[0]
        support = len({int(m[6]) for m in members})
        regions.append({
            'priority': float(rep[4] + wc['support_bonus'] * min(wc['support_cap'], support - 1)),
            'center': ((rep[0] + rep[2]) / 2.0, (rep[1] + rep[3]) / 2.0),
            'class': int(rep[5]), 'max_score': float(rep[4]), 'views': support,
            'members': np.stack(members),
        })
    regions.sort(key=lambda r: -r['priority'])
    chosen = []
    for region in regions:
        near = next((c for c in chosen if np.hypot(region['center'][0] - c['center'][0],
                                                     region['center'][1] - c['center'][1]) <= wc['merge_px']), None)
        if near is not None:
            near['members'] = np.concatenate([near['members'], region['members']])
            near['merged_classes'] = sorted(set(near.get('merged_classes', [near['class']])) | {region['class']})
            continue
        if len(chosen) < wc['max_regions']:
            chosen.append(region)
    return chosen


# ----------------------------------------------------------------------------- stage 4: re-check and merge

def recheck_views(regions, width, height, cfg, next_id):
    views = []
    for index, region in enumerate(regions):
        for size in cfg['recheck']['sizes']:
            x0, y0, w, h = centred_crop(*region['center'], size, width, height)
            views.append(View(next_id + len(views), f'recheck_{size}', x0, y0, w, h, region=index))
    return views


def confirm(recheck, regions, views, cfg):
    """Re-check boxes that agree with a weak candidate of their own region (class and position)."""
    rc = cfg['recheck']
    by_id = {v.id: v for v in views}
    kept = []
    for det in recheck[recheck[:, 4] >= rc['confirm_conf']]:
        members = regions[by_id[int(det[6])].region]['members']
        members = members[members[:, 5] == det[5]]
        if len(members) == 0:
            continue
        iou = box_iou(det[:4], members[:, :4])[0]
        iom = box_iom(det[:4], members[:, :4])[0]
        if ((iou >= rc['match_iou']) | (iom >= rc['match_iom'])).any():
            kept.append(det)
    return np.stack(kept) if kept else empty()


def append_new(base, confirmed, cfg):
    """Keep every base box; add a confirmed box only if its IoU with all same-class boxes is below the limit."""
    confirmed = nms(confirmed, cfg['final']['confirmed_nms_iou'])
    final, added = list(base), []
    for det in confirmed:
        same = [b for b in final if b[5] == det[5]]
        if same and (box_iou(det[:4], np.stack(same)[:, :4])[0] >= cfg['final']['append_iou']).any():
            continue
        final.append(det)
        added.append(det)
    return (np.stack(final) if final else empty()), len(added)


def run(detector, image, cfg=None, batch=4):
    """Full pipeline on one BGR/RGB image (H, W, C). Returns the three stages and a per-image trace."""
    cfg = merged_config(cfg)
    height, width = image.shape[:2]
    fr = cfg['first_round']
    run_kw = dict(conf=fr['conf'], view_nms_iou=fr['view_nms_iou'], max_det=fr['max_det'], batch=batch)

    views = base_views(width, height, cfg)
    first = run_views(detector, image, views, **run_kw)
    base = nms(first[first[:, 4] >= cfg['v3e']['conf']], cfg['v3e']['nms_iou'])

    reslices, priorities = ([], [])
    if cfg['reslice']['enabled']:
        reslices, priorities = reslice_views(first, views, width, height, cfg, len(views))
    views += reslices
    pool = np.concatenate([first, run_views(detector, image, reslices, **run_kw)]) if reslices else first
    v3e = nms(pool[pool[:, 4] >= cfg['v3e']['conf']], cfg['v3e']['nms_iou'])

    regions, added = [], 0
    v4e = v3e
    if cfg['weak']['enabled']:
        regions = weak_regions(pool, v3e, cfg)
        rviews = recheck_views(regions, width, height, cfg, len(views))
        views += rviews
        if rviews:
            recheck = run_views(detector, image, rviews, conf=cfg['recheck']['conf'],
                                view_nms_iou=fr['view_nms_iou'], max_det=fr['max_det'], batch=batch)
            v4e, added = append_new(v3e, confirm(recheck, regions, views, cfg), cfg)

    trace = {
        'width': width, 'height': height, 'views': [v.as_dict() for v in views],
        'base_views': sum(v.kind in ('tile', 'full') for v in views), 'reslices': len(reslices),
        'reslice_priorities': priorities,
        'regions': [{'class': r['class'], 'priority': round(r['priority'], 4), 'max_score': round(r['max_score'], 4),
                     'views': r['views'], 'center': [round(c, 1) for c in r['center']],
                     'merged_classes': r.get('merged_classes')} for r in regions],
        'first_round_candidates': int(len(first)), 'pool_candidates': int(len(pool)),
        'boxes': {'sahi_base': int(len(base)), 'v3e': int(len(v3e)), 'v4e': int(len(v4e))}, 'v4e_added': added,
    }
    return {'sahi_base': base, 'v3e': v3e, 'v4e': v4e}, trace
