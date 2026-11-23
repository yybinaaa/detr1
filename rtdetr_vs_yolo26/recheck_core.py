"""Re-checking weak detections, independent of the detector: the historical SAHI + V4E pipeline and a
CR-style re-check of weak regions on top of whole-image predictions (issue: re-check probe).

V4E (port of PR #47 yolo26_sahi/sahi_v4e.py, historical preliminary-round values in V4E_DEFAULTS):
  1. base SAHI      fixed square tiles (1024, 20% overlap, last tile shifted back inside the image) plus the
                    whole image; candidates kept from first_round.conf, NMS 0.70 inside each view
  2. re-slicing     low-score (0.08 <= s < 0.25) and tile-border (<= 96 px from an inner tile edge,
                    0.10 <= s < 0.50) candidates get a new crop centred on the box; at most 4 per image
     -> V3E         first-round + re-slice candidates with score >= 0.18, class-wise NMS 0.50
  3. weak regions   0.05 <= s < 0.18 candidates not covered by V3E (same-class IoU >= 0.30), clustered per
                    class (IoU >= 0.25 or IoM >= 0.55); at most 2 regions per image
  4. re-check       640 and 1280 square crops around each region; a box is confirmed at score >= 0.10 when it
                    has the class of a weak candidate of the region and IoU >= 0.10 or IoM >= 0.50 with it
     -> V4E         every V3E box, plus confirmed boxes (class-wise NMS 0.50) whose IoU with every
                    same-class box already kept is < 0.50
  run_v4e returns the historical thresholded stages (sahi_base, v3e, v4e: score >= 0.18) and the same
  stages without the 0.18 cut (*_all), which unified_eval.py can score as AP (it keeps score >= 0.001).

CR re-check (run_cr + fuse_cr): the base is the ordinary whole-image prediction list (all scores). Weak
candidates (band[0] <= s < band[1]) not covered by a same-class box with s >= band[1] are clustered like
step 3; at most max_regions regions per image, ranked by their best score. Each region gets one crop per
scale:
  crop.mode square   side crop.sizes[j] original pixels (the historical 640 / 1280);
  crop.mode magnify  the image's own aspect ratio, (W / f, H / f) for f in crop.factors, so a stretch model
                     sees the region f times larger than in whole-image inference with the same distortion.
All re-check boxes (s >= recheck_conf) are stored, and fuse_cr derives every variant afterwards:
  append   the V4E rule on the full base list (confirmed boxes added when IoU < 0.50 with all same-class boxes)
  rescore  a weak candidate matched by a confirmed same-class re-check box (IoU >= match_iou or
           IoM >= match_iom, re-check score >= confirm_conf) gets max(own score, re-check score); no new boxes
  rerank   rescore, and a candidate of a re-checked region with no matching re-check box at all
           (s >= recheck_conf) is multiplied by demote
  refine   rescore, and the candidate's box is replaced by the best confirmed match with IoU >= refine_iou
Regions are ranked once, so the regions used with k < max_regions are the first k (prefix property, tested),
and any subset of scales can be selected without running the detector again.

A detector is any callable ``detector(crops) -> list of (N, 6) arrays``: one array per crop (H, W, C
numpy), rows ``x1, y1, x2, y2, score, class`` in that crop's pixels. Detections here are (N, 7) arrays
x1, y1, x2, y2, score, class, view id in original-image pixels.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

V4E_DEFAULTS = {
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

CR_DEFAULTS = {
    'band': [0.05, 0.18], 'covered_iou': 0.30, 'cluster_iou': 0.25, 'cluster_iom': 0.55, 'merge_px': 192,
    'max_regions': 4, 'crop': {'mode': 'square', 'sizes': [640, 1280]},
    'view_nms_iou': 0.70, 'max_det': 1000,
    'recheck_conf': 0.05, 'confirm_conf': 0.10, 'match_iou': 0.10, 'match_iom': 0.50,
    'confirmed_nms_iou': 0.50, 'append_iou': 0.50, 'demote': 0.5, 'refine_iou': 0.30,
}

FUSIONS = ('append', 'rescore', 'rerank', 'refine')
V4E_STAGES = ('sahi_base', 'v3e', 'v4e', 'sahi_base_all', 'v3e_all', 'v4e_all')


def merged(defaults, overrides=None):
    """defaults updated by overrides; nested dicts are updated one level deep, except 'crop', which is replaced."""
    cfg = copy.deepcopy(defaults)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict) and key != 'crop':
            cfg[key].update(copy.deepcopy(value))
        else:
            cfg[key] = copy.deepcopy(value)
    return cfg


def check_cr(cfg):
    lo, hi = cfg['band']
    if not 0 <= lo < hi <= 1:
        raise ValueError(f'band must satisfy 0 <= lo < hi <= 1, got {cfg["band"]}')
    if cfg['max_regions'] < 1:
        raise ValueError('max_regions must be >= 1')
    crop = cfg['crop']
    if crop['mode'] == 'square':
        if not crop.get('sizes') or min(crop['sizes']) < 32:
            raise ValueError(f'square crop sizes must be >= 32 px, got {crop.get("sizes")}')
    elif crop['mode'] == 'magnify':
        if not crop.get('factors') or min(crop['factors']) <= 1:
            raise ValueError(f'magnify factors must be > 1, got {crop.get("factors")}')
    else:
        raise ValueError(f'crop.mode must be square or magnify, got {crop["mode"]}')
    return cfg


def n_scales(cfg):
    crop = cfg['crop']
    return len(crop['sizes'] if crop['mode'] == 'square' else crop['factors'])


@dataclass
class View:
    """One crop sent to the detector, in original-image pixels."""
    id: int
    kind: str  # tile | full | reslice | recheck_<size> | cr
    x0: int
    y0: int
    w: int
    h: int
    region: int | None = None
    scale: int | None = None
    inner_edges: dict = field(default_factory=dict)  # side -> coordinate of tile edges inside the image

    def as_dict(self):
        return {'id': self.id, 'kind': self.kind, 'xywh': [self.x0, self.y0, self.w, self.h],
                'region': self.region, 'scale': self.scale}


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


def centred_crop(cx, cy, cw, ch, width, height):
    """cw x ch crop centred on (cx, cy), shifted back inside the image; shrinks only if the image is smaller."""
    w, h = min(int(round(cw)), width), min(int(round(ch)), height)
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

def empty(cols=7):
    return np.zeros((0, cols), dtype=float)


def nms_keep(dets, iou_threshold):
    """Indices kept by class-wise greedy NMS (suppress IoU > threshold), highest score first.

    Memory is linear in the number of boxes (one row of IoUs at a time), so pools of several thousand
    boxes from 20+ views stay cheap. Ties keep the earlier row.
    """
    if len(dets) == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(-dets[:, 4], kind='stable')
    keep = []
    for cls in np.unique(dets[:, 5]):
        idx = order[dets[order, 5] == cls]
        b = dets[idx, :4]
        area = _areas(b)
        alive = np.arange(len(idx))
        while alive.size:
            i, rest = alive[0], alive[1:]
            keep.append(idx[i])
            if not rest.size:
                break
            lt = np.maximum(b[i, :2], b[rest, :2])
            rb = np.minimum(b[i, 2:4], b[rest, 2:4])
            wh = np.clip(rb - lt, 0, None)
            inter = wh[:, 0] * wh[:, 1]
            union = area[i] + area[rest] - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
            alive = rest[iou <= iou_threshold]
    keep = np.asarray(keep, dtype=int)
    return keep[np.argsort(-dets[keep, 4], kind='stable')]


def nms(dets, iou_threshold):
    """Class-wise greedy NMS; returns the kept rows sorted by score (descending)."""
    return dets[nms_keep(dets, iou_threshold)]


class Timer:
    """Detector calls and seconds per view kind (wall clock around the detector call)."""

    def __init__(self):
        self.calls, self.seconds = {}, {}

    def add(self, kind, crops, seconds):
        self.calls[kind] = self.calls.get(kind, 0) + crops
        self.seconds[kind] = self.seconds.get(kind, 0.0) + seconds

    def as_dict(self):
        return {'crops': dict(self.calls), 'seconds': {k: round(v, 4) for k, v in self.seconds.items()}}


def run_views(detector, image, views, conf, view_nms_iou, max_det, batch=1, timer=None):
    """Run the detector on each view; threshold, NMS inside the view, then shift to image pixels."""
    out = []
    by_shape = {}
    for view in views:
        by_shape.setdefault((view.w, view.h), []).append(view)
    for group in by_shape.values():
        for start in range(0, len(group), batch):
            chunk = group[start:start + batch]
            crops = [image[v.y0:v.y0 + v.h, v.x0:v.x0 + v.w] for v in chunk]
            t0 = time.perf_counter()
            raws = detector(crops)
            if timer is not None:
                timer.add(chunk[0].kind, len(chunk), time.perf_counter() - t0)
            if len(raws) != len(chunk):
                raise RuntimeError(f'detector returned {len(raws)} arrays for {len(chunk)} crops')
            for view, raw in zip(chunk, raws):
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


def append_new(base, confirmed, confirmed_nms_iou, append_iou):
    """Keep every base box; add a confirmed box only if its IoU with all same-class boxes (base and boxes
    added before it) is below the limit. base and confirmed are (N, 7) arrays."""
    confirmed = nms(confirmed, confirmed_nms_iou)
    kept, added = base, 0
    for det in confirmed:
        same = kept[kept[:, 5] == det[5]]
        if len(same) and (box_iou(det[:4], same[:, :4])[0] >= append_iou).any():
            continue
        kept = np.concatenate([kept, det[None, :kept.shape[1]]])
        added += 1
    return kept, added


# ----------------------------------------------------------------------------- V4E stage 1: base SAHI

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


# ----------------------------------------------------------------------------- V4E stage 2: re-slicing

def reslice_views(first, views, width, height, cfg, next_id):
    """New crops centred on low-score and tile-border candidates (highest priority first)."""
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
        x0, y0, w, h = centred_crop(cx, cy, rc['size'], rc['size'], width, height)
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


# ----------------------------------------------------------------------------- weak regions (V4E step 3, CR)

def cluster_weak(dets, weak, cluster_iou, cluster_iom):
    """Greedy same-class clustering of the rows `weak` (indices into dets, any order) by score; each
    cluster is a list of indices whose first entry is the representative (highest score)."""
    weak = np.asarray(weak, dtype=int)
    weak = weak[np.argsort(-dets[weak, 4], kind='stable')]
    clusters = []
    for i in weak:
        for members in clusters:
            rep = members[0]
            if dets[rep, 5] != dets[i, 5]:
                continue
            if box_iou(dets[rep, :4], dets[i, :4])[0, 0] >= cluster_iou or \
                    box_iom(dets[rep, :4], dets[i, :4])[0, 0] >= cluster_iom:
                members.append(int(i))
                break
        else:
            clusters.append([int(i)])
    return clusters


def choose_regions(dets, clusters, priorities, merge_px, max_regions):
    """Rank clusters by priority; a cluster whose representative centre lies within merge_px of a chosen
    region joins it (class-agnostic), otherwise it becomes a region while fewer than max_regions exist."""
    ranked = sorted(zip(priorities, range(len(clusters))), key=lambda t: (-t[0], t[1]))
    chosen = []
    for priority, c in ranked:
        rep = dets[clusters[c][0]]
        center = ((rep[0] + rep[2]) / 2.0, (rep[1] + rep[3]) / 2.0)
        near = next((r for r in chosen if np.hypot(center[0] - r['center'][0], center[1] - r['center'][1])
                     <= merge_px), None)
        if near is not None:
            near['members'] += clusters[c]
            near['merged_classes'] = sorted(set(near['merged_classes']) | {int(rep[5])})
            continue
        if len(chosen) < max_regions:
            chosen.append({'priority': float(priority), 'center': center, 'class': int(rep[5]),
                           'max_score': float(rep[4]), 'members': list(clusters[c]),
                           'merged_classes': [int(rep[5])]})
    return chosen


def weak_regions(pool, v3e, cfg):
    """V4E step 3: clusters of weak candidates that V3E does not cover, ranked and limited per image."""
    wc = cfg['weak']
    weak = np.flatnonzero((pool[:, 4] >= wc['score'][0]) & (pool[:, 4] < wc['score'][1]))
    if len(weak) and len(v3e):
        iou = box_iou(pool[weak, :4], v3e[:, :4])
        same = pool[weak, 5][:, None] == v3e[:, 5][None, :]
        weak = weak[~((iou >= wc['covered_iou']) & same).any(axis=1)]
    clusters = cluster_weak(pool, weak, wc['cluster_iou'], wc['cluster_iom'])
    priorities = []
    for members in clusters:
        support = len({int(pool[m, 6]) for m in members})
        priorities.append(pool[members[0], 4] + wc['support_bonus'] * min(wc['support_cap'], support - 1))
    regions = choose_regions(pool, clusters, priorities, wc['merge_px'], wc['max_regions'])
    for r in regions:
        r['views'] = len({int(pool[m, 6]) for m in r['members']})
        r['rows'] = pool[r['members']]
    return regions


# ----------------------------------------------------------------------------- V4E stage 4 and the pipeline

def recheck_views(regions, width, height, cfg, next_id):
    views = []
    for index, region in enumerate(regions):
        for size in cfg['recheck']['sizes']:
            x0, y0, w, h = centred_crop(*region['center'], size, size, width, height)
            views.append(View(next_id + len(views), f'recheck_{size}', x0, y0, w, h, region=index))
    return views


def confirm(recheck, regions, views, cfg):
    """Re-check boxes that agree with a weak candidate of their own region (class and position)."""
    rc = cfg['recheck']
    by_id = {v.id: v for v in views}
    kept = []
    for det in recheck[recheck[:, 4] >= rc['confirm_conf']]:
        rows = regions[by_id[int(det[6])].region]['rows']
        rows = rows[rows[:, 5] == det[5]]
        if len(rows) == 0:
            continue
        iou = box_iou(det[:4], rows[:, :4])[0]
        iom = box_iom(det[:4], rows[:, :4])[0]
        if ((iou >= rc['match_iou']) | (iom >= rc['match_iom'])).any():
            kept.append(det)
    return np.stack(kept) if kept else empty()


def run_v4e(detector, image, cfg=None, batch=1):
    """Full V4E pipeline on one image (H, W, C). Returns the stages (V4E_STAGES) and a per-image trace."""
    cfg = merged(V4E_DEFAULTS, cfg)
    height, width = image.shape[:2]
    fr = cfg['first_round']
    timer = Timer()
    run_kw = dict(conf=fr['conf'], view_nms_iou=fr['view_nms_iou'], max_det=fr['max_det'], batch=batch,
                  timer=timer)
    vc = cfg['v3e']

    views = base_views(width, height, cfg)
    first = run_views(detector, image, views, **run_kw)
    reslices, priorities = [], []
    if cfg['reslice']['enabled']:
        reslices, priorities = reslice_views(first, views, width, height, cfg, len(views))
    views += reslices
    pool = np.concatenate([first, run_views(detector, image, reslices, **run_kw)]) if reslices else first
    stages = {'sahi_base_all': nms(first, vc['nms_iou']), 'v3e_all': nms(pool, vc['nms_iou'])}
    stages['sahi_base'] = stages['sahi_base_all'][stages['sahi_base_all'][:, 4] >= vc['conf']]
    stages['v3e'] = stages['v3e_all'][stages['v3e_all'][:, 4] >= vc['conf']]

    regions, added, added_all = [], 0, 0
    stages['v4e'], stages['v4e_all'] = stages['v3e'], stages['v3e_all']
    if cfg['weak']['enabled']:
        regions = weak_regions(pool, stages['v3e'], cfg)
        rviews = recheck_views(regions, width, height, cfg, len(views))
        views += rviews
        if rviews:
            recheck = run_views(detector, image, rviews, conf=cfg['recheck']['conf'],
                                view_nms_iou=fr['view_nms_iou'], max_det=fr['max_det'], batch=batch, timer=timer)
            confirmed = confirm(recheck, regions, views, cfg)
            fc = cfg['final']
            stages['v4e'], added = append_new(stages['v3e'], confirmed, fc['confirmed_nms_iou'], fc['append_iou'])
            stages['v4e_all'], added_all = append_new(stages['v3e_all'], confirmed, fc['confirmed_nms_iou'],
                                                      fc['append_iou'])
    trace = {
        'width': width, 'height': height, 'views': [v.as_dict() for v in views],
        'base_views': sum(v.kind in ('tile', 'full') for v in views), 'reslices': len(reslices),
        'reslice_priorities': priorities,
        'regions': [{'class': r['class'], 'priority': round(r['priority'], 4), 'max_score': round(r['max_score'], 4),
                     'views': r['views'], 'center': [round(c, 1) for c in r['center']],
                     'merged_classes': r['merged_classes']} for r in regions],
        'first_round_candidates': int(len(first)), 'pool_candidates': int(len(pool)),
        'boxes': {s: int(len(stages[s])) for s in V4E_STAGES}, 'v4e_added': added, 'v4e_all_added': added_all,
        'timing': timer.as_dict(),
    }
    return stages, trace


# ----------------------------------------------------------------------------- CR re-check

def cr_regions(base, cfg):
    """Weak regions of a whole-image prediction list (N, >= 6). Returns (member_region (N,), regions)."""
    lo, hi = cfg['band']
    member = np.full(len(base), -1, dtype=int)
    weak = np.flatnonzero((base[:, 4] >= lo) & (base[:, 4] < hi))
    confident = np.flatnonzero(base[:, 4] >= hi)
    if len(weak) and len(confident):
        iou = box_iou(base[weak, :4], base[confident, :4])
        same = base[weak, 5][:, None] == base[confident, 5][None, :]
        weak = weak[~((iou >= cfg['covered_iou']) & same).any(axis=1)]
    clusters = cluster_weak(base, weak, cfg['cluster_iou'], cfg['cluster_iom'])
    priorities = [float(base[c[0], 4]) for c in clusters]
    regions = choose_regions(base, clusters, priorities, cfg['merge_px'], cfg['max_regions'])
    for r_index, r in enumerate(regions):
        member[r['members']] = r_index
    return member, regions


def cr_views(regions, width, height, cfg):
    crop = cfg['crop']
    views = []
    for r_index, region in enumerate(regions):
        if crop['mode'] == 'square':
            shapes = [(s, s) for s in crop['sizes']]
        else:
            shapes = [(width / f, height / f) for f in crop['factors']]
        for j, (cw, ch) in enumerate(shapes):
            x0, y0, w, h = centred_crop(*region['center'], cw, ch, width, height)
            views.append(View(len(views), 'cr', x0, y0, w, h, region=r_index, scale=j))
    return views


def views_array(views):
    """(V, 7) int array: id, region, scale, x0, y0, w, h."""
    if not views:
        return np.zeros((0, 7), dtype=np.int64)
    return np.asarray([[v.id, v.region, v.scale, v.x0, v.y0, v.w, v.h] for v in views], dtype=np.int64)


def run_cr(detector, image, base, cfg, batch=1):
    """CR re-check of one image. base: (N, >= 6) whole-image detections in original pixels (all scores).

    Returns {'member_region': (N,), 'regions': (R, 5) priority, cx, cy, class, max_score,
    'views': (V, 7), 'recheck': (M, 7) boxes with s >= recheck_conf} and a trace."""
    cfg = check_cr(merged(CR_DEFAULTS, cfg))
    height, width = image.shape[:2]
    base = np.asarray(base, dtype=float)
    if base.size == 0:
        base = empty(6)
    member, regions = cr_regions(base, cfg)
    views = cr_views(regions, width, height, cfg)
    timer = Timer()
    recheck = run_views(detector, image, views, conf=cfg['recheck_conf'], view_nms_iou=cfg['view_nms_iou'],
                        max_det=cfg['max_det'], batch=batch, timer=timer) if views else empty()
    region_rows = np.asarray([[r['priority'], r['center'][0], r['center'][1], r['class'], r['max_score']]
                              for r in regions], dtype=float).reshape(-1, 5)
    trace = {'regions': len(regions), 'members': int((member >= 0).sum()), 'views': len(views),
             'recheck_boxes': int(len(recheck)), 'timing': timer.as_dict()}
    return {'member_region': member, 'regions': region_rows, 'views': views_array(views), 'recheck': recheck}, trace


def fuse_cr(base, member_region, views, recheck, fusion, k, scales, cfg):
    """One CR variant of one image: regions 0..k-1 and the listed scale indices.

    base: (N, >= 6) whole-image detections, member_region / views / recheck as returned by run_cr.
    Returns ((N', 6) detections, number of re-check views the variant uses)."""
    if fusion not in FUSIONS:
        raise ValueError(f'fusion must be one of {FUSIONS}, got {fusion}')
    cfg = merged(CR_DEFAULTS, cfg)
    base = np.asarray(base, dtype=float).reshape(-1, np.shape(base)[1] if np.size(base) else 6)[:, :6]
    out = base.copy()
    member_region = np.asarray(member_region, dtype=int)
    views = np.asarray(views, dtype=np.int64).reshape(-1, 7)
    use = (views[:, 1] < k) & np.isin(views[:, 2], list(scales))
    n_views = int(use.sum())
    region_of_view = {int(v[0]): int(v[1]) for v in views[use]}
    used_regions = set(region_of_view.values())
    recheck = np.asarray(recheck, dtype=float).reshape(-1, 7)
    rows = recheck[np.isin(recheck[:, 6], list(region_of_view))] if region_of_view else empty()
    rows_region = np.asarray([region_of_view[int(v)] for v in rows[:, 6]], dtype=int)
    members = [i for i in np.flatnonzero(member_region >= 0) if member_region[i] in used_regions]

    def matches(box, cand):
        iou = box_iou(box, cand[:, :4])[0]
        iom = box_iom(box, cand[:, :4])[0]
        return iou, (iou >= cfg['match_iou']) | (iom >= cfg['match_iom'])

    if fusion == 'append':
        confirmed = []
        for row, region in zip(rows, rows_region):
            if row[4] < cfg['confirm_conf']:
                continue
            cand = [i for i in members if member_region[i] == region and base[i, 5] == row[5]]
            if cand and matches(row[:4], base[cand])[1].any():
                confirmed.append(row)
        if confirmed:
            padded = np.concatenate([out, np.full((len(out), 1), -1.0)], axis=1)
            out = append_new(padded, np.stack(confirmed), cfg['confirmed_nms_iou'], cfg['append_iou'])[0][:, :6]
        return out, n_views

    for i in members:
        cand = rows[(rows_region == member_region[i]) & (rows[:, 5] == base[i, 5])]
        if len(cand):
            iou, match = matches(base[i, :4], cand)
            match &= cand[:, 4] >= cfg['recheck_conf']
            confirmed = match & (cand[:, 4] >= cfg['confirm_conf'])
        else:
            match = confirmed = np.zeros(0, dtype=bool)
        if confirmed.any():
            out[i, 4] = max(out[i, 4], float(cand[confirmed, 4].max()))
            if fusion == 'refine':
                ok = confirmed & (iou >= cfg['refine_iou'])
                if ok.any():
                    best = np.flatnonzero(ok)[np.argmax(cand[ok, 4])]
                    out[i, :4] = cand[best, :4]
        elif fusion == 'rerank' and not match.any():
            out[i, 4] *= cfg['demote']
    return out, n_views
