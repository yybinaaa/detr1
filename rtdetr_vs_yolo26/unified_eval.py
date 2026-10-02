#!/usr/bin/env python
"""Unified COCO evaluation for both model families (doc 3.4 and 5.1).

Input: COCO-format detections in original-image pixels, either a plain results list or
{"ids": [...], "results": [...]} as written by the trainers. Every model goes through the same
rules: score >= 0.001, at most 300 detections per image, pycocotools (StableCOCOeval) on the
frozen validation annotations.

Reported:
  * AP50:95 / AP50 / AP75 (standard COCO, maxDets=100) and AP50:95 with maxDets=300;
  * per-class AP50:95 and AP50 with the number of validation boxes per class;
  * AP_S / AP_M / AP_L after rescaling GT and detections to a 1280 long side (doc 5.1);
  * working points per class and overall: recall at precision 0.9 and miss rate at 1 FPPI (IoU 0.5).

--fast computes only the 12 standard COCO numbers (used for per-epoch validation); it scores
the images listed in the file's "ids", so smoke runs on a subset also work.
"""
import argparse
import contextlib
import copy
import importlib.util
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

import common

SCORE_THRESHOLD = 0.001
MAX_DETECTIONS = 300
SIZE_REFERENCE = 1280


def stable_cocoeval():
    path = common.REPO / 'rtdetr_pytorch/src/data/coco/stable_coco_eval.py'
    spec = importlib.util.spec_from_file_location('stable_coco_eval', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.StableCOCOeval


def load_predictions(path, image_ids, subset=False):
    data = json.loads(Path(path).read_text())
    ids = None
    if isinstance(data, dict):
        ids, results = data.get('ids'), data['results']
        if subset and ids is not None:
            image_ids = sorted(set(ids))
        elif ids is not None:
            missing = sorted(set(image_ids) - set(ids))
            extra = sorted(set(ids) - set(image_ids))
            if missing or extra:
                raise SystemExit(f'Prediction file covers the wrong images: missing {missing[:5]}, extra {extra[:5]}')
    else:
        results = data
    by_image = {}
    for r in results:
        if r['score'] >= SCORE_THRESHOLD:
            by_image.setdefault(r['image_id'], []).append(r)
    unknown = sorted(set(by_image) - set(image_ids))
    if unknown:
        raise SystemExit(f'Detections for images outside the validation set: {unknown[:5]}')
    kept = []
    for dets in by_image.values():
        kept.extend(sorted(dets, key=lambda r: -r['score'])[:MAX_DETECTIONS])
    for r in kept:
        assert all(math.isfinite(v) for v in r['bbox']) and r['bbox'][2] >= 0 and r['bbox'][3] >= 0, r
    return kept, len(results), image_ids


def run_eval(gt, dets, max_dets=(1, 10, 100), img_ids=None, quiet=True):
    Evaluator = stable_cocoeval()
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext():
        if dets:
            dt = gt.loadRes(copy.deepcopy(dets))
        else:
            dt = COCO()
            dt.dataset = {**copy.deepcopy(gt.dataset), 'annotations': []}
            dt.createIndex()
        ev = Evaluator(gt, dt, 'bbox')
        ev.params.imgIds = sorted(img_ids if img_ids is not None else gt.getImgIds())
        ev.params.maxDets = list(max_dets)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev


def mean_valid(x):
    x = x[x > -1]
    return float(x.mean()) if x.size else float('nan')


def rescaled(gt_dataset, dets, reference):
    """GT and detections in a coordinate system whose long side is `reference` pixels."""
    factor = {im['id']: reference / max(im['width'], im['height']) for im in gt_dataset['images']}
    data = copy.deepcopy(gt_dataset)
    for im in data['images']:
        f = factor[im['id']]
        im['width'], im['height'] = im['width'] * f, im['height'] * f
    for ann in data['annotations']:
        f = factor[ann['image_id']]
        ann['bbox'] = [v * f for v in ann['bbox']]
        ann['area'] = ann['bbox'][2] * ann['bbox'][3]
        ann.pop('segmentation', None)
    scaled = []
    for d in dets:
        f = factor[d['image_id']]
        scaled.append({**d, 'bbox': [v * f for v in d['bbox']]})
    gt = COCO()
    gt.dataset = data
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    return gt, scaled


def working_points(ev, gt, cat_ids):
    """Recall at precision 0.9 (from the COCO PR curve) and miss rate at 1 false positive per image,
    both at IoU 0.5, area 'all', maxDets 100."""
    p = ev.params
    t = int(np.where(np.isclose(p.iouThrs, 0.5))[0][0])
    a = p.areaRngLbl.index('all')
    m = len(p.maxDets) - 1
    precision = ev.eval['precision']  # [T, R, K, A, M]
    n_images = len(p.imgIds)
    a_rng = p.areaRng[a]
    pooled = {'scores': [], 'tp': [], 'n_gt': 0}
    out = {}
    for k, cat in enumerate(cat_ids):
        pr = precision[t, :, k, a, m]
        ok = np.where(pr >= 0.9)[0]
        recall_p90 = float(p.recThrs[ok.max()]) if ok.size else 0.0
        scores, tp, n_gt = [], [], 0
        for e in ev.evalImgs:
            if e is None or e['category_id'] != cat or e['aRng'] != a_rng or e['maxDet'] != p.maxDets[m]:
                continue
            n_gt += int(np.sum(~np.asarray(e['gtIgnore'], dtype=bool)))
            keep = ~np.asarray(e['dtIgnore'][t], dtype=bool)
            scores.extend(np.asarray(e['dtScores'])[keep].tolist())
            tp.extend((np.asarray(e['dtMatches'][t])[keep] > 0).tolist())
        out[cat] = {'recall_at_p90': recall_p90, **miss_rate_at_fppi(scores, tp, n_gt, n_images)}
        pooled['scores'] += scores
        pooled['tp'] += tp
        pooled['n_gt'] += n_gt
    overall = miss_rate_at_fppi(pooled['scores'], pooled['tp'], pooled['n_gt'], n_images)
    return out, overall


def miss_rate_at_fppi(scores, tp, n_gt, n_images, fppi=1.0):
    if n_gt == 0:
        return {'miss_rate_at_fppi1': float('nan'), 'score_at_fppi1': None}
    order = np.argsort(-np.asarray(scores, dtype=float), kind='mergesort')
    tp = np.asarray(tp, dtype=bool)[order]
    scores = np.asarray(scores, dtype=float)[order]
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(~tp)
    ok = np.where(cum_fp / n_images <= fppi)[0]
    if not ok.size:
        return {'miss_rate_at_fppi1': 1.0, 'score_at_fppi1': None}
    i = ok.max()
    return {'miss_rate_at_fppi1': float(1 - cum_tp[i] / n_gt), 'score_at_fppi1': float(scores[i])}


def evaluate(predictions, annotations, fast=False):
    started = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotations))
    # --fast (per-epoch validation) may score a smoke subset named by the file's "ids";
    # the full report always requires every validation image.
    dets, raw_count, image_ids = load_predictions(predictions, sorted(gt.getImgIds()), subset=fast)
    ev = run_eval(gt, dets, img_ids=image_ids)
    stats = [float(x) for x in ev.stats]
    assert len(stats) == 12 and all(math.isfinite(x) for x in stats)
    report = {'metrics': stats, 'images': len(image_ids)}
    if fast:
        return report
    cats = sorted(gt.loadCats(gt.getCatIds()), key=lambda c: c['id'])
    names = [c['name'] for c in cats]
    if names != common.CLASSES:
        raise SystemExit(f'Unexpected categories {names}')
    cat_ids = [c['id'] for c in cats]
    gt_boxes = {c: sum(1 for x in gt.loadAnns(gt.getAnnIds(catIds=[c])) if not x.get('iscrowd', 0)) for c in cat_ids}
    precision = ev.eval['precision']
    a, m = ev.params.areaRngLbl.index('all'), len(ev.params.maxDets) - 1
    t50 = int(np.where(np.isclose(ev.params.iouThrs, 0.5))[0][0])
    wp, overall_wp = working_points(ev, gt, cat_ids)
    per_class = {}
    for k, (cat, name) in enumerate(zip(cat_ids, names)):
        per_class[name] = {'category_id': cat, 'val_boxes': gt_boxes[cat],
                           'ap50_95': mean_valid(precision[:, :, k, a, m]),
                           'ap50': mean_valid(precision[t50, :, k, a, m]), **wp[cat]}
    ev300 = run_eval(gt, dets, max_dets=(1, 10, MAX_DETECTIONS))
    sgt, sdets = rescaled(gt.dataset, dets, SIZE_REFERENCE)
    evs = run_eval(sgt, sdets)
    size_counts = {}
    for label, (lo, hi) in zip(['small', 'medium', 'large'], [(0, 32 ** 2), (32 ** 2, 96 ** 2), (96 ** 2, 1e10)]):
        size_counts[label] = sum(1 for x in sgt.dataset['annotations'] if lo <= x['area'] < hi and not x.get('iscrowd', 0))
    report.update({
        'ap50_95': stats[0], 'ap50': stats[1], 'ap75': stats[2],
        # pycocotools' summary is hard-wired to maxDets=100, so read the PR table directly
        'ap50_95_maxdet300': mean_valid(ev300.eval['precision'][:, :, :, a, ev300.params.maxDets.index(MAX_DETECTIONS)]),
        'size_ap_1280': {'small': float(evs.stats[3]), 'medium': float(evs.stats[4]), 'large': float(evs.stats[5]),
                         'val_boxes': size_counts,
                         'definition': 'GT and detections rescaled per image to a 1280-pixel long side, then COCO '
                                       'area thresholds 32^2 / 96^2'},
        'per_class': per_class,
        'worst_class': min(per_class, key=lambda n: per_class[n]['ap50_95']),
        'working_point_overall': overall_wp,
        'settings': {'score_threshold': SCORE_THRESHOLD, 'max_detections_per_image': MAX_DETECTIONS,
                     'coco_summary_max_dets': 100, 'evaluator': 'pycocotools 2.x via StableCOCOeval',
                     'coordinates': 'original image pixels'},
        'detections_in_file': raw_count, 'detections_scored': len(dets),
        'annotations': str(annotations), 'annotations_sha256': common.sha256(annotations),
        'predictions': str(predictions), 'elapsed_seconds': time.time() - started,
    })
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--predictions', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--annotations', default=str(common.annotation_path('val')))
    p.add_argument('--fast', action='store_true')
    a = p.parse_args()
    report = evaluate(a.predictions, a.annotations, a.fast)
    out = Path(a.output)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    os.replace(tmp, out)
    summary = {k: report[k] for k in ['images', 'ap50_95', 'ap50', 'ap75'] if k in report} or \
        {'images': report['images'], 'ap50_95': report['metrics'][0]}
    print('UNIFIED_COCO', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
