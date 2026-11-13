#!/usr/bin/env python
"""How much AP a perfect score or a perfect box would add, on existing predictions (U0; CPU only, no model).

    bash rtdetr_vs_yolo26/run.sh oracle-ap --pred A6=A6:42 --pred SQ1=SQ1:42 --pred SQ9=SQ9:42 \
        [--weights best] [--assoc-iou 0.1] --output NEW_DIR

Each --pred is NAME=PATH (a unified-eval predictions file) or NAME=EXP:SEED (that run's eval/<--weights>_predictions
.json). Every GT box is first given at most one detection of its own class: all same-class (detection, GT) pairs in an
image with IoU >= --assoc-iou, taken greedily by IoU (ties: higher score, then lower index), one-to-one. That is the
model's best box for the GT that a better pair has not taken; it ignores the score, so a well-placed box with a low
score is still found. Then each variant changes only the associated detections and is scored like unified_eval.py:

  base        unchanged; must give the AP50:95 of the run's official <weights>_metrics.json (checked to 1e-9)
  score_cls   score + 1: associated boxes rank above every other box, in the model's own order (perfect
              foreground/background separation of the boxes the model already has)
  score_iou   1 + IoU: as score_cls, ranked by how well each box fits its GT (the VFL target)
  box_fine    the GT box for associated boxes with IoU >= 0.5, score unchanged (fine localization only)
  box         the GT box for every associated box, score unchanged
  both        GT box and score + 1

The variants are upper bounds on one model's own boxes, not achievable numbers: score_iou - score_cls is what
IoU-aware ranking among the boxes adds, box - box_fine is what moving boxes from IoU 0.1-0.5 adds, and both is
what is left once only the GT without any nearby box (missed) are wrong. Duplicates and other unassociated boxes
keep their score and box in every variant.

Same rules as unified_eval.py (score >= 0.001, at most 300 detections per image, StableCOCOeval, maxDets 100, 101
recall points). Per variant: AP50:95 / AP50 / AP75 overall and per class in original pixels, and AP50:95 / AP50 per
class x sqrt(area) bin at a 1280 long side (the bins of size_class_ap.py). A coverage table gives, per class and
size bin, how many GT boxes have an associated box, at what IoU, and its score.
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np

import common

VARIANTS = ('base', 'score_cls', 'score_iou', 'box_fine', 'box', 'both')
VARIANT_TEXT = {
    'base': '原样',
    'score_cls': '分数修正：关联框排到最前，保持模型自己的顺序',
    'score_iou': '分数修正：关联框排到最前，按与 GT 的 IoU 排序',
    'box_fine': '框修正：只把 IoU ≥ 0.5 的关联框换成 GT 框',
    'box': '框修正：所有关联框换成 GT 框',
    'both': '分数和框都修正',
}
FINE_IOU = 0.5
SIZE_EDGES = (8, 16, 32, 96)
SIZE_BINS = ('<8', '8-16', '16-32', '32-96', '>=96')
FOCUS = ('porosity', 'slag', 'spatter')
IOU_LEVELS = (0.5, 0.75)


def iou_matrix(dets, gts):
    """IoU of xywh boxes, (len(dets), len(gts)), same definition as pycocotools for non-crowd boxes."""
    d = np.asarray(dets, dtype=float).reshape(-1, 4)
    g = np.asarray(gts, dtype=float).reshape(-1, 4)
    if not len(d) or not len(g):
        return np.zeros((len(d), len(g)))
    dx2, dy2, gx2, gy2 = d[:, 0] + d[:, 2], d[:, 1] + d[:, 3], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]
    w = np.minimum(dx2[:, None], gx2[None]) - np.maximum(d[:, None, 0], g[None, :, 0])
    h = np.minimum(dy2[:, None], gy2[None]) - np.maximum(d[:, None, 1], g[None, :, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    union = (d[:, 2] * d[:, 3])[:, None] + (g[:, 2] * g[:, 3])[None] - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.where(union > 0, inter / union, 0.0)
    return out


def associate(dets, annotations, assoc_iou):
    """-> {detection index: (annotation, IoU)}, one-to-one per image and class, greedy by IoU."""
    by_key = {}
    for i, d in enumerate(dets):
        by_key.setdefault((d['image_id'], d['category_id']), ([], []))[0].append(i)
    for ann in annotations:
        if ann.get('iscrowd', 0):
            continue
        key = (ann['image_id'], ann['category_id'])
        if key in by_key:
            by_key[key][1].append(ann)
    out = {}
    for det_idx, anns in by_key.values():
        if not anns:
            continue
        ious = iou_matrix([dets[i]['bbox'] for i in det_idx], [a['bbox'] for a in anns])
        rows, cols = np.nonzero(ious >= assoc_iou)
        if not rows.size:
            continue
        scores = np.array([dets[det_idx[r]]['score'] for r in rows])
        order = np.lexsort((cols, rows, -scores, -ious[rows, cols]))  # last key is the primary one
        used_d, used_g = set(), set()
        for k in order:
            r, c = int(rows[k]), int(cols[k])
            if r in used_d or c in used_g:
                continue
            used_d.add(r)
            used_g.add(c)
            out[det_idx[r]] = (anns[c], float(ious[r, c]))
    return out


def apply_variant(dets, assoc, variant):
    """A new detection list; only the associated detections change."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    out = []
    for i, d in enumerate(dets):
        d = dict(d, bbox=list(d['bbox']))
        if i in assoc:
            ann, iou = assoc[i]
            if variant in ('score_cls', 'both'):
                d['score'] = 1.0 + d['score']
            elif variant == 'score_iou':
                d['score'] = 1.0 + iou
            if variant in ('box', 'both') or (variant == 'box_fine' and iou >= FINE_IOU):
                d['bbox'] = list(ann['bbox'])
        out.append(d)
    return out


def size_1280(box, image):
    return float(np.sqrt(max(box[2] * box[3], 0.0)) * 1280 / max(image['width'], image['height']))


def size_bin(value):
    return SIZE_BINS[int(np.searchsorted(SIZE_EDGES, value, side='right'))]


def quantile(values, q):
    return float(np.quantile(values, q)) if values else None


def coverage(dets, assoc, dataset):
    """Per class and size bin (error_breakdown.py's bins): GT boxes, associated, IoU >= .5/.75, IoU and score."""
    images = {im['id']: im for im in dataset['images']}
    by_ann = {id(ann): (dets[i]['score'], iou) for i, (ann, iou) in assoc.items()}
    rows = {}
    for ann in dataset['annotations']:
        if ann.get('iscrowd', 0):
            continue
        cat = str(ann['category_id'])
        for b in (size_bin(size_1280(ann['bbox'], images[ann['image_id']])), 'all'):
            rows.setdefault(cat, {}).setdefault(b, []).append(by_ann.get(id(ann)))
    out = {}
    for cat, bins in rows.items():
        out[cat] = {}
        for b, items in bins.items():
            hit = [x for x in items if x is not None]
            ious, scores = [x[1] for x in hit], [x[0] for x in hit]
            out[cat][b] = {'gt': len(items), 'associated': len(hit),
                           **{f'iou_ge_{t}': int(sum(i >= t for i in ious)) for t in IOU_LEVELS},
                           'score_ge_0.5': int(sum(s >= 0.5 for s in scores)),
                           'iou_p50': quantile(ious, .5), 'score_p25': quantile(scores, .25),
                           'score_p50': quantile(scores, .5), 'score_p75': quantile(scores, .75)}
    return out


def native_metrics(ev, cat_ids):
    """Overall and per-class AP50:95 / AP50 / AP75 at area all, maxDets 100, from one COCOeval."""
    import unified_eval
    overall, per_cat = unified_eval.standard_metrics(ev)
    p = ev.params
    a, m = p.areaRngLbl.index('all'), p.maxDets.index(100)
    i75 = int(np.flatnonzero(np.isclose(p.iouThrs, .75))[0])
    precision = ev.eval['precision']
    out = {'all': {'ap50_95': overall['ap50_95'], 'ap50': overall['ap50'],
                   'ap75': unified_eval.mean_valid(precision[i75, :, :, a, m])}}
    for k, cat in enumerate(p.catIds):
        out[str(cat)] = {'ap50_95': per_cat[int(cat)]['ap50_95'], 'ap50': per_cat[int(cat)]['ap50'],
                         'ap75': unified_eval.mean_valid(precision[i75, :, k, a, m])}
    if cat_ids != [int(c) for c in p.catIds]:
        raise ValueError(f'COCOeval categories {p.catIds} != {cat_ids}')
    return out


def official_metrics_path(path):
    path = Path(path)
    if path.name.endswith('_predictions.json'):
        return path.with_name(path.name[:-len('_predictions.json')] + '_metrics.json')
    return None


def check_official(base, path, tolerance=1e-9):
    """Compare the base variant with the run's own unified-eval report, if it is there."""
    metrics = official_metrics_path(path)
    if metrics is None or not metrics.exists():
        return {'file': None, 'status': 'not found'}
    import json
    ref = json.loads(metrics.read_text())
    diffs = {'all': base['all']['ap50_95'] - ref['ap50_95']}
    for name, row in ref.get('per_class', {}).items():
        mine = base[str(row['category_id'])]['ap50_95']
        if mine is not None and row['ap50_95'] is not None:
            diffs[name] = mine - row['ap50_95']
    worst = max(abs(v) for v in diffs.values())
    if worst > tolerance:
        raise SystemExit(f'{path}: base AP differs from {metrics} by {worst:.3g} (> {tolerance}): {diffs}')
    return {'file': str(metrics), 'status': 'ok', 'max_abs_diff': worst}


def analyse(path, gt, cat_ids, image_ids, assoc_iou, variants=VARIANTS):
    import size_class_ap
    import unified_eval
    dets, raw, _ = unified_eval.load_predictions(path, image_ids)
    assoc = associate(dets, gt.dataset['annotations'], assoc_iou)
    ranges = size_class_ap.area_ranges('r1280_sqrt')
    out = {'predictions': str(path), 'detections_in_file': raw, 'detections_scored': len(dets),
           'associated': len(assoc), 'coverage': coverage(dets, assoc, gt.dataset), 'variants': {}}
    for variant in variants:
        started = time.time()
        d = apply_variant(dets, assoc, variant)
        native = native_metrics(unified_eval.run_eval(gt, d, img_ids=image_ids), cat_ids)
        gt_1280, d_1280 = unified_eval.rescaled(gt.dataset, d, unified_eval.SIZE_REFERENCE)
        cells = size_class_ap.cells(size_class_ap.evaluate_ranges(gt_1280, d_1280, image_ids, ranges),
                                    cat_ids, ranges)
        out['variants'][variant] = {'native': native, 'r1280_sqrt': {str(c): v for c, v in cells.items()},
                                    'seconds': round(time.time() - started, 1)}
        print('ORACLE_AP', path.name if hasattr(path, 'name') else path, variant,
              f'{100 * native["all"]["ap50_95"]:.2f}', flush=True)
    if 'base' in out['variants']:
        out['official_check'] = check_official(out['variants']['base']['native'], path)
    return out


def pct(x):
    return '—' if x is None else f'{100 * x:.1f}'


def delta(x, ref):
    return '' if x is None or ref is None else f'{100 * (x - ref):+.1f}'


def markdown(result, names):
    classes = result['classes']
    by_name = {v: k for k, v in classes.items()}
    variants = [v for v in VARIANTS if all(v in result['runs'][n]['variants'] for n in names)]
    others = [v for v in variants if v != 'base']
    lines = ['# 分数修正与框修正的上限（U0）', '',
             f'验证集 {result["images"]} 张。每个 GT 先按 IoU 从高到低一对一关联一个同类预测框（IoU ≥ {result["assoc_iou"]}），'
             '各变体只改关联上的框，其余框原样；规则同 unified_eval.py（score ≥ 0.001、每图最多 300 框、maxDets 100）。'
             '这些是同一模型已有框的上限，不是能达到的数。生成命令见 oracle_ap.py 开头。', '',
             '| 变体 | 含义 |', '|---|---|'] + [f'| {v} | {VARIANT_TEXT[v]} |' for v in variants] + ['']
    lines += ['## AP50:95（原图），括号里是相对 base 的差', '',
              '| 运行 | 类别 | base | ' + ' | '.join(others) + ' |', '|' + '---|' * (3 + len(others))]
    for run in names:
        v = result['runs'][run]['variants']
        for cat, label in [('all', '六类平均')] + [(c, classes[c]) for c in classes]:
            base = v['base']['native'][cat]['ap50_95']
            parts = [f'{pct(v[x]["native"][cat]["ap50_95"])} ({delta(v[x]["native"][cat]["ap50_95"], base)})'
                     for x in others]
            lines.append(f'| {run} | {label} | {pct(base)} | ' + ' | '.join(parts) + ' |')
    lines += ['', '## 三类缺陷的 AP50 / AP75（原图）', '',
              '| 运行 | 类别 | 指标 | base | ' + ' | '.join(others) + ' |', '|' + '---|' * (4 + len(others))]
    for run in names:
        v = result['runs'][run]['variants']
        for name in FOCUS:
            cat = by_name[name]
            for key in ('ap50', 'ap75'):
                base = v['base']['native'][cat][key]
                parts = [f'{pct(v[x]["native"][cat][key])} ({delta(v[x]["native"][cat][key], base)})' for x in others]
                lines.append(f'| {run} | {name} | {key.upper()} | {pct(base)} | ' + ' | '.join(parts) + ' |')
    lines += ['', '## 三类缺陷按尺寸的 AP50:95（长边 1280，√面积分档）', '',
              '每格是 base 的 AP50:95（GT 数），后面依次是各变体相对 base 的差。', '',
              '| 运行 | 类别 | 尺寸 | base (GT) | ' + ' | '.join(others) + ' |', '|' + '---|' * (4 + len(others))]
    for run in names:
        r = result['runs'][run]
        for name in FOCUS:
            cat = by_name[name]
            for b in SIZE_BINS:
                n = r['coverage'].get(cat, {}).get(b, {}).get('gt', 0)
                if not n:
                    continue
                base = r['variants']['base']['r1280_sqrt'][cat][b]['ap50_95']
                parts = [delta(r['variants'][x]['r1280_sqrt'][cat][b]['ap50_95'], base) or '—' for x in others]
                lines.append(f'| {run} | {name} | {b} | {pct(base)} ({n}) | ' + ' | '.join(parts) + ' |')
    lines += ['', '## 关联情况（与分数无关）', '',
              '关联率 = 有关联框的 GT 占比；IoU 列是 IoU ≥ 0.5、≥ 0.75 的 GT 占比；分数是关联框的分数分位数；'
              '“分数 ≥ 0.5” 是关联框里分数不低于 0.5 的 GT 占比（#122 各运行的 F1 最优阈值都是 0.5）。', '',
              '| 运行 | 类别 | 尺寸 | GT | 关联率 | IoU≥0.5 | IoU≥0.75 | IoU 中位数 | 分数 p25 / p50 / p75 | 分数 ≥ 0.5 |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for run in names:
        cov = result['runs'][run]['coverage']
        for name in FOCUS:
            for b in ('all',) + SIZE_BINS:
                c = cov.get(by_name[name], {}).get(b)
                if not c or not c['gt']:
                    continue
                n = c['gt']
                score = ' / '.join('—' if c[k] is None else f'{c[k]:.2f}' for k in ('score_p25', 'score_p50', 'score_p75'))
                iou_mid = '—' if c['iou_p50'] is None else f'{c["iou_p50"]:.2f}'
                lines.append(f'| {run} | {name} | {"全部" if b == "all" else b} | {n} | {100 * c["associated"] / n:.1f}% | '
                             f'{100 * c["iou_ge_0.5"] / n:.1f}% | {100 * c["iou_ge_0.75"] / n:.1f}% | '
                             f'{iou_mid} | {score} | {100 * c["score_ge_0.5"] / n:.1f}% |')
    lines.append('')
    checks = [f'{run} {result["runs"][run].get("official_check", {}).get("status", "—")}' for run in names]
    lines += ['base 与正式指标文件的核对：' + '；'.join(checks), '']
    return '\n'.join(lines)


def resolve_pred(value, weights):
    if ':' in value and '/' not in value and not value.endswith('.json'):
        exp, seed = value.split(':', 1)
        return common.run_dir(exp, int(seed)) / f'eval/{weights}_predictions.json'
    return common.resolve(value)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', action='append', required=True, metavar='NAME=PATH|EXP:SEED')
    p.add_argument('--weights', choices=('best', 'last'), default='best', help='for the EXP:SEED form')
    p.add_argument('--assoc-iou', type=float, default=0.1, help='lowest IoU for a detection to be associated with a GT')
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    p.add_argument('--output', required=True, help='new directory for oracle_ap.json and .md (must not exist)')
    p.add_argument('--annotations', default=str(common.annotation_path('val')))
    a = p.parse_args()
    if 'base' not in a.variants:
        a.variants = ['base'] + a.variants
    out = common.resolve(a.output)
    if out.exists():
        raise SystemExit(f'{out} exists; give a new --output directory')
    started = time.time()
    fingerprint = common.verify_split()
    from pycocotools.coco import COCO
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(a.annotations))
    cats = sorted(gt.loadCats(gt.getCatIds()), key=lambda c: c['id'])
    if [c['name'] for c in cats] != common.CLASSES:
        raise SystemExit(f'Unexpected categories {[c["name"] for c in cats]}')
    cat_ids = [c['id'] for c in cats]
    image_ids = sorted(gt.getImgIds())
    runs, names = {}, []
    for item in a.pred:
        name, sep, value = item.partition('=')
        if not sep or not name or name in runs:
            raise SystemExit(f'--pred {item}: expected a new NAME=PATH|EXP:SEED')
        path = resolve_pred(value, a.weights)
        runs[name] = analyse(path, gt, cat_ids, image_ids, a.assoc_iou, [v for v in VARIANTS if v in a.variants])
        runs[name]['predictions_sha256'] = common.sha256(path)
        names.append(name)
    result = {'images': len(image_ids), 'classes': {str(c['id']): c['name'] for c in cats}, 'runs': runs,
              'names': names, 'assoc_iou': a.assoc_iou, 'fine_iou': FINE_IOU, 'weights_for_exp_seed': a.weights,
              'annotations': a.annotations, 'annotations_sha256': common.sha256(a.annotations),
              'split': fingerprint, 'seconds': round(time.time() - started, 1)}
    out.mkdir(parents=True)
    common.save_json(out / 'oracle_ap.json', result)
    (out / 'oracle_ap.md').write_text(markdown(result, names))
    print('ORACLE_AP_DONE', out, flush=True)


if __name__ == '__main__':
    main()
