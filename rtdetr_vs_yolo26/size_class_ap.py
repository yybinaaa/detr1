#!/usr/bin/env python
"""AP per class and object size, with the GT count of every cell (#126, stage 0c; predictions only, CPU).

    bash rtdetr_vs_yolo26/run.sh size-class-ap --pred A6=A6:42 --pred SQ1=SQ1:42 --pred SQ9=SQ9:42 \
        [--weights best] [--output DIR]

Each --pred is NAME=PATH (a unified-eval predictions file) or NAME=EXP:SEED (that run's eval/<--weights>_predictions
.json); the first is the reference the others are compared with. The size APs that unified_eval.py and the
per-epoch validation report are means over the classes present in a size range. Some ranges hold only one or two
boxes of a class (at a 1280 long side: 2 overlap boxes are small, 1 slag box is large), and that class weighs as much
as porosity's 1600, so those numbers swing by many points between runs. This script reports every class x size cell
with its GT count instead:
  * original pixels, COCO ranges 32^2 / 96^2 (APs / APm / APl of the per-epoch validation);
  * 1280 long side, COCO ranges (unified_eval.py's size_ap_1280);
  * 1280 long side, sqrt(area) bins 8 / 16 / 32 / 96 (the bins of error_breakdown.py and query_trace.py).
Same rules as unified_eval.py (score >= 0.001, at most 300 detections per image, StableCOCOeval, maxDets 100, 101
recall points). Class means over the cells of each COCO range are recomputed from the cells and checked against
COCOeval's own summary numbers. Cells with fewer than --min-gt boxes are marked in the tables.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import common
import unified_eval

COCO_RANGES = (('small', 0, 32 ** 2), ('medium', 32 ** 2, 96 ** 2), ('large', 96 ** 2, 1e10))
SQRT_EDGES = (0, 8, 16, 32, 96, 1e5)
SQRT_BINS = ('<8', '8-16', '16-32', '32-96', '>=96')
SYSTEMS = (('native_coco', '原图像素，COCO 档（逐轮验证的 APs/APm/APl）'),
           ('r1280_coco', '长边 1280，COCO 档（unified_eval 的 size_ap_1280）'),
           ('r1280_sqrt', '长边 1280，√面积分档（同 error_breakdown）'))
SUMMARY_STAT = {'small': 3, 'medium': 4, 'large': 5}  # COCOeval.stats indices


def area_ranges(system):
    if system.endswith('_coco'):
        return [(label, lo, hi) for label, lo, hi in COCO_RANGES]
    return [(label, lo ** 2, hi ** 2) for label, lo, hi in zip(SQRT_BINS, SQRT_EDGES[:-1], SQRT_EDGES[1:])]


def evaluate_ranges(gt, dets, image_ids, ranges):
    """COCOeval over 'all' plus `ranges`; returns (evaluator, labels)."""
    from pycocotools.coco import COCO
    import contextlib
    import copy
    import io
    Evaluator = unified_eval.stable_cocoeval()
    with contextlib.redirect_stdout(io.StringIO()):
        if dets:
            dt = gt.loadRes(copy.deepcopy(dets))
        else:
            dt = COCO()
            dt.dataset = {**copy.deepcopy(gt.dataset), 'annotations': []}
            dt.createIndex()
        ev = Evaluator(gt, dt, 'bbox')
        ev.params.imgIds = sorted(image_ids)
        ev.params.maxDets = [1, 10, 100]
        ev.params.areaRng = [[0, 1e10]] + [[lo, hi] for _, lo, hi in ranges]
        ev.params.areaRngLbl = ['all'] + [label for label, _, _ in ranges]
        ev.evaluate()
        ev.accumulate()
    return ev


def gt_counts(gt, cat_ids, ranges):
    """Non-crowd GT boxes per class and range, by the 'area' field COCOeval filters on (bounds inclusive)."""
    counts = {cat: {label: 0 for label, _, _ in ranges} for cat in cat_ids}
    for ann in gt.dataset['annotations']:
        if ann.get('iscrowd', 0):
            continue
        for label, lo, hi in ranges:
            if lo <= ann['area'] <= hi:
                counts[ann['category_id']][label] += 1
    return counts


def cells(ev, cat_ids, ranges):
    p = ev.params
    m = p.maxDets.index(100)
    iou50 = int(np.flatnonzero(np.isclose(p.iouThrs, .5))[0])
    precision = ev.eval['precision']
    out = {}
    for k, cat in enumerate(cat_ids):
        out[cat] = {}
        for label, _, _ in ranges:
            a = p.areaRngLbl.index(label)
            out[cat][label] = {'ap50_95': unified_eval.mean_valid(precision[:, :, k, a, m]),
                               'ap50': unified_eval.mean_valid(precision[iou50, :, k, a, m])}
    return out


def class_mean(table, cat_ids, label):
    values = [table[c][label]['ap50_95'] for c in cat_ids if table[c][label]['ap50_95'] is not None]
    return float(np.mean(values)) if values else None


def analyse(path, gt_native, cat_ids, image_ids):
    dets, raw, _ = unified_eval.load_predictions(path, image_ids)
    out = {'predictions': str(path), 'detections_scored': len(dets), 'detections_in_file': raw, 'systems': {}}
    gt_1280, dets_1280 = unified_eval.rescaled(gt_native.dataset, dets, unified_eval.SIZE_REFERENCE)
    for system, _ in SYSTEMS:
        gt, d = (gt_native, dets) if system.startswith('native') else (gt_1280, dets_1280)
        ranges = area_ranges(system)
        ev = evaluate_ranges(gt, d, image_ids, ranges)
        table = cells(ev, cat_ids, ranges)
        entry = {'cells': {str(c): v for c, v in table.items()}, 'gt': {str(c): v for c, v in
                                                                       gt_counts(gt, cat_ids, ranges).items()}}
        if system.endswith('_coco'):
            # The class means of the cells must be COCOeval's own size APs (its summary, not ours).
            ref = unified_eval.run_eval(gt, d, img_ids=image_ids)
            check = {}
            for label, index in SUMMARY_STAT.items():
                mine, theirs = class_mean(table, cat_ids, label), float(ref.stats[index])
                theirs = None if theirs < 0 else theirs
                ok = (mine is None and theirs is None) or (mine is not None and theirs is not None
                                                           and abs(mine - theirs) <= 1e-9)
                if not ok:
                    raise SystemExit(f'{path} {system} {label}: class mean {mine} != COCOeval {theirs}')
                check[label] = theirs
            entry['coco_summary'] = check
        out['systems'][system] = entry
    return out


def fmt(x):
    return '—' if x is None else f'{100 * x:.1f}'


def markdown(result, names, min_gt):
    ref = names[0]
    lines = ['# 按类别 × 尺寸的 AP', '',
             f'验证集 {result["images"]} 张，每格是 AP50:95（%），括号里是该格 GT 数；'
             f'GT 少于 {min_gt} 个的格子标 *，这类格子的差值主要是噪声。差值都是相对 {ref}。'
             '规则同 unified_eval.py（score ≥ 0.001、每图最多 300 框、maxDets 100）。生成命令见 size_class_ap.py 开头。', '']
    classes = result['classes']
    for system, title in SYSTEMS:
        labels = [label for label, _, _ in area_ranges(system)]
        lines += [f'## {title}', '']
        head = '| 类别 | 运行 | ' + ' | '.join(labels) + ' |'
        lines += [head, '|' + '---|' * (2 + len(labels))]
        for cat, name in classes.items():
            counts = result['runs'][ref]['systems'][system]['gt'][cat]
            if not any(counts.values()):
                continue
            for run in names:
                row = result['runs'][run]['systems'][system]['cells'][cat]
                base = result['runs'][ref]['systems'][system]['cells'][cat]
                parts = []
                for label in labels:
                    n = counts[label]
                    if not n:
                        parts.append('')
                        continue
                    ap = row[label]['ap50_95']
                    text = f'{fmt(ap)} ({n}){"*" if n < min_gt else ""}'
                    if run != ref and ap is not None and base[label]['ap50_95'] is not None:
                        text += f' {100 * (ap - base[label]["ap50_95"]):+.1f}'
                    parts.append(text)
                lines.append(f'| {name} | {run} | ' + ' | '.join(parts) + ' |')
        if system.endswith('_coco'):
            lines += ['', '类别平均（与 COCOeval 汇总一致）：' + '；'.join(
                f'{run} ' + '/'.join(fmt(result['runs'][run]['systems'][system]['coco_summary'][label])
                                     for label in labels) for run in names), '']
        else:
            lines.append('')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', action='append', required=True, metavar='NAME=PATH|EXP:SEED')
    p.add_argument('--weights', choices=('best', 'last'), default='best', help='for the EXP:SEED form')
    p.add_argument('--output', required=True, help='directory for size_class_ap.json and .md')
    p.add_argument('--annotations', default=str(common.annotation_path('val')))
    p.add_argument('--min-gt', type=int, default=20, help='mark cells with fewer GT boxes')
    a = p.parse_args()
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
        if ':' in value and '/' not in value and not value.endswith('.json'):
            exp, seed = value.split(':', 1)
            path = common.run_dir(exp, int(seed)) / f'eval/{a.weights}_predictions.json'
        else:
            path = common.resolve(value)
        runs[name] = analyse(path, gt, cat_ids, image_ids)
        runs[name]['predictions_sha256'] = common.sha256(path)
        names.append(name)
        print('SIZE_CLASS_AP', name, flush=True)
    result = {'images': len(image_ids), 'classes': {str(c['id']): c['name'] for c in cats}, 'reference': names[0],
              'runs': runs, 'weights_for_exp_seed': a.weights, 'min_gt': a.min_gt,
              'annotations': a.annotations, 'annotations_sha256': common.sha256(a.annotations),
              'split': fingerprint, 'seconds': round(time.time() - started, 1)}
    out = common.resolve(a.output)
    out.mkdir(parents=True, exist_ok=True)
    common.save_json(out / 'size_class_ap.json', result)
    (out / 'size_class_ap.md').write_text(markdown(result, names, a.min_gt))
    print('SIZE_CLASS_AP_DONE', out, flush=True)


if __name__ == '__main__':
    main()
