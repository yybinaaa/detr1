#!/usr/bin/env python
"""Per-IoU-threshold AP, five-class AP, weld+undercut merged AP and a GT-class confusion table.

Each --pred is NAME=PATH (a unified-eval predictions file) or NAME=EXP:SEED (that run's
eval/last_predictions.json). Names sharing the part before '/' form a group (e.g. R50/s42,
R50/s43 -> R50) and are reported as mean ± sample std over the group.

  * AP at each IoU threshold 0.50:0.05:0.95 from the same StableCOCOeval PR table as
    unified_eval.py (101 recall points, maxDets=100, area=all, unweighted class mean), for the
    six classes, the five defect classes (without weld = acceptable weld) and each class;
  * weld+undercut merged: both GT and detections relabelled to one class, duplicate detections
    of the merged class suppressed at IoU >= 0.7 (keep the higher score), then AP50:95/AP50/AP75;
    the gap to the separate classes is what weld <-> undercut labelling costs;
  * confusion: for every GT box, the class of the highest-scoring detection with IoU >= 0.5 to it
    (any class), once over all detections and once at score >= --conf; no overlap = 'missed'.

  python iou_breakdown.py --pred R50/s42=A6:42 --pred YOLO26-n/s42=<run>/eval/last_predictions.json \
      --output <dir>
"""
import argparse
import contextlib
import copy
import csv
import io
import json
from pathlib import Path

import numpy as np

import common
from unified_eval import load_predictions, mean_valid, run_eval

IOUS = [round(0.5 + 0.05 * i, 2) for i in range(10)]
DEFECTS = [c for c in common.CLASSES if c != 'weld']
MERGE = ('weld', 'undercut')
DEDUP_IOU = 0.7


def box_iou(a, b):
    """COCO xywh arrays [N,4], [M,4] -> [N,M]."""
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def resolve_pred(value):
    if ':' in value and '/' not in value and not value.endswith('.json'):
        exp, seed = value.split(':', 1)
        return common.run_dir(exp, int(seed)) / 'eval/last_predictions.json'
    return common.resolve(value)


def per_iou(ev, cat_index):
    p = ev.params
    prec = ev.eval['precision'][:, :, :, p.areaRngLbl.index('all'), p.maxDets.index(100)]
    names = {c: i for i, c in enumerate(cat_index)}
    out = {'six': [mean_valid(prec[t]) for t in range(len(IOUS))],
           'five': [mean_valid(prec[t][:, [names[c] for c in DEFECTS]]) for t in range(len(IOUS))]}
    for c in common.CLASSES:
        out[c] = [mean_valid(prec[t, :, names[c]]) for t in range(len(IOUS))]
    if not np.allclose(p.iouThrs, IOUS):
        raise ValueError(f'Unexpected IoU thresholds {p.iouThrs}')
    return out


def merged_ap(gt_data, dets, ids):
    from pycocotools.coco import COCO
    cats = {c['name']: c['id'] for c in gt_data['categories']}
    keep = {cats[c] for c in MERGE}
    data = copy.deepcopy(gt_data)
    data['annotations'] = [{**a, 'category_id': 1} for a in data['annotations'] if a['category_id'] in keep]
    data['categories'] = [{'id': 1, 'name': '+'.join(MERGE)}]
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = data
        gt.createIndex()
    by_image = {}
    for d in dets:
        if d['category_id'] in keep:
            by_image.setdefault(d['image_id'], []).append({**d, 'category_id': 1})
    merged, removed = [], 0
    for items in by_image.values():
        items.sort(key=lambda d: -d['score'])
        boxes = np.array([d['bbox'] for d in items], float)
        m = box_iou(boxes, boxes)
        alive = np.ones(len(items), bool)
        for i in range(len(items)):
            if alive[i]:
                later = np.arange(len(items)) > i
                drop = later & alive & (m[i] >= DEDUP_IOU)
                removed += int(drop.sum())
                alive &= ~drop
        merged += [d for d, ok in zip(items, alive) if ok]
    ev = run_eval(gt, merged, img_ids=ids)
    return {'ap50_95': float(ev.stats[0]), 'ap50': float(ev.stats[1]), 'ap75': float(ev.stats[2]),
            'duplicates_removed': removed}


def confusion(gt_data, dets, conf):
    names = {c['id']: c['name'] for c in gt_data['categories']}
    det_by_image = {}
    for d in dets:
        det_by_image.setdefault(d['image_id'], []).append(d)
    table = {f'any': {}, f'score>={conf}': {}}
    for key in table:
        table[key] = {g: {p: 0 for p in common.CLASSES + ['missed']} for g in common.CLASSES}
    gt_by_image = {}
    for a in gt_data['annotations']:
        if not a.get('iscrowd', 0):
            gt_by_image.setdefault(a['image_id'], []).append(a)
    for image_id, gts in gt_by_image.items():
        ds = det_by_image.get(image_id, [])
        g = np.array([a['bbox'] for a in gts], float)
        if ds:
            m = box_iou(g, np.array([d['bbox'] for d in ds], float))
            scores = np.array([d['score'] for d in ds])
        for i, a in enumerate(gts):
            gname = names[a['category_id']]
            for key, threshold in [('any', 0.0), (f'score>={conf}', conf)]:
                if ds:
                    ok = (m[i] >= 0.5) & (scores >= threshold)
                    if ok.any():
                        j = int(np.where(ok, scores, -1).argmax())
                        table[key][gname][names[ds[j]['category_id']]] += 1
                        continue
                table[key][gname]['missed'] += 1
    return table


def analyse(path, gt, gt_data):
    ids = sorted(gt.getImgIds())
    dets, _, ids = load_predictions(path, ids)
    ev = run_eval(gt, dets, img_ids=ids)
    cat_index = [c['name'] for c in sorted(gt.loadCats(ev.params.catIds), key=lambda c: c['id'])]
    curves = per_iou(ev, cat_index)
    summary = {'six_ap50_95': mean_valid(ev.eval['precision'][:, :, :, 0, ev.params.maxDets.index(100)]),
               'five_ap50_95': float(np.mean(curves['five'])),
               'separate_' + '+'.join(MERGE): {c: float(np.mean(curves[c])) for c in MERGE}}
    if not np.isclose(summary['six_ap50_95'], ev.stats[0], atol=1e-12):
        raise ValueError('per-IoU table disagrees with the COCO summary')
    return {'predictions': str(path), 'per_iou': curves, 'summary': summary,
            'merged': merged_ap(gt_data, dets, ids)}


def stat(values):
    v = np.array([x for x in values if x is not None], float)
    if not v.size:
        return None, None
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else None)


def fmt(mean, std):
    if mean is None:
        return '—'
    return f'{mean * 100:.2f}' + (f' ± {std * 100:.2f}' if std is not None else '')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', action='append', required=True, metavar='NAME=PATH|EXP:SEED')
    p.add_argument('--output', required=True)
    p.add_argument('--conf', type=float, default=0.3, help='score threshold for the second confusion table')
    a = p.parse_args()
    common.verify_split()
    from pycocotools.coco import COCO
    annotations = common.annotation_path('val')
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotations))
    gt_data = json.loads(Path(annotations).read_text())
    if [c['name'] for c in sorted(gt_data['categories'], key=lambda c: c['id'])] != common.CLASSES:
        raise SystemExit('Unexpected categories')
    runs, groups = {}, {}
    for item in a.pred:
        name, value = item.split('=', 1)
        if name in runs:
            raise SystemExit(f'duplicate --pred name {name}')
        path = resolve_pred(value)
        runs[name] = analyse(path, gt, gt_data)
        dets, _, _ = load_predictions(path, sorted(gt.getImgIds()))
        runs[name]['confusion'] = confusion(gt_data, dets, a.conf)
        groups.setdefault(name.split('/', 1)[0], []).append(name)
        print('IOU_BREAKDOWN', name, json.dumps({k: v for k, v in runs[name]['summary'].items() if k.endswith('ap50_95')}),
              flush=True)
    out = common.resolve(a.output)  # relative to the server root, as compare_cases.py; run.sh runs from rtdetr_vs_yolo26/
    out.mkdir(parents=True, exist_ok=True)
    rows, md = [], ['# 逐 IoU 阈值 AP、五类 AP 与 weld/undercut 混淆', '',
                    f'验证集 {len(gt.getImgIds())} 张；weld 为合格焊缝，五类 = 去掉 weld 的缺陷类；'
                    '数值为百分点，组内 mean ± 样本标准差。', '']
    for scope in ['six', 'five'] + common.CLASSES:
        md += [f'## {scope}', '', '| 组 | n | ' + ' | '.join(f'{t:.2f}' for t in IOUS) + ' | 50:95 |',
               '|---|---|' + '---|' * (len(IOUS) + 1)]
        for g, names in groups.items():
            cells = []
            for t in range(len(IOUS)):
                m, s = stat([runs[n]['per_iou'][scope][t] for n in names])
                cells.append(fmt(m, s))
                rows.append({'group': g, 'scope': scope, 'iou': IOUS[t], 'mean': m, 'std': s, 'n': len(names)})
            m, s = stat([np.mean([x for x in runs[n]['per_iou'][scope] if x is not None]) for n in names])
            rows.append({'group': g, 'scope': scope, 'iou': '50:95', 'mean': m, 'std': s, 'n': len(names)})
            md.append(f'| {g} | {len(names)} | ' + ' | '.join(cells) + f' | {fmt(m, s)} |')
        md.append('')
    md += ['## weld + undercut 合并为一类', '',
           f'合并后同类重复框按 IoU ≥ {DEDUP_IOU} 去重。差值 = 合并 AP − 两类分开 AP 的均值，越大说明两类互混越多。', '',
           '| 运行 | weld AP | undercut AP | 分开均值 | 合并 AP50:95 | 差值 | 合并 AP50 | 合并 AP75 |', '|---|---|---|---|---|---|---|---|']
    for n, r in runs.items():
        sep = r['summary']['separate_' + '+'.join(MERGE)]
        mean_sep = np.mean([sep[c] for c in MERGE])
        mg = r['merged']
        md.append(f"| {n} | {sep['weld'] * 100:.2f} | {sep['undercut'] * 100:.2f} | {mean_sep * 100:.2f} | "
                  f"{mg['ap50_95'] * 100:.2f} | {(mg['ap50_95'] - mean_sep) * 100:+.2f} | {mg['ap50'] * 100:.2f} | "
                  f"{mg['ap75'] * 100:.2f} |")
    md += ['', f'## 混淆表（GT 行 → 与其 IoU ≥ 0.5 的最高分检测类别，score ≥ {a.conf}）', '']
    for n, r in runs.items():
        table = r['confusion'][f'score>={a.conf}']
        md += [f'### {n}', '', '| GT \\ 预测 | ' + ' | '.join(common.CLASSES + ['missed']) + ' |',
               '|---|' + '---|' * (len(common.CLASSES) + 1)]
        for g in common.CLASSES:
            md.append(f'| {g} | ' + ' | '.join(str(table[g][c]) for c in common.CLASSES + ['missed']) + ' |')
        md.append('')
    (out / 'iou_breakdown.md').write_text('\n'.join(md) + '\n')
    with open(out / 'iou_breakdown.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['group', 'scope', 'iou', 'n', 'mean', 'std'])
        writer.writeheader()
        writer.writerows(rows)
    common.save_json(out / 'iou_breakdown.json', {
        'runs': runs, 'groups': groups, 'iou_thresholds': IOUS, 'defect_classes': DEFECTS, 'merged_classes': MERGE,
        'dedup_iou': DEDUP_IOU, 'confusion_conf': a.conf, 'annotations': str(annotations),
        'annotations_sha256': common.sha256(annotations),
        'definition': 'AP from StableCOCOeval precision[T,R,K,area=all,maxDets=100], 101 recall points, '
                      'unweighted mean over valid classes'})
    print('IOU_BREAKDOWN_DONE', out / 'iou_breakdown.md')


if __name__ == '__main__':
    main()
