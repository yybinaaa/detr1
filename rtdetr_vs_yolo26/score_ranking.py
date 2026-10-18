#!/usr/bin/env python
"""How the correct boxes of a class rank against its false alarms at IoU 0.5 (CPU only).

Each --pred is GROUP/NAME=PATH (a unified-eval predictions file) or GROUP/NAME=EXP:SEED (that run's
eval/<--weights>_predictions.json). The matching is the one behind AP50 in unified_eval.py
(StableCOCOeval, IoU 0.5, area all, maxDets 100, 101 recall points): every kept detection of a class
is a TP or an FP, and the AP50 recomputed here must equal the COCO table. No score threshold. Per
class in --classes:

  * AP50, GT boxes, kept detections, the highest recall reached;
  * precision at recall 0.2 / 0.4 / 0.6 / 0.8 (the interpolated COCO curve);
  * TP-FP AUC: the chance that a random TP scores above a random FP of the class (ties count half);
    it does not depend on how a model calibrates its scores;
  * TP and FP score quantiles; FP kinds with the labels of error_breakdown.py (dup / grouped / loc /
    cls / bg), how many of each score above the median TP, and AP50 with that kind removed, i.e.
    what that kind of false alarm costs;
  * GT boxes matched by every run: median rank fraction (0 = the class's top detection) and median
    number of FPs that outrank them, so runs are compared on the same boxes.

gt_ranks.csv lists every GT box of the classes per run: matched or not, the matched detection's
score, IoU, rank fraction and the FPs above it, or for an unmatched box its best same-class IoU.

  python score_ranking.py --pred D2/s42=<D2 run>/eval/best_predictions.json --pred R50/s42=A6:42 \
      --output <dir>
"""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path

import numpy as np

import common
import error_breakdown as eb
from unified_eval import load_predictions, run_eval

FP_KINDS = ['dup', 'grouped', 'loc', 'cls', 'bg']
RECALLS = [0.2, 0.4, 0.6, 0.8]
QUANTILES = [10, 25, 50, 75, 90]


def fp_kind(det, gts):
    """error_breakdown.py's label for a detection that matched no GT box."""
    same = [g for g in gts if g['category_id'] == det['category_id']]
    if any(eb.iou(det['bbox'], g['bbox']) >= eb.MATCH_IOU for g in same):
        return 'dup'
    if sum(eb.is_grouping(det, g) for g in same) >= 2:
        return 'grouped'
    if any(eb.iou(det['bbox'], g['bbox']) >= eb.LOC_IOU for g in same):
        return 'loc'
    if any(g['category_id'] != det['category_id'] and eb.iou(det['bbox'], g['bbox']) >= eb.MATCH_IOU for g in gts):
        return 'cls'
    return 'bg'


def coco_ap(scores, tp, n_gt, rec_thrs):
    """StableCOCOeval.accumulate for one class and one IoU -> (AP, interpolated precision at rec_thrs).
    Detections must be in COCO's concatenation order (image by image) for ties to break the same way."""
    q = np.zeros(len(rec_thrs))
    if not n_gt:
        return None, q
    order = np.argsort(-np.asarray(scores, float), kind='mergesort')
    tp = np.asarray(tp, bool)[order]
    tp_sum = np.cumsum(tp).astype(float)
    fp_sum = np.cumsum(~tp).astype(float)
    if tp.size:
        rc = tp_sum / n_gt
        pr = np.maximum.accumulate((tp_sum / (fp_sum + tp_sum + np.spacing(1)))[::-1])[::-1]
        idx = np.searchsorted(rc, rec_thrs, side='left')
        ok = idx < tp.size
        q[ok] = pr[idx[ok]]
    return float(q.mean()), q


def auc(tp_scores, fp_scores):
    if not tp_scores or not fp_scores:
        return None
    fp = np.sort(np.asarray(fp_scores, float))
    s = np.asarray(tp_scores, float)
    below = np.searchsorted(fp, s, side='left')
    ties = np.searchsorted(fp, s, side='right') - below
    return float(np.mean((below + 0.5 * ties) / fp.size))


def quantiles(values):
    return {q: float(np.percentile(values, q)) for q in QUANTILES} if values else {}


def analyse(path, gt, classes):
    """-> per-class summary, per-GT rows."""
    ids = sorted(gt.getImgIds())
    dets, _, ids = load_predictions(path, ids)
    ev = run_eval(gt, dets, img_ids=ids)
    p = ev.params
    t = int(np.where(np.isclose(p.iouThrs, 0.5))[0][0])
    a = p.areaRngLbl.index('all')
    m = p.maxDets.index(100)
    cat_ids = {c['name']: c['id'] for c in gt.loadCats(p.catIds)}
    summary, gt_rows = {}, []
    for name in classes:
        cat = cat_ids[name]
        rows, gts = [], []  # detections in COCO order: dict(score, tp, kind, id); GT: (gt id, image id, dt id)
        for e in ev.evalImgs:
            if e is None or e['category_id'] != cat or e['aRng'] != p.areaRng[a] or e['maxDet'] != p.maxDets[m]:
                continue
            image_gts = ev.cocoGt.imgToAnns[e['image_id']]
            for j, dt_id in enumerate(e['dtIds'][:p.maxDets[m]]):
                if e['dtIgnore'][t][j]:
                    continue
                hit = e['dtMatches'][t][j] > 0
                rows.append({'id': dt_id, 'score': e['dtScores'][j], 'tp': hit,
                             'kind': 'tp' if hit else fp_kind(ev.cocoDt.anns[dt_id], image_gts)})
            gts += [(g, e['image_id'], int(e['gtMatches'][t][j])) for j, g in enumerate(e['gtIds'])
                    if not e['gtIgnore'][j]]
        n_gt = len(gts)
        scores = [r['score'] for r in rows]
        ap, q = coco_ap(scores, [r['tp'] for r in rows], n_gt, p.recThrs)
        k = list(p.catIds).index(cat)
        reference = ev.eval['precision'][t, :, k, a, m]
        if ap is None or not np.allclose(q, reference, atol=1e-12):
            raise ValueError(f'{path}: {name} AP50 {ap} disagrees with the COCO table {reference.mean()}')
        order = np.argsort(-np.asarray(scores, float), kind='mergesort')
        fp_above = np.cumsum([0] + [not rows[i]['tp'] for i in order])[:-1]
        rank = {rows[i]['id']: (pos, int(fp_above[pos])) for pos, i in enumerate(order)}
        tp_scores = [r['score'] for r in rows if r['tp']]
        fp_scores = [r['score'] for r in rows if not r['tp']]
        median_tp = float(np.median(tp_scores)) if tp_scores else None
        without = {}
        for kind in FP_KINDS:
            kept = [r for r in rows if r['kind'] != kind]
            without[kind] = coco_ap([r['score'] for r in kept], [r['tp'] for r in kept], n_gt, p.recThrs)[0]
        summary[name] = {
            'ap50': ap, 'n_gt': n_gt, 'n_det': len(rows), 'n_tp': len(tp_scores),
            'max_recall': len(tp_scores) / n_gt,
            'precision_at_recall': {r: float(q[int(round(r * 100))]) for r in RECALLS},
            'tp_fp_auc': auc(tp_scores, fp_scores),
            'tp_score_quantiles': quantiles(tp_scores), 'fp_score_quantiles': quantiles(fp_scores),
            'fp_kinds': {kind: sum(r['kind'] == kind for r in rows) for kind in FP_KINDS},
            'fp_above_median_tp': {kind: sum(r['kind'] == kind and median_tp is not None and r['score'] > median_tp
                                             for r in rows) for kind in FP_KINDS},
            'ap50_without': without,
        }
        images = ev.cocoGt.imgs
        by_image = {}
        for r in rows:
            d = ev.cocoDt.anns[r['id']]
            by_image.setdefault(d['image_id'], []).append(d)
        for gt_id, image_id, dt_id in gts:
            g = ev.cocoGt.anns[gt_id]
            row = {'class': name, 'image_id': image_id, 'file_name': images[image_id]['file_name'], 'gt_id': gt_id,
                   'bbox': ' '.join(f'{v:.1f}' for v in g['bbox']),
                   'size_1280': round(eb.size_1280(g['bbox'], images[image_id]), 1), 'matched': int(dt_id > 0)}
            if dt_id > 0:
                d = ev.cocoDt.anns[dt_id]
                pos, above = rank[dt_id]
                row.update(score=d['score'], iou=round(eb.iou(d['bbox'], g['bbox']), 3),
                           rank_fraction=round(pos / len(rows), 4), fp_above=above)
            else:
                best = max(by_image.get(image_id, []), key=lambda d: eb.iou(d['bbox'], g['bbox']), default=None)
                if best is not None and eb.iou(best['bbox'], g['bbox']) > 0:
                    row.update(best_iou=round(eb.iou(best['bbox'], g['bbox']), 3), best_iou_score=best['score'])
            gt_rows.append(row)
    return summary, gt_rows


def pct(x, digits=1):
    return '—' if x is None else f'{100 * x:.{digits}f}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', action='append', required=True, metavar='GROUP/NAME=PATH|EXP:SEED')
    p.add_argument('--weights', choices=['best', 'last'], default='best', help='for the EXP:SEED form')
    p.add_argument('--classes', nargs='+', default=['porosity', 'slag', 'spatter'])
    p.add_argument('--output', required=True)
    a = p.parse_args()
    common.verify_split()
    unknown = set(a.classes) - set(common.CLASSES)
    if unknown:
        raise SystemExit(f'unknown --classes {sorted(unknown)}')
    from pycocotools.coco import COCO
    annotations = common.annotation_path('val')
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotations))
    if [c['name'] for c in sorted(gt.loadCats(gt.getCatIds()), key=lambda c: c['id'])] != common.CLASSES:
        raise SystemExit('Unexpected categories')
    runs, gt_rows = {}, []
    for item in a.pred:
        if '=' not in item:
            raise SystemExit(f'--pred {item}: expected GROUP/NAME=PATH|EXP:SEED')
        name, value = item.split('=', 1)
        if name in runs:
            raise SystemExit(f'duplicate --pred name {name}')
        path = eb.resolve_pred(value, a.weights)
        summary, rows = analyse(path, gt, a.classes)
        runs[name] = {'predictions': str(path), 'classes': summary}
        gt_rows += [{'run': name, **r} for r in rows]
        print('SCORE_RANKING', name, json.dumps({c: round(s['ap50'] * 100, 2) for c, s in summary.items()}), flush=True)

    out = common.resolve(a.output)
    out.mkdir(parents=True, exist_ok=True)
    labels = {'dup': '重复框', 'grouped': '大框合并', 'loc': '框不准', 'cls': '错类', 'bg': '背景'}
    md = ['# 检对框与误检的分数排序（IoU 0.5，不设阈值）', '',
          f'验证集 {len(gt.getImgIds())} 张。匹配与 unified_eval.py 的 AP50 相同（StableCOCOeval，IoU 0.5，maxDets 100），'
          '每个保留的检测不是 TP 就是 FP，本表 AP50 已与 COCO 表逐点核对。AUC = 随机一个 TP 的分数高于随机一个同类 FP 的概率，'
          '与分数标定无关。误检类别同 error_breakdown.py。', '']
    for c in a.classes:
        md += [f'## {c}', '', '| 运行 | AP50 | GT | 检测 | 最高召回 | ' + ' | '.join(f'P@R{r}' for r in RECALLS)
               + ' | TP–FP AUC | TP 分数 p25/p50/p75 | FP 分数 p50/p90 |',
               '|---|---|---|---|---|' + '---|' * len(RECALLS) + '---|---|---|']
        for n, r in runs.items():
            s = r['classes'][c]
            tq, fq = s['tp_score_quantiles'], s['fp_score_quantiles']
            md.append(f"| {n} | {pct(s['ap50'], 2)} | {s['n_gt']} | {s['n_det']} | {pct(s['max_recall'])} | "
                      + ' | '.join(pct(s['precision_at_recall'][x]) for x in RECALLS)
                      + f" | {pct(s['tp_fp_auc'])} | "
                      + ('/'.join(f'{tq[k]:.2f}' for k in (25, 50, 75)) if tq else '—') + ' | '
                      + ('/'.join(f'{fq[k]:.2f}' for k in (50, 90)) if fq else '—') + ' |')
        md += ['', '误检个数（分数高于该运行 TP 中位数的个数），以及去掉这类误检后的 AP50 变化：', '',
               '| 运行 | ' + ' | '.join(labels[k] for k in FP_KINDS) + ' | ' + ' | '.join(f'去掉{labels[k]}' for k in FP_KINDS) + ' |',
               '|---|' + '---|' * (2 * len(FP_KINDS))]
        for n, r in runs.items():
            s = r['classes'][c]
            md.append(f'| {n} | ' + ' | '.join(f"{s['fp_kinds'][k]} ({s['fp_above_median_tp'][k]})" for k in FP_KINDS)
                      + ' | ' + ' | '.join(f"{100 * (s['ap50_without'][k] - s['ap50']):+.2f}" for k in FP_KINDS) + ' |')
        matched = {}
        for row in gt_rows:
            if row['class'] == c:
                matched.setdefault((row['image_id'], row['gt_id']), {})[row['run']] = row
        common_gts = [v for v in matched.values() if len(v) == len(runs) and all(x['matched'] for x in v.values())]
        md += ['', f'所有运行都检对的 {len(common_gts)} 个 GT：排名分位（0 = 该类最高分）与排在它前面的 FP 个数，取中位数。', '',
               '| 运行 | 排名分位中位数 | 前面 FP 数中位数 |', '|---|---|---|']
        for n in runs:
            if common_gts:
                md.append(f"| {n} | {np.median([v[n]['rank_fraction'] for v in common_gts]):.3f} | "
                          f"{np.median([v[n]['fp_above'] for v in common_gts]):.0f} |")
        md.append('')
    (out / 'score_ranking.md').write_text('\n'.join(md) + '\n')
    fields = ['run', 'class', 'image_id', 'file_name', 'gt_id', 'bbox', 'size_1280', 'matched', 'score', 'iou',
              'rank_fraction', 'fp_above', 'best_iou', 'best_iou_score']
    with open(out / 'gt_ranks.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(gt_rows)
    common.save_json(out / 'score_ranking.json', {
        'runs': runs, 'classes': a.classes, 'weights_for_exp_seed': a.weights,
        'annotations': str(annotations), 'annotations_sha256': common.sha256(annotations),
        'definition': {'iou': 0.5, 'area': 'all', 'max_dets': 100, 'recall_points': 101, 'fp_kinds': FP_KINDS,
                       'match_iou': eb.MATCH_IOU, 'loc_iou': eb.LOC_IOU, 'cover': eb.COVER, 'group_area': eb.GROUP_AREA}})
    print('SCORE_RANKING_DONE', out / 'score_ranking.md')


if __name__ == '__main__':
    main()
