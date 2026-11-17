#!/usr/bin/env python
"""Do two runs make different mistakes? AP of the fused predictions of two existing runs (U1; CPU only, no model).

    bash rtdetr_vs_yolo26/run.sh ensemble-ap --pair SQ1+SQ9=SQ1:42+SQ9:42 \
        --pair A6s42+A6s43=A6:42+A6:43 --control A6s42+A6s43 [--weights best] [--iou 0.55] --output NEW_DIR

Each --pair is NAME=X+Y, X and Y each a unified-eval predictions file or EXP:SEED (that run's
eval/<--weights>_predictions.json). Fusion is per image and class; X is the first run of the pair:

  wbf          weighted boxes fusion (Solovyev et al. 2021) of both sets: boxes taken by score join the cluster
               whose fused box has the highest IoU with them, if that IoU > --iou, else start one; the fused box is
               the score-weighted mean of the cluster. Its score is (s_X + s_Y) / 2, s_X the highest score among
               the cluster's X boxes (0 if it has none), so a box that only one run has keeps half its score however
               many overlapping boxes that run has there (unlike ensemble_boxes, which counts boxes, not runs)
  score_avg    X's boxes, each scored (s_X + s_Y) / 2, s_Y the score of Y's box with the highest IoU with it (0 if
               that IoU <= --iou): Y re-ranks X's boxes, no box moves
  score_avg_r  the same with X and Y swapped
  box_avg      X's boxes and scores, each box moved to the score-weighted mean with that Y box: only boxes change
  box_avg_r    the same with X and Y swapped

The fused sets keep unified_eval.py's rules (score >= 0.001, at most 300 detections per image, StableCOCOeval,
maxDets 100). gain = AP of the fused set - the better of the two runs' own AP. Pairs named by --control (the same
model with another seed) give the gain from seed diversity alone; every other pair is also reported as its gain
minus the largest control gain. Each run's own AP is checked against its official <weights>_metrics.json.
Fusing two models costs two forward passes: these are upper bounds for putting both into one model, not a method.
"""
import argparse
import time
from pathlib import Path

import numpy as np

import common
import oracle_ap

VARIANTS = ('wbf', 'score_avg', 'score_avg_r', 'box_avg', 'box_avg_r')
VARIANT_TEXT = {
    'wbf': '加权框融合（WBF）：两组框按 IoU 聚类，框取分数加权平均；分数取两组各自在簇内最高分的平均，簇内没有某组的框按 0 算（只有一组有的框分数减半，同组重复框只算一次）',
    'score_avg': '只融合分数：用 X 的框，分数取 X 与 Y 对应框的平均（Y 没有对应框时按 0 算）',
    'score_avg_r': '同上，X、Y 互换',
    'box_avg': '只融合框：用 X 的框和分数，框移到与 Y 对应框的分数加权平均',
    'box_avg_r': '同上，X、Y 互换',
}
SIZE_VARIANTS = ('wbf',)  # 1280 sqrt-area cells are computed for the runs and these variants only
N_MODELS = 2


def xyxy(boxes):
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], axis=1)


def xywh(boxes):
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.concatenate([b[:, :2], b[:, 2:] - b[:, :2]], axis=1)


def iou_one(box, boxes):
    """IoU of one xyxy box with (n, 4) xyxy boxes; 0 where the union is empty."""
    w = np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])
    h = np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    union = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(union > 0, inter / union, 0.0)


def wbf_group(boxes, scores, sources, iou_thr, n_models=N_MODELS):
    """Weighted boxes fusion of one image and class. boxes (n, 4) xyxy, scores (n,), sources (n,) the run of each
    box (0 .. n_models - 1) -> (fused boxes, scores). A cluster's score is the mean over runs of each run's highest
    score in it, a run without a box there counting 0."""
    boxes, scores = np.asarray(boxes, dtype=float).reshape(-1, 4), np.asarray(scores, dtype=float)
    sources = np.asarray(sources, dtype=int).reshape(-1)
    if len(sources) != len(scores) or (len(sources) and (sources.min() < 0 or sources.max() >= n_models)):
        raise ValueError('one source in 0 .. n_models - 1 per box')
    fused = np.zeros((len(boxes), 4))
    members = []
    for i in np.argsort(-scores, kind='stable'):
        if members:
            ious = iou_one(boxes[i], fused[:len(members)])
            j = int(np.argmax(ious))
            if ious[j] > iou_thr:
                members[j].append(i)
                w = scores[members[j]]
                fused[j] = (boxes[members[j]] * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else boxes[members[j]].mean(0)
                continue
        fused[len(members)] = boxes[i]
        members.append([i])
    out_scores = np.array([sum(scores[[i for i in m if sources[i] == r]].max(initial=0.0) for r in range(n_models))
                           / n_models for m in members])
    return fused[:len(members)], out_scores


def grouped(dets):
    """(image_id, category_id) -> list of indices into dets."""
    out = {}
    for i, d in enumerate(dets):
        out.setdefault((d['image_id'], d['category_id']), []).append(i)
    return out


def limit(dets, max_det=None, threshold=None):
    """unified_eval.py's rules for a fused set: score >= threshold, at most max_det per image, by score."""
    import unified_eval
    max_det = unified_eval.MAX_DETECTIONS if max_det is None else max_det
    threshold = unified_eval.SCORE_THRESHOLD if threshold is None else threshold
    by_image = {}
    for d in dets:
        if d['score'] >= threshold:
            by_image.setdefault(d['image_id'], []).append(d)
    kept = []
    for image in sorted(by_image):
        kept.extend(sorted(by_image[image], key=lambda r: -r['score'])[:max_det])
    return kept


def det(image, cat, box, score):
    return {'image_id': image, 'category_id': cat, 'bbox': [float(v) for v in box], 'score': float(score)}


def fuse_wbf(x, y, iou_thr):
    gx, gy = grouped(x), grouped(y)
    out = []
    for key in sorted(set(gx) | set(gy)):
        items = [x[i] for i in gx.get(key, [])] + [y[i] for i in gy.get(key, [])]
        sources = [0] * len(gx.get(key, [])) + [1] * len(gy.get(key, []))
        boxes, scores = wbf_group(xyxy([d['bbox'] for d in items]), [d['score'] for d in items], sources, iou_thr)
        out.extend(det(key[0], key[1], b, s) for b, s in zip(xywh(boxes), scores))
    return out


def partner(x, y, iou_thr):
    """For each X detection: (index of Y's same-class box of highest IoU, IoU), or (None, 0) if IoU <= iou_thr."""
    gy = grouped(y)
    out = [(None, 0.0)] * len(x)
    for key, idx in grouped(x).items():
        cand = gy.get(key)
        if not cand:
            continue
        yb = xyxy([y[j]['bbox'] for j in cand])
        for i in idx:
            ious = iou_one(xyxy([x[i]['bbox']])[0], yb)
            k = int(np.argmax(ious))
            if ious[k] > iou_thr:
                out[i] = (cand[k], float(ious[k]))
    return out


def fuse_score(x, y, iou_thr):
    out = []
    for d, (j, _) in zip(x, partner(x, y, iou_thr)):
        other = y[j]['score'] if j is not None else 0.0
        out.append(det(d['image_id'], d['category_id'], d['bbox'], (d['score'] + other) / N_MODELS))
    return out


def fuse_box(x, y, iou_thr):
    out = []
    for d, (j, _) in zip(x, partner(x, y, iou_thr)):
        box = d['bbox']
        if j is not None:
            sx, sy = d['score'], y[j]['score']
            bx, by = xyxy([d['bbox']])[0], xyxy([y[j]['bbox']])[0]
            box = xywh([(sx * bx + sy * by) / (sx + sy) if sx + sy > 0 else (bx + by) / 2])[0]
        out.append(det(d['image_id'], d['category_id'], box, d['score']))
    return out


def fuse(x, y, variant, iou_thr):
    if variant == 'wbf':
        out = fuse_wbf(x, y, iou_thr)
    elif variant == 'score_avg':
        out = fuse_score(x, y, iou_thr)
    elif variant == 'score_avg_r':
        out = fuse_score(y, x, iou_thr)
    elif variant == 'box_avg':
        out = fuse_box(x, y, iou_thr)
    elif variant == 'box_avg_r':
        out = fuse_box(y, x, iou_thr)
    else:
        raise ValueError(variant)
    return limit(out)


def evaluate(dets, gt, cat_ids, image_ids, sizes):
    import size_class_ap
    import unified_eval
    native = oracle_ap.native_metrics(unified_eval.run_eval(gt, dets, img_ids=image_ids), cat_ids)
    out = {'native': native, 'detections': len(dets)}
    if sizes:
        ranges = size_class_ap.area_ranges('r1280_sqrt')
        gt_1280, d_1280 = unified_eval.rescaled(gt.dataset, dets, unified_eval.SIZE_REFERENCE)
        cells = size_class_ap.cells(size_class_ap.evaluate_ranges(gt_1280, d_1280, image_ids, ranges), cat_ids, ranges)
        out['r1280_sqrt'] = {str(c): v for c, v in cells.items()}
    return out


def gains(result):
    """Per pair and variant: fused AP50:95 - the better run's; per non-control pair also minus the largest control."""
    runs = result['runs']
    out = {}
    for name, pair in result['pairs'].items():
        best = max(runs[pair['x']]['native']['all']['ap50_95'], runs[pair['y']]['native']['all']['ap50_95'])
        out[name] = {v: pair['variants'][v]['native']['all']['ap50_95'] - best for v in pair['variants']}
    controls = [c for c in result['controls'] if c in out]
    ref = {v: max(out[c][v] for c in controls) for v in VARIANTS if controls and all(v in out[c] for c in controls)}
    excess = {name: {v: g[v] - ref[v] for v in g if v in ref} for name, g in out.items() if name not in controls}
    return {'gain': out, 'control_max': ref, 'excess': excess}


def pct(x):
    return '—' if x is None else f'{100 * x:.2f}'


def sgn(x):
    return '—' if x is None else f'{100 * x:+.2f}'


def markdown(result):
    classes = result['classes']
    by_name = {v: k for k, v in classes.items()}
    runs, pairs, g = result['runs'], result['pairs'], result['gains']
    names = list(pairs)
    variants = [v for v in VARIANTS if all(v in pairs[n]['variants'] for n in names)]
    controls = [c for c in result['controls'] if c in pairs]
    lines = ['# 两个运行的预测融合后的 AP（U1）', '',
             f'验证集 {result["images"]} 张。每对 X+Y 按图像和类别融合两组已有预测，IoU 阈值 {result["iou"]}；'
             '融合后同 unified_eval.py 的规则（score ≥ 0.001、每图最多 300 框、maxDets 100）。'
             '增益 = 融合后 AP50:95 − 两者中较高的 AP50:95。对照组（同一模型换种子）给出只靠换种子能得到的增益；'
             '“超出对照”= 增益 − 对照组里最大的增益。两次前向的融合是把两种模型合成一个时的参考上限，不是方法本身。'
             '生成命令见 ensemble_ap.py 开头。', '',
             '| 变体 | 含义 |', '|---|---|'] + [f'| {v} | {VARIANT_TEXT[v]} |' for v in variants] + ['']
    lines += ['## AP50:95 与增益（百分点）', '',
              '| 组 | X | Y | X AP | Y AP | ' + ' | '.join(f'{v}（增益）' for v in variants) + ' |',
              '|' + '---|' * (5 + len(variants))]
    for n in names:
        p = pairs[n]
        cells = [f'{pct(p["variants"][v]["native"]["all"]["ap50_95"])}（{sgn(g["gain"][n][v])}）' for v in variants]
        tag = '（对照）' if n in controls else ''
        lines.append(f'| {n}{tag} | {p["x"]} | {p["y"]} | {pct(runs[p["x"]]["native"]["all"]["ap50_95"])} | '
                     f'{pct(runs[p["y"]]["native"]["all"]["ap50_95"])} | ' + ' | '.join(cells) + ' |')
    if controls:
        lines += ['', f'对照组：{"、".join(controls)}；各变体对照增益的最大值：'
                  + '，'.join(f'{v} {sgn(g["control_max"].get(v))}' for v in variants) + '。', '',
                  '| 组 | ' + ' | '.join(f'{v} 超出对照' for v in variants) + ' |', '|' + '---|' * (1 + len(variants))]
        for n in names:
            if n in g['excess']:
                lines.append(f'| {n} | ' + ' | '.join(sgn(g['excess'][n].get(v)) for v in variants) + ' |')
    lines += ['', '## 总体 AP50 / AP75', '',
              '| 组 | 指标 | X | Y | ' + ' | '.join(variants) + ' |', '|' + '---|' * (4 + len(variants))]
    for n in names:
        p = pairs[n]
        for key in ('ap50', 'ap75'):
            lines.append(f'| {n} | {key.upper()} | {pct(runs[p["x"]]["native"]["all"][key])} | '
                         f'{pct(runs[p["y"]]["native"]["all"][key])} | '
                         + ' | '.join(pct(p['variants'][v]['native']['all'][key]) for v in variants) + ' |')
    lines += ['', '## 逐类 AP50:95', '',
              '| 组 | 类别 | X | Y | ' + ' | '.join(variants) + ' |', '|' + '---|' * (4 + len(variants))]
    for n in names:
        p = pairs[n]
        for cat, label in classes.items():
            lines.append(f'| {n} | {label} | {pct(runs[p["x"]]["native"][cat]["ap50_95"])} | '
                         f'{pct(runs[p["y"]]["native"][cat]["ap50_95"])} | '
                         + ' | '.join(pct(p['variants'][v]['native'][cat]['ap50_95']) for v in variants) + ' |')
    lines += ['', '## 三类缺陷按尺寸的 AP50:95（长边 1280，√面积分档，wbf）', '',
              '| 组 | 类别 | 尺寸 | X | Y | wbf |', '|---|---|---|---|---|---|']
    for n in names:
        p = pairs[n]
        if 'r1280_sqrt' not in p['variants'].get('wbf', {}):
            continue
        for name in oracle_ap.FOCUS:
            cat = by_name[name]
            for b in oracle_ap.SIZE_BINS:
                vals = [runs[p['x']]['r1280_sqrt'][cat][b], runs[p['y']]['r1280_sqrt'][cat][b],
                        p['variants']['wbf']['r1280_sqrt'][cat][b]]
                if all(v['ap50_95'] is None for v in vals):
                    continue
                lines.append(f'| {n} | {name} | {b} | ' + ' | '.join(pct(v['ap50_95']) for v in vals) + ' |')
    checks = [f'{r} {runs[r].get("official_check", {}).get("status", "—")}' for r in runs]
    lines += ['', '各运行自身 AP 与正式指标文件的核对：' + '；'.join(checks), '']
    return '\n'.join(lines)


def parse_pair(item):
    name, sep, value = item.partition('=')
    x, plus, y = value.partition('+')
    if not sep or not name or not plus or not x or not y or '+' in y:
        raise SystemExit(f'--pair {item}: expected NAME=X+Y')
    return name, x, y


def main():
    import unified_eval
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pair', action='append', required=True, metavar='NAME=X+Y',
                   help='X and Y each PATH or EXP:SEED')
    p.add_argument('--control', action='append', default=[], metavar='NAME',
                   help='a pair that is the same model with another seed')
    p.add_argument('--weights', choices=('best', 'last'), default='best', help='for the EXP:SEED form')
    p.add_argument('--iou', type=float, default=0.55, help='IoU above which two same-class boxes are fused')
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    p.add_argument('--output', required=True, help='new directory for ensemble_ap.json and .md (must not exist)')
    p.add_argument('--annotations', default=str(common.annotation_path('val')))
    a = p.parse_args()
    out = common.resolve(a.output)
    if out.exists():
        raise SystemExit(f'{out} exists; give a new --output directory')
    pairs_in = [parse_pair(item) for item in a.pair]
    if len({n for n, _, _ in pairs_in}) != len(pairs_in):
        raise SystemExit('pair names must be unique')
    unknown = sorted(set(a.control) - {n for n, _, _ in pairs_in})
    if unknown:
        raise SystemExit(f'--control names no --pair: {unknown}')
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
    runs, dets = {}, {}
    for _, x, y in pairs_in:
        for value in (x, y):
            if value in runs:
                continue
            path = oracle_ap.resolve_pred(value, a.weights)
            dets[value], raw, _ = unified_eval.load_predictions(path, image_ids)
            runs[value] = {'predictions': str(path), 'predictions_sha256': common.sha256(path),
                           'detections_in_file': raw, **evaluate(dets[value], gt, cat_ids, image_ids, True)}
            runs[value]['official_check'] = oracle_ap.check_official(runs[value]['native'], path)
            print('ENSEMBLE_AP run', value, f'{100 * runs[value]["native"]["all"]["ap50_95"]:.2f}', flush=True)
    pairs = {}
    for name, x, y in pairs_in:
        pairs[name] = {'x': x, 'y': y, 'variants': {}}
        for variant in [v for v in VARIANTS if v in a.variants]:
            t = time.time()
            fused = fuse(dets[x], dets[y], variant, a.iou)
            pairs[name]['variants'][variant] = {**evaluate(fused, gt, cat_ids, image_ids, variant in SIZE_VARIANTS),
                                                'seconds': round(time.time() - t, 1)}
            print('ENSEMBLE_AP', name, variant,
                  f'{100 * pairs[name]["variants"][variant]["native"]["all"]["ap50_95"]:.2f}', flush=True)
    result = {'images': len(image_ids), 'classes': {str(c['id']): c['name'] for c in cats}, 'runs': runs,
              'pairs': pairs, 'controls': list(a.control), 'iou': a.iou, 'weights_for_exp_seed': a.weights,
              'annotations': a.annotations, 'annotations_sha256': common.sha256(a.annotations),
              'split': fingerprint, 'seconds': None}
    result['gains'] = gains(result)
    result['seconds'] = round(time.time() - started, 1)
    out.mkdir(parents=True)
    common.save_json(out / 'ensemble_ap.json', result)
    (out / 'ensemble_ap.md').write_text(markdown(result))
    print('ENSEMBLE_AP_DONE', out, flush=True)


if __name__ == '__main__':
    main()
