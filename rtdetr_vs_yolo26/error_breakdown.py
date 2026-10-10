#!/usr/bin/env python
"""Where the misses and false alarms come from: error breakdown, dataset statistics, missed-box tiles (CPU only).

Each --pred is GROUP/NAME=PATH (a unified-eval predictions file) or GROUP/NAME=EXP:SEED (that run's
eval/<--weights>_predictions.json). Names sharing the part before '/' form a group, reported as
mean ± sample std over the group.

Error breakdown. Per run, at one score threshold (each run's F1-optimal threshold over 0.05..0.95, the
rule of compare_cases.py, or a fixed --conf), detections are matched to the GT per image (same class,
IoU >= 0.5, greedy by score). Every box left over gets the first label that applies:
  GT         tp | low_score  a same-class detection with IoU >= 0.5 exists, but below the threshold
                | grouped    a much larger same-class detection covers it (one box over a cluster)
                | loc        same-class detection with 0.1 <= IoU < 0.5
                | cls        other-class detection with IoU >= 0.5
                | missed     nothing near it
  detection  tp | dup        same-class GT with IoU >= 0.5 that another detection already matched
                | grouped    covers two or more same-class GT boxes
                | loc | cls | bg (no GT near it)
Only detections above the threshold count, except for low_score. Sizes are sqrt(area) after rescaling
each image to a 1280-pixel long side (the size-AP convention of unified_eval.py), binned
<8, 8-16, 16-32, 32-96, >=96 px.

Dataset statistics (train and val annotations): image sizes, per-class box counts and size
percentiles in original pixels and at 1280, and pairs of GT boxes in one image with IoU >= 0.7
(same class: possible double labels; weld/undercut: the overlap the class definitions allow).

Missed-box tiles: for --tile-classes, tiles around GT boxes the first run of each group did not detect
(up to --tile-max per class, all labels except tp, sampled with a fixed seed) plus --tile-tp detected
ones for comparison, with every missed box listed in missed_boxes.csv for label review.
Yellow = GT, red = same-class detection above the threshold, magenta = other class,
orange = the best same-class detection below the threshold.

  python error_breakdown.py --pred R50/s42=A6:42 --pred R50/s43=A6:43 \
      --pred YOLO26-n/s42=<run>/eval/best_predictions.json --output <dir>
"""
import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np

import common
from compare_cases import COLORS, best_threshold, font, iou, load, match

SIZE_EDGES = [8, 16, 32, 96]
SIZE_BINS = ['<8', '8-16', '16-32', '32-96', '>=96']
GT_KINDS = ['tp', 'low_score', 'grouped', 'loc', 'cls', 'missed']
DET_KINDS = ['tp', 'dup', 'grouped', 'loc', 'cls', 'bg']
MATCH_IOU, LOC_IOU, PAIR_IOU = 0.5, 0.1, 0.7
COVER, GROUP_AREA = 0.7, 2.0  # covered = intersection / GT area; grouped detections are this much larger
TILE = 192


def resolve_pred(value, weights):
    if ':' in value and '/' not in value and not value.endswith('.json'):
        exp, seed = value.split(':', 1)
        return common.run_dir(exp, int(seed)) / f'eval/{weights}_predictions.json'
    return common.resolve(value)


def load_gt(path):
    data = json.loads(Path(path).read_text())
    images = {im['id']: im for im in data['images']}
    by_image = {i: [] for i in images}
    for ann in data['annotations']:
        if not ann.get('iscrowd', 0):
            by_image[ann['image_id']].append(ann)
    return data, images, by_image


def size_1280(box, image):
    return math.sqrt(max(box[2] * box[3], 0.0)) * 1280 / max(image['width'], image['height'])


def size_bin(value):
    return SIZE_BINS[int(np.searchsorted(SIZE_EDGES, value, side='right'))]


def covered(det, gt):
    """Share of the GT box inside the detection."""
    a, b = det['bbox'], gt['bbox']
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return w * h / (b[2] * b[3]) if w > 0 and h > 0 and b[2] * b[3] > 0 else 0.0


def is_grouping(det, gt):
    return covered(det, gt) >= COVER and det['bbox'][2] * det['bbox'][3] >= GROUP_AREA * gt['bbox'][2] * gt['bbox'][3]


def classify_image(gts, dets, thr):
    """-> [(gt, kind, best same-class score with IoU >= 0.5 over all detections)], [(det, kind)]."""
    above = [d for d in dets if d['score'] >= thr]
    tp, fp, fn = match(gts, above, MATCH_IOU)
    gt_rows = [(g, 'tp', d['score']) for g, d, _ in tp]
    for g in fn:
        same = [d for d in dets if d['category_id'] == g['category_id']]
        good = [d['score'] for d in same if iou(d['bbox'], g['bbox']) >= MATCH_IOU]
        same_above = [d for d in same if d['score'] >= thr]
        if good:
            kind = 'low_score'
        elif any(is_grouping(d, g) for d in same_above):
            kind = 'grouped'
        elif any(iou(d['bbox'], g['bbox']) >= LOC_IOU for d in same_above):
            kind = 'loc'
        elif any(d['category_id'] != g['category_id'] and iou(d['bbox'], g['bbox']) >= MATCH_IOU for d in above):
            kind = 'cls'
        else:
            kind = 'missed'
        gt_rows.append((g, kind, max(good, default=None)))
    det_rows = [(d, 'tp') for _, d, _ in tp]
    for d in fp:
        same = [g for g in gts if g['category_id'] == d['category_id']]
        if any(iou(d['bbox'], g['bbox']) >= MATCH_IOU for g in same):
            kind = 'dup'
        elif sum(is_grouping(d, g) for g in same) >= 2:
            kind = 'grouped'
        elif any(iou(d['bbox'], g['bbox']) >= LOC_IOU for g in same):
            kind = 'loc'
        elif any(g['category_id'] != d['category_id'] and iou(d['bbox'], g['bbox']) >= MATCH_IOU for g in gts):
            kind = 'cls'
        else:
            kind = 'bg'
        det_rows.append((d, kind))
    return gt_rows, det_rows


def analyse(path, images, gt_by_image, cat_names, conf):
    preds = load(path, images)
    if conf is None:
        thr, f1, tp, fp, fn = best_threshold(gt_by_image, preds, MATCH_IOU)
    else:
        thr, f1 = conf, None
    counts = {side: {c: {b: Counter() for b in SIZE_BINS} for c in cat_names.values()} for side in ('gt', 'det')}
    boxes = []
    for image_id, gts in gt_by_image.items():
        gt_rows, det_rows = classify_image(gts, preds[image_id], thr)
        for g, kind, score in gt_rows:
            s = size_1280(g['bbox'], images[image_id])
            counts['gt'][cat_names[g['category_id']]][size_bin(s)][kind] += 1
            boxes.append({'image_id': image_id, 'gt': g, 'kind': kind, 'size_1280': s, 'best_score': score})
        for d, kind in det_rows:
            counts['det'][cat_names[d['category_id']]][size_bin(size_1280(d['bbox'], images[image_id]))][kind] += 1
    return {'predictions': str(path), 'threshold': thr, 'f1': f1, 'preds': preds, 'boxes': boxes,
            'counts': {side: {c: {b: dict(v) for b, v in bins.items()} for c, bins in per.items()}
                       for side, per in counts.items()}}


def total(counts, side, cls, kind, bins=SIZE_BINS):
    return sum(counts[side][cls][b].get(kind, 0) for b in bins)


def stat(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else None)


def fmt(mean, std, digits=1):
    return f'{mean:.{digits}f}' + (f' ± {std:.{digits}f}' if std is not None else '')


def dataset_stats(path, cat_names):
    data, images, by_image = load_gt(path)
    sizes = Counter((im['width'], im['height']) for im in images.values())
    per_class = {}
    for cid, name in cat_names.items():
        anns = [(a, images[a['image_id']]) for a in data['annotations'] if a['category_id'] == cid]
        orig = np.array([math.sqrt(max(a['bbox'][2] * a['bbox'][3], 0)) for a, _ in anns]) if anns else np.zeros(0)
        scaled = np.array([size_1280(a['bbox'], im) for a, im in anns]) if anns else np.zeros(0)
        q = (lambda x: {p: round(float(np.percentile(x, p)), 1) for p in (10, 50, 90)}) if anns else (lambda x: {})
        per_class[name] = {
            'boxes': len(anns), 'images': len({a['image_id'] for a, _ in anns}),
            'max_per_image': max(Counter(a['image_id'] for a, _ in anns).values(), default=0),
            'sqrt_area_px': q(orig), 'sqrt_area_1280': q(scaled),
            'share_1280': {f'<{e}': round(float((scaled < e).mean()), 3) if anns else None for e in (8, 16, 32)}}
    pairs = Counter()
    for gts in by_image.values():
        for i in range(len(gts)):
            for j in range(i + 1, len(gts)):
                if iou(gts[i]['bbox'], gts[j]['bbox']) >= PAIR_IOU:
                    names = sorted((cat_names[gts[i]['category_id']], cat_names[gts[j]['category_id']]))
                    pairs['/'.join(names)] += 1
    return {'annotations': str(path), 'images': len(images), 'boxes': sum(len(v) for v in by_image.values()),
            'image_sizes': [{'width': w, 'height': h, 'images': n} for (w, h), n in sizes.most_common(10)],
            'distinct_image_sizes': len(sizes), 'per_class': per_class, f'gt_pairs_iou>={PAIR_IOU}': dict(pairs)}


def draw_tile(src, box, image_dets, cls_id, thr, label):
    from PIL import Image, ImageDraw
    x, y, w, h = box
    side = max(96.0, 4 * max(w, h))
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = cx - side / 2, cy - side / 2
    crop = src.crop((round(x0), round(y0), round(x0 + side), round(y0 + side))).resize((TILE, TILE))
    scale = TILE / side
    draw = ImageDraw.Draw(crop)

    def rect(b, colour, width=2):
        draw.rectangle([(b[0] - x0) * scale, (b[1] - y0) * scale, (b[0] + b[2] - x0) * scale,
                        (b[1] + b[3] - y0) * scale], outline=colour, width=width)
    low = [d for d in image_dets if d['category_id'] == cls_id and d['score'] < thr and iou(d['bbox'], box) >= LOC_IOU]
    if low:
        rect(max(low, key=lambda d: d['score'])['bbox'], (255, 140, 0))
    for d in image_dets:
        if d['score'] >= thr and iou(d['bbox'], [x0, y0, side, side]) > 0:
            rect(d['bbox'], COLORS['fp'] if d['category_id'] == cls_id else (220, 0, 220))
    rect(box, COLORS['fn'] if not label.startswith('tp') else COLORS['tp'], 3)
    tile = Image.new('RGB', (TILE, TILE + 30), 'white')
    tile.paste(crop, (0, 0))
    ImageDraw.Draw(tile).text((3, TILE + 3), label, fill='black', font=font(12))
    return tile


def render_tiles(path, items, images, image_root, preds, thr, cols=8):
    from PIL import Image
    if not items:
        return 0
    tiles, cache = [], {}
    for item in items:
        image_id = item['image_id']
        if image_id not in cache:
            cache.clear()
            cache[image_id] = Image.open(Path(image_root) / images[image_id]['file_name']).convert('RGB')
        g = item['gt']
        score = 'n/a' if item['best_score'] is None else f'{item["best_score"]:.2f}'
        label = f'{item["kind"]} {item["size_1280"]:.0f}px s={score}'
        tiles.append(draw_tile(cache[image_id], g['bbox'], preds[image_id], g['category_id'], thr, label))
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new('RGB', (cols * (TILE + 4), rows * (TILE + 34)), 'white')
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (TILE + 4), (i // cols) * (TILE + 34)))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.quantize(256).save(path, optimize=True)  # 256-colour PNG keeps the archived sheets small
    return len(tiles)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', action='append', required=True, metavar='GROUP/NAME=PATH|EXP:SEED')
    p.add_argument('--weights', choices=['best', 'last'], default='best', help='for the EXP:SEED form')
    p.add_argument('--output', required=True)
    p.add_argument('--conf', type=float, help='fixed score threshold instead of each run\'s F1-optimal one')
    p.add_argument('--images', default=str(common.DATA_ROOT / 'images/val'))
    p.add_argument('--train-gt', default=str(common.annotation_path('train')), help="'' to skip train statistics")
    p.add_argument('--tile-classes', nargs='*', default=['porosity', 'spatter', 'slag'])
    p.add_argument('--tile-max', type=int, default=48, help='missed-box tiles per class and group')
    p.add_argument('--tile-tp', type=int, default=16, help='detected-box tiles per class and group, for comparison')
    a = p.parse_args()
    common.verify_split()
    gt_path = common.annotation_path('val')
    gt_data, images, gt_by_image = load_gt(gt_path)
    cat_names = {c['id']: c['name'] for c in sorted(gt_data['categories'], key=lambda c: c['id'])}
    if list(cat_names.values()) != common.CLASSES:
        raise SystemExit('Unexpected categories')
    cat_ids = {n: i for i, n in cat_names.items()}
    unknown = set(a.tile_classes) - set(common.CLASSES)
    if unknown:
        raise SystemExit(f'unknown --tile-classes {sorted(unknown)}')
    out = common.resolve(a.output)
    out.mkdir(parents=True, exist_ok=True)

    runs, groups = {}, {}
    for item in a.pred:
        if '=' not in item:
            raise SystemExit(f'--pred {item}: expected GROUP/NAME=PATH|EXP:SEED')
        name, value = item.split('=', 1)
        if name in runs:
            raise SystemExit(f'duplicate --pred name {name}')
        runs[name] = analyse(resolve_pred(value, a.weights), images, gt_by_image, cat_names, a.conf)
        groups.setdefault(name.split('/', 1)[0], []).append(name)
        r = runs[name]
        print('ERROR_BREAKDOWN', name, f'threshold {r["threshold"]:.2f}',
              json.dumps({k: sum(total(r['counts'], 'gt', c, k) for c in common.CLASSES) for k in GT_KINDS}), flush=True)

    stats = {'val': dataset_stats(gt_path, cat_names)}
    if a.train_gt:
        stats['train'] = dataset_stats(common.resolve(a.train_gt), cat_names)

    rows = []
    for name, r in runs.items():
        for side, kinds in (('gt', GT_KINDS), ('det', DET_KINDS)):
            for c in common.CLASSES:
                for b in SIZE_BINS:
                    for k in kinds:
                        rows.append({'group': name.split('/', 1)[0], 'run': name, 'side': side, 'class': c,
                                     'size_1280': b, 'kind': k, 'count': r['counts'][side][c][b].get(k, 0)})

    md = ['# 误差分解：漏检、误检从哪里来', '',
          f'验证集 {len(images)} 张，weld 为合格焊缝。每个运行取'
          + ('各自 F1 最优阈值' if a.conf is None else f'固定阈值 {a.conf}')
          + '，同类 IoU ≥ 0.5 贪心匹配；分类规则见 error_breakdown.py 开头。组内为均值 ± 样本标准差。', '',
          '| 运行 | 阈值 | F1 |', '|---|---|---|']
    md += [f'| {n} | {r["threshold"]:.2f} | ' + ('—' if r['f1'] is None else f'{r["f1"]:.4f}') + ' |'
           for n, r in runs.items()]
    labels = {'tp': '检对', 'low_score': '分数低于阈值', 'grouped': '被大框合并', 'loc': '框不准',
              'cls': '错类', 'missed': '完全没框', 'dup': '重复框', 'bg': '背景误检'}
    for g, names in groups.items():
        md += ['', f'## {g}（{len(names)} 个运行）', '', '### 每类 GT 的去向（占该类 GT 的 %）', '',
               '| 类别 | GT 数 | ' + ' | '.join(labels[k] for k in GT_KINDS) + ' |', '|---|---|' + '---|' * len(GT_KINDS)]
        for c in common.CLASSES:
            n_gt = sum(total(runs[names[0]]['counts'], 'gt', c, k) for k in GT_KINDS)
            cells = [fmt(*stat([100 * total(runs[n]['counts'], 'gt', c, k) / max(n_gt, 1) for n in names]))
                     for k in GT_KINDS]
            md.append(f'| {c} | {n_gt} | ' + ' | '.join(cells) + ' |')
        md += ['', '### 每类误检的来源（个数）', '',
               '| 类别 | 检对 | ' + ' | '.join(labels[k] for k in DET_KINDS[1:]) + ' |', '|---|' + '---|' * len(DET_KINDS)]
        for c in common.CLASSES:
            cells = [fmt(*stat([total(runs[n]['counts'], 'det', c, k) for n in names]), 0) for k in DET_KINDS]
            md.append(f'| {c} | ' + ' | '.join(cells) + ' |')
        md += ['', '### 召回率按目标大小（1280 长边下的 √面积，单元格为召回 % 与 GT 数）', '',
               '| 类别 | ' + ' | '.join(SIZE_BINS) + ' |', '|---|' + '---|' * len(SIZE_BINS)]
        for c in common.CLASSES:
            cells = []
            for b in SIZE_BINS:
                n_gt = sum(runs[names[0]]['counts']['gt'][c][b].get(k, 0) for k in GT_KINDS)
                if not n_gt:
                    cells.append('—')
                    continue
                m, s = stat([100 * runs[n]['counts']['gt'][c][b].get('tp', 0) / n_gt for n in names])
                cells.append(f'{fmt(m, s, 0)} ({n_gt})')
            md.append(f'| {c} | ' + ' | '.join(cells) + ' |')

    md += ['', '## 数据统计', '']
    for split, s in stats.items():
        md += [f'### {split}：{s["images"]} 张，{s["boxes"]} 个框，{s["distinct_image_sizes"]} 种图像尺寸', '',
               '常见尺寸：' + '，'.join(f'{x["width"]}×{x["height"]}（{x["images"]}）' for x in s['image_sizes'][:5]), '',
               '| 类别 | 框数 | 图数 | 单图最多 | √面积 原图 p10/p50/p90 | √面积 1280 p10/p50/p90 | 1280 下 <8 / <16 / <32 px |',
               '|---|---|---|---|---|---|---|']
        for c, v in s['per_class'].items():
            q0, q1, sh = v['sqrt_area_px'], v['sqrt_area_1280'], v['share_1280']
            qs = lambda q: '/'.join(str(q.get(k, '—')) for k in (10, 50, 90))
            shares = ' / '.join('—' if sh[k] is None else f'{sh[k] * 100:.0f}%' for k in ('<8', '<16', '<32'))
            md.append(f'| {c} | {v["boxes"]} | {v["images"]} | {v["max_per_image"]} | {qs(q0)} | {qs(q1)} | {shares} |')
        pairs = s[f'gt_pairs_iou>={PAIR_IOU}']
        md += ['', f'同一图内 IoU ≥ {PAIR_IOU} 的 GT 框对：'
               + ('，'.join(f'{k} {v}' for k, v in sorted(pairs.items())) if pairs else '无'), '']

    tiles = {}
    if a.tile_classes:
        missed_rows = []
        md += ['## 漏检拼图', '', '黄框 = GT（绿框 = 检对的参照），红 = 同类检测，品红 = 他类检测，橙 = 阈值以下最好的同类框；'
               '标签为去向、1280 下大小、IoU ≥ 0.5 的同类框最高分。', '']
        for g, names in groups.items():
            r = runs[names[0]]
            rng = random.Random(0)
            for c in a.tile_classes:
                cid = cat_ids[c]
                missed = [x for x in r['boxes'] if x['gt']['category_id'] == cid and x['kind'] != 'tp']
                hits = [x for x in r['boxes'] if x['gt']['category_id'] == cid and x['kind'] == 'tp']
                for x in missed:
                    missed_rows.append({'group': g, 'run': names[0], 'class': c, 'kind': x['kind'],
                                        'file_name': images[x['image_id']]['file_name'], 'image_id': x['image_id'],
                                        'bbox': ' '.join(f'{v:.1f}' for v in x['gt']['bbox']),
                                        'size_1280': round(x['size_1280'], 1),
                                        'best_same_class_score': x['best_score']})
                pick = sorted(rng.sample(missed, min(a.tile_max, len(missed))), key=lambda x: (x['image_id'], x['kind']))
                ref = sorted(rng.sample(hits, min(a.tile_tp, len(hits))), key=lambda x: x['image_id'])
                base = Path('tiles') / g
                n1 = render_tiles(out / base / f'{c}_missed.png', pick, images, a.images, r['preds'], r['threshold'])
                n2 = render_tiles(out / base / f'{c}_detected.png', ref, images, a.images, r['preds'], r['threshold'])
                tiles[f'{g}/{c}'] = {'run': names[0], 'missed_total': len(missed), 'missed_tiles': n1, 'detected_tiles': n2}
                link = lambda n, f: f'{n} 个 [{base}/{f}]({base}/{f})' if n else '0 个'
                md.append(f'- {g} / {c}（{names[0]}）：漏检 {len(missed)} 个，拼图 {link(n1, c + "_missed.png")}，'
                          f'检对参照 {link(n2, c + "_detected.png")}')
        with open(out / 'missed_boxes.csv', 'w', newline='') as handle:
            fields = ['group', 'run', 'class', 'kind', 'file_name', 'image_id', 'bbox', 'size_1280', 'best_same_class_score']
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(missed_rows)
        md += ['', '全部漏检框（每组第一个运行）列在 missed_boxes.csv，可按文件名回看原图核对标注。', '']

    (out / 'error_breakdown.md').write_text('\n'.join(md) + '\n')
    with open(out / 'error_breakdown.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['group', 'run', 'side', 'class', 'size_1280', 'kind', 'count'])
        writer.writeheader()
        writer.writerows(rows)
    common.save_json(out / 'error_breakdown.json', {
        'runs': {n: {k: r[k] for k in ('predictions', 'threshold', 'f1', 'counts')} for n, r in runs.items()},
        'groups': groups, 'dataset': stats, 'tiles': tiles, 'weights_for_exp_seed': a.weights,
        'annotations': str(gt_path), 'annotations_sha256': common.sha256(gt_path),
        'definition': {'match_iou': MATCH_IOU, 'loc_iou': LOC_IOU, 'cover': COVER, 'group_area': GROUP_AREA,
                       'size_bins_1280': SIZE_BINS, 'gt_kinds': GT_KINDS, 'det_kinds': DET_KINDS,
                       'threshold': 'per-run F1-optimal over 0.05..0.95' if a.conf is None else a.conf}})
    print('ERROR_BREAKDOWN_DONE', out / 'error_breakdown.md')


if __name__ == '__main__':
    main()
