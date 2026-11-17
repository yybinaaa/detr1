#!/usr/bin/env python
"""Are the high-scoring false alarms really false? Numbered tiles of one run's false positives for review (CPU only).

    bash rtdetr_vs_yolo26/run.sh fp-review --pred SQ1=SQ1:42 [--classes spatter] [--conf 0.5] [--max 96] \
        [--weights best] --output NEW_DIR

For each --pred (NAME=PATH or NAME=EXP:SEED, that run's eval/<--weights>_predictions.json) and each class in
--classes, every detection of that class with score >= --conf that error_breakdown.py does not count as tp
(dup, grouped, loc, cls, bg) is listed by descending score and numbered #1, #2, ... (at most --max). Each gets a
tile: a square crop around it (side max(160 px, 3x its longer side), in original pixels), the detection in red,
the ground truth of the same class in yellow, other-class ground truth in cyan and the run's same-class detections
it matched (tp) in green; the caption gives the number, its error label, score and the highest IoU with a
same-class GT box.

fp_review.csv has one row per tile: the number, label, score, file, box, size at a 1280 long side, the highest
same-class IoU, and how much of the detection lies inside a same-class GT box (ioa_det) and how much of that GT
box it covers (ioa_gt). Its empty `review` and `note` columns are for the reader, who files each tile as
  A  unlabelled defect of this class: the box shows one clearly, and no box of this class marks it
  B  labelled, other extent: it overlaps a labelled box of this class but frames a different part or size
  C  not this class: weld surface, pores, scratches, dirt, text, edges
  D  cannot tell
The share of A and B among the top-scoring false positives bounds how much of the class's AP the labels cost.
"""
import argparse
import csv
import math
from pathlib import Path

import common
import error_breakdown as eb
from compare_cases import font, iou, load

TILE = 256
MIN_SIDE = 160.0
CONTEXT = 3.0
COLORS = {'det': (230, 30, 30), 'gt': (255, 200, 0), 'other_gt': (0, 200, 255), 'tp': (0, 200, 0)}
REVIEW = {'A': '漏标的该类缺陷', 'B': '已标，但框的范围不同', 'C': '不是该类缺陷', 'D': '看不清'}


def overlap(det_box, gt_box):
    """(intersection / detection area, intersection / GT area) of two xywh boxes."""
    w = min(det_box[0] + det_box[2], gt_box[0] + gt_box[2]) - max(det_box[0], gt_box[0])
    h = min(det_box[1] + det_box[3], gt_box[1] + gt_box[3]) - max(det_box[1], gt_box[1])
    if w <= 0 or h <= 0:
        return 0.0, 0.0
    inter = w * h
    da, ga = det_box[2] * det_box[3], gt_box[2] * gt_box[3]
    return (inter / da if da > 0 else 0.0), (inter / ga if ga > 0 else 0.0)


def false_positives(gt_by_image, preds, cls_id, conf):
    """Every detection of cls_id with score >= conf that is not a tp, by descending score, with its label, the
    same-class GT boxes it overlaps and the tp detections of that image."""
    rows = []
    for image_id, gts in gt_by_image.items():
        _, det_rows = eb.classify_image(gts, preds[image_id], conf)
        same = [g for g in gts if g['category_id'] == cls_id]
        tps = [d for d, kind in det_rows if kind == 'tp' and d['category_id'] == cls_id]
        for d, kind in det_rows:
            if kind == 'tp' or d['category_id'] != cls_id:
                continue
            best = max(same, key=lambda g: iou(d['bbox'], g['bbox']), default=None)
            ioa = [overlap(d['bbox'], g['bbox']) for g in same]
            rows.append({'image_id': image_id, 'det': d, 'kind': kind,
                         'best_iou': iou(d['bbox'], best['bbox']) if best else 0.0,
                         'ioa_det': max((a for a, _ in ioa), default=0.0),
                         'ioa_gt': max((b for _, b in ioa), default=0.0), 'tps': tps})
    rows.sort(key=lambda r: (-r['det']['score'], r['image_id'], r['det']['bbox']))
    for i, r in enumerate(rows, 1):
        r['number'] = i
    return rows


def crop_box(box):
    side = max(MIN_SIDE, CONTEXT * max(box[2], box[3]))
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return cx - side / 2, cy - side / 2, side


def draw_tile(src, row, gts, cls_id):
    from PIL import Image, ImageDraw
    d = row['det']
    x0, y0, side = crop_box(d['bbox'])
    crop = src.crop((round(x0), round(y0), round(x0 + side), round(y0 + side))).resize((TILE, TILE))
    scale = TILE / side
    draw = ImageDraw.Draw(crop)

    def rect(b, colour, width):
        draw.rectangle([(b[0] - x0) * scale, (b[1] - y0) * scale, (b[0] + b[2] - x0) * scale,
                        (b[1] + b[3] - y0) * scale], outline=colour, width=width)
    view = [x0, y0, side, side]
    for g in gts:
        if iou(g['bbox'], view) > 0:
            rect(g['bbox'], COLORS['gt'] if g['category_id'] == cls_id else COLORS['other_gt'], 2)
    for t in row['tps']:
        if iou(t['bbox'], view) > 0:
            rect(t['bbox'], COLORS['tp'], 1)
    rect(d['bbox'], COLORS['det'], 3)
    tile = Image.new('RGB', (TILE, TILE + 30), 'white')
    tile.paste(crop, (0, 0))
    label = f'#{row["number"]} {row["kind"]} s={d["score"]:.2f} IoU={row["best_iou"]:.2f}'
    ImageDraw.Draw(tile).text((3, TILE + 3), label, fill='black', font=font(13))
    return tile


def render(path, rows, images, image_root, gt_by_image, cls_id, cols=6):
    from PIL import Image
    if not rows:
        return 0
    tiles, cache = [], {}
    for r in rows:
        image_id = r['image_id']
        if image_id not in cache:
            cache.clear()
            cache[image_id] = Image.open(Path(image_root) / images[image_id]['file_name']).convert('RGB')
        tiles.append(draw_tile(cache[image_id], r, gt_by_image[image_id], cls_id))
    rows_n = math.ceil(len(tiles) / cols)
    sheet = Image.new('RGB', (cols * (TILE + 4), rows_n * (TILE + 34)), 'white')
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (TILE + 4), (i // cols) * (TILE + 34)))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.quantize(256).save(path, optimize=True)
    return len(tiles)


def csv_rows(name, cls, rows, images):
    out = []
    for r in rows:
        d = r['det']
        out.append({'run': name, 'class': cls, 'number': r['number'], 'kind': r['kind'],
                    'score': round(d['score'], 4), 'file_name': images[r['image_id']]['file_name'],
                    'image_id': r['image_id'], 'bbox': ' '.join(f'{v:.1f}' for v in d['bbox']),
                    'size_1280': round(eb.size_1280(d['bbox'], images[r['image_id']]), 1),
                    'best_iou': round(r['best_iou'], 3), 'ioa_det': round(r['ioa_det'], 3),
                    'ioa_gt': round(r['ioa_gt'], 3), 'review': '', 'note': ''})
    return out


FIELDS = ['run', 'class', 'number', 'kind', 'score', 'file_name', 'image_id', 'bbox', 'size_1280', 'best_iou',
          'ioa_det', 'ioa_gt', 'review', 'note']


def summary(rows):
    by_kind = {}
    for r in rows:
        by_kind[r['kind']] = by_kind.get(r['kind'], 0) + 1
    scores = sorted((r['det']['score'] for r in rows), reverse=True)
    return {'total': len(rows), 'by_kind': by_kind,
            'score_max': scores[0] if scores else None, 'score_median': scores[len(scores) // 2] if scores else None,
            'inside_a_gt': sum(r['ioa_det'] >= 0.7 for r in rows),
            'covers_a_gt': sum(r['ioa_gt'] >= 0.7 for r in rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', action='append', required=True, metavar='NAME=PATH|EXP:SEED')
    p.add_argument('--classes', nargs='+', default=['spatter'])
    p.add_argument('--conf', type=float, default=0.5)
    p.add_argument('--max', type=int, default=96, help='tiles per run and class, highest scores first')
    p.add_argument('--weights', choices=['best', 'last'], default='best', help='for the EXP:SEED form')
    p.add_argument('--images', default=str(common.DATA_ROOT / 'images/val'))
    p.add_argument('--output', required=True, help='new directory (must not exist)')
    a = p.parse_args()
    unknown = sorted(set(a.classes) - set(common.CLASSES))
    if unknown:
        raise SystemExit(f'unknown --classes {unknown}')
    out = common.resolve(a.output)
    if out.exists():
        raise SystemExit(f'{out} exists; give a new --output directory')
    common.verify_split()
    gt_path = common.annotation_path('val')
    gt_data, images, gt_by_image = eb.load_gt(gt_path)
    cat_ids = {c['name']: c['id'] for c in gt_data['categories']}
    out.mkdir(parents=True)
    result, table = {}, []
    md = ['# 高分误检核查拼图', '',
          f'验证集 {len(images)} 张；每个运行取分数 ≥ {a.conf} 且不算检对的检测（误差标签同 error_breakdown.py），'
          f'按分数从高到低编号，每类最多 {a.max} 张。红 = 该检测，黄 = 同类标注，青 = 他类标注，绿 = 该图检对的同类框；'
          '标签为编号、误差标签、分数、与同类标注的最高 IoU。核查时在 fp_review.csv 的 review 栏填：', '']
    md += [f'- {k}：{v}' for k, v in REVIEW.items()] + ['']
    for item in a.pred:
        name, sep, value = item.partition('=')
        if not sep or not name:
            raise SystemExit(f'--pred {item}: expected NAME=PATH|EXP:SEED')
        path = eb.resolve_pred(value, a.weights)
        preds = load(path, images)
        result[name] = {'predictions': str(path), 'predictions_sha256': common.sha256(path), 'classes': {}}
        for cls in a.classes:
            rows = false_positives(gt_by_image, preds, cat_ids[cls], a.conf)
            shown = rows[:a.max]
            sheet = Path('tiles') / name / f'{cls}_fp.png'
            n = render(out / sheet, shown, images, a.images, gt_by_image, cat_ids[cls])
            table += csv_rows(name, cls, shown, images)
            s = summary(rows)
            result[name]['classes'][cls] = {**s, 'tiles': n, 'sheet': str(sheet)}
            kinds = '，'.join(f'{k} {v}' for k, v in sorted(s['by_kind'].items())) or '无'
            md.append(f'- {name} / {cls}：分数 ≥ {a.conf} 的误检 {s["total"]} 个（{kinds}），拼图 {n} 张 '
                      f'[{sheet}]({sheet})；有 {s["inside_a_gt"]} 个 70% 以上落在某个同类标注框里，'
                      f'{s["covers_a_gt"]} 个盖住某个同类标注框的 70% 以上')
            print('FP_REVIEW', name, cls, s['total'], 'tiles', n, flush=True)
    with open(out / 'fp_review.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(table)
    (out / 'fp_review.md').write_text('\n'.join(md) + '\n')
    common.save_json(out / 'fp_review.json', {
        'runs': result, 'conf': a.conf, 'max': a.max, 'weights_for_exp_seed': a.weights, 'review_codes': REVIEW,
        'annotations': str(gt_path), 'annotations_sha256': common.sha256(gt_path)})
    print('FP_REVIEW_DONE', out, flush=True)


if __name__ == '__main__':
    main()
