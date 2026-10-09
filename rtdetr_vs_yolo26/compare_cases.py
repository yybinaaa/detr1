"""Side-by-side failure cases of two models on the validation set (CPU only).

Reads two prediction files written by predict_rtdetr.py / predict_yolo.py (original image
coordinates), picks each model's F1-optimal score threshold, matches detections to the ground
truth per image (same class, IoU >= --iou, greedy by score) and renders GT | A | B panels for
the images where the models differ most:

  a_better / b_better  per-image F1 gap in favour of one model
  both_bad             lowest best-of-two F1 (what neither model handles)
  localization         both find the weld/undercut boxes, but matched IoU differs most

Colours: green = true positive, red = false positive, yellow = missed ground truth.

  python compare_cases.py --pred R50=<run>/eval/last_predictions.json \
      --pred YOLO26-n=<run>/eval/last_predictions.json --output <dir>
"""
import argparse
import csv
import json
from pathlib import Path

import common

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]
LOCALIZATION_CLASSES = ('weld', 'undercut')
COLORS = {'tp': (0, 200, 0), 'fp': (230, 30, 30), 'fn': (255, 200, 0), 'gt': (0, 160, 255)}


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = min(ax2, bx2) - max(a[0], b[0])
    h = min(ay2, by2) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def match(gts, dets, iou_thr):
    """Greedy same-class matching by descending score. Returns (tp pairs, fp dets, missed gts)."""
    used, tp, fp = set(), [], []
    for d in sorted(dets, key=lambda r: -r['score']):
        best, best_iou = None, iou_thr
        for i, g in enumerate(gts):
            if i in used or g['category_id'] != d['category_id']:
                continue
            v = iou(d['bbox'], g['bbox'])
            if v >= best_iou:
                best, best_iou = i, v
        if best is None:
            fp.append(d)
        else:
            used.add(best)
            tp.append((gts[best], d, best_iou))
    return tp, fp, [g for i, g in enumerate(gts) if i not in used]


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def load(path, image_ids):
    data = json.loads(Path(path).read_text())
    results = data['results'] if isinstance(data, dict) else data
    by_image = {i: [] for i in image_ids}
    for r in results:
        if r['image_id'] not in by_image:
            raise SystemExit(f'{path}: image {r["image_id"]} is not in the ground truth')
        by_image[r['image_id']].append(r)
    return by_image


def best_threshold(gt_by_image, preds, iou_thr):
    """Dataset-level F1-optimal score threshold over a fixed grid."""
    best = None
    for thr in THRESHOLDS:
        tp = fp = fn = 0
        for image_id, gts in gt_by_image.items():
            t, f, m = match(gts, [d for d in preds[image_id] if d['score'] >= thr], iou_thr)
            tp, fp, fn = tp + len(t), fp + len(f), fn + len(m)
        score = f1(tp, fp, fn)
        if best is None or score > best[1]:
            best = (thr, score, tp, fp, fn)
    return best


def per_image(gt_by_image, preds, thr, iou_thr, loc_ids):
    out = {}
    for image_id, gts in gt_by_image.items():
        tp, fp, fn = match(gts, [d for d in preds[image_id] if d['score'] >= thr], iou_thr)
        loc = [v for g, _, v in tp if g['category_id'] in loc_ids]
        out[image_id] = {'tp': tp, 'fp': fp, 'fn': fn, 'f1': f1(len(tp), len(fp), len(fn)),
                         'loc_iou': sum(loc) / len(loc) if loc else None, 'loc_n': len(loc)}
    return out


def select(names, stats, gt_by_image, loc_gt, k):
    a, b = names
    rows = []
    for image_id in gt_by_image:
        sa, sb = stats[a][image_id], stats[b][image_id]
        rows.append((image_id, sa, sb))
    picks = {}
    picks[f'{a}_better'] = sorted((r for r in rows if r[1]['f1'] > r[2]['f1']), key=lambda r: r[2]['f1'] - r[1]['f1'])[:k]
    picks[f'{b}_better'] = sorted((r for r in rows if r[2]['f1'] > r[1]['f1']), key=lambda r: r[1]['f1'] - r[2]['f1'])[:k]
    picks['both_bad'] = sorted((r for r in rows if gt_by_image[r[0]]), key=lambda r: max(r[1]['f1'], r[2]['f1']))[:k]
    # Localization: both models matched every weld/undercut box of the image, so only box quality differs.
    loc = [r for r in rows if loc_gt[r[0]] and r[1]['loc_n'] == loc_gt[r[0]] == r[2]['loc_n']]
    picks['localization'] = sorted(loc, key=lambda r: -abs(r[1]['loc_iou'] - r[2]['loc_iou']))[:k]
    return picks


def font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def draw_boxes(image, items, names, scale, width):
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    small = font(max(12, int(16 * width / 900)))
    for kind, box, label in items:
        x, y, w, h = (v * scale for v in box)
        draw.rectangle([x, y, x + w, y + h], outline=COLORS[kind], width=max(2, int(3 * width / 900)))
        draw.text((x + 2, max(0, y - small.size - 2) if hasattr(small, 'size') else y), label, fill=COLORS[kind], font=small)


def render(path, image_file, gts, sides, cat_names, width):
    from PIL import Image, ImageDraw
    src = Image.open(image_file).convert('RGB')
    scale = width / src.width
    base = src.resize((width, round(src.height * scale)))
    title = font(max(14, int(20 * width / 900)))
    bar = int(title.size * 1.8) if hasattr(title, 'size') else 28
    panels = []
    gt_panel = base.copy()
    draw_boxes(gt_panel, [('gt', g['bbox'], cat_names[g['category_id']]) for g in gts], cat_names, scale, width)
    panels.append((f'GT ({len(gts)} boxes)', gt_panel))
    for name, thr, s in sides:
        panel = base.copy()
        items = [('tp', d['bbox'], f'{cat_names[d["category_id"]]} {d["score"]:.2f} IoU{v:.2f}') for _, d, v in s['tp']]
        items += [('fp', d['bbox'], f'{cat_names[d["category_id"]]} {d["score"]:.2f}') for d in s['fp']]
        items += [('fn', g['bbox'], f'miss {cat_names[g["category_id"]]}') for g in s['fn']]
        draw_boxes(panel, items, cat_names, scale, width)
        loc = f' locIoU {s["loc_iou"]:.2f}' if s['loc_iou'] is not None else ''
        panels.append((f'{name} @{thr:.2f}  TP {len(s["tp"])} FP {len(s["fp"])} FN {len(s["fn"])}  F1 {s["f1"]:.2f}{loc}', panel))
    gap = 8
    canvas = Image.new('RGB', (len(panels) * width + (len(panels) - 1) * gap, base.height + bar), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (text, panel) in enumerate(panels):
        x = i * (width + gap)
        draw.text((x + 6, 4), text, fill='black', font=title)
        canvas.paste(panel, (x, bar))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)  # PNG: scripts/autogit.py archives .png, not .jpg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', action='append', required=True, metavar='NAME=PATH', help='exactly two, A first')
    p.add_argument('--gt', default=str(common.annotation_path('val')))
    p.add_argument('--images', default=str(common.DATA_ROOT / 'images/val'))
    p.add_argument('--output', required=True)
    p.add_argument('--per-category', type=int, default=5)
    p.add_argument('--iou', type=float, default=0.5)
    p.add_argument('--width', type=int, default=700, help='width of each panel in pixels')
    a = p.parse_args()
    if len(a.pred) != 2 or any('=' not in x for x in a.pred):
        raise SystemExit('--pred NAME=PATH must be given exactly twice')
    pairs = [x.split('=', 1) for x in a.pred]
    names = [n for n, _ in pairs]
    if names[0] == names[1]:
        raise SystemExit('the two --pred names must differ')

    gt = json.loads(Path(common.resolve(a.gt)).read_text())
    cat_names = {c['id']: c['name'] for c in gt['categories']}
    loc_ids = {i for i, n in cat_names.items() if n in LOCALIZATION_CLASSES}
    images = {im['id']: im for im in gt['images']}
    gt_by_image = {i: [] for i in images}
    for ann in gt['annotations']:
        if not ann.get('iscrowd', 0):
            gt_by_image[ann['image_id']].append(ann)
    loc_gt = {i: sum(g['category_id'] in loc_ids for g in gts) for i, gts in gt_by_image.items()}

    out = Path(common.resolve(a.output))
    summary = {'gt': str(a.gt), 'iou': a.iou, 'images': len(images), 'models': {}}
    stats, thresholds = {}, {}
    for name, path in pairs:
        preds = load(common.resolve(path), images)
        thr, score, tp, fp, fn = best_threshold(gt_by_image, preds, a.iou)
        thresholds[name] = thr
        stats[name] = per_image(gt_by_image, preds, thr, a.iou, loc_ids)
        summary['models'][name] = {'predictions': str(path), 'threshold': thr, 'f1': round(score, 4),
                                   'tp': tp, 'fp': fp, 'fn': fn}
        print(f'{name}: threshold {thr:.2f}  F1 {score:.4f}  TP {tp} FP {fp} FN {fn}', flush=True)

    picks = select(names, stats, gt_by_image, loc_gt, a.per_category)
    rows = []
    for category, items in picks.items():
        for rank, (image_id, sa, sb) in enumerate(items, 1):
            info = images[image_id]
            png = Path(category) / f'{rank:02d}_{Path(info["file_name"]).stem}.png'
            render(out / png, Path(a.images) / info['file_name'], gt_by_image[image_id],
                   [(names[0], thresholds[names[0]], sa), (names[1], thresholds[names[1]], sb)], cat_names, a.width)
            row = {'category': category, 'rank': rank, 'image_id': image_id, 'file_name': info['file_name'],
                   'gt': len(gt_by_image[image_id]), 'image': str(png)}
            for name, s in zip(names, (sa, sb)):
                row.update({f'{name}_tp': len(s['tp']), f'{name}_fp': len(s['fp']), f'{name}_fn': len(s['fn']),
                            f'{name}_f1': round(s['f1'], 3),
                            f'{name}_loc_iou': None if s['loc_iou'] is None else round(s['loc_iou'], 3),
                            f'{name}_missed': ' '.join(sorted(cat_names[g['category_id']] for g in s['fn'])),
                            f'{name}_false': ' '.join(sorted(cat_names[d['category_id']] for d in s['fp']))})
            rows.append(row)
    summary['cases'] = {c: len(v) for c, v in picks.items()}
    # Images where one model wins at all, to put the hand-picked cases in proportion.
    summary['image_counts'] = {
        f'{names[0]}_better': sum(stats[names[0]][i]['f1'] > stats[names[1]][i]['f1'] for i in images),
        f'{names[1]}_better': sum(stats[names[1]][i]['f1'] > stats[names[0]][i]['f1'] for i in images),
        'tie': sum(stats[names[0]][i]['f1'] == stats[names[1]][i]['f1'] for i in images)}

    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / 'cases.csv', 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = [f'# {names[0]} vs {names[1]} case comparison', '',
             f'IoU >= {a.iou}, same class; thresholds are each model\'s F1-optimal score threshold.',
             'Green = TP, red = FP, yellow = missed GT; panels are GT | ' + ' | '.join(names) + '.', '',
             '| model | threshold | F1 | TP | FP | FN |', '|---|---|---|---|---|---|']
    for name, m in summary['models'].items():
        lines.append(f'| {name} | {m["threshold"]:.2f} | {m["f1"]:.4f} | {m["tp"]} | {m["fp"]} | {m["fn"]} |')
    lines += ['', 'Per-image F1: ' + ', '.join(f'{k} {v}' for k, v in summary['image_counts'].items()), '']
    for category in picks:
        lines += [f'## {category}', '', f'| # | image | GT | {names[0]} TP/FP/FN | {names[1]} TP/FP/FN | locIoU A/B | file |',
                  '|---|---|---|---|---|---|---|']
        for r in (r for r in rows if r['category'] == category):
            ta = '/'.join(str(r[f'{names[0]}_{x}']) for x in ('tp', 'fp', 'fn'))
            tb = '/'.join(str(r[f'{names[1]}_{x}']) for x in ('tp', 'fp', 'fn'))
            li = f'{r[f"{names[0]}_loc_iou"]}/{r[f"{names[1]}_loc_iou"]}'
            lines.append(f'| {r["rank"]} | {r["file_name"]} | {r["gt"]} | {ta} | {tb} | {li} | [{r["image"]}]({r["image"]}) |')
        lines.append('')
    (out / 'cases.md').write_text('\n'.join(lines))
    common.save_json(out / 'summary.json', summary)
    print('CASES', out, len(rows), flush=True)


if __name__ == '__main__':
    main()
