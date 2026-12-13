#!/usr/bin/env python
"""Which encoder cells RT-DETR's query selection takes, and which query ends up on each GT box (no training).

    bash rtdetr_vs_yolo26/run.sh query-trace --run A6_s42 --output DIR   # one run, validation images
    bash rtdetr_vs_yolo26/run.sh query-trace --summarize DIR             # README.md over DIR's runs

Relative paths are under the server root (DETR_ROOT); --run also takes EXP_sSEED under the output root.

RT-DETR (rtdetr_decoder.py, _get_decoder_input) scores every cell of the three encoder levels (strides 8, 16, 32)
with enc_score_head and takes the 300 cells with the highest max-over-classes score as the decoder's queries: the
cell's encoder feature is the query's content, the cell's predicted box its starting reference box, and six decoder
layers refine them. Issue 108's error breakdown found that most missed porosity, spatter and slag boxes have a
same-class box with IoU >= 0.5 at a low score and few have no box at all. This script follows every query from its
selected cell to the final output and, for every GT box, records
  * selection: whether one of the selected cells overlaps the box (a cell whose rectangle overlaps it, at any level;
    a box smaller than a cell still takes the cell it lies in), how many do, the best selection rank among the
    box's cells (0 = the image's highest score) and the best encoder score of the GT class on them;
  * the final output: the detector of the box, i.e. the query with the highest GT-class score among the queries whose
    final box has IoU >= 0.5 with it; its score, the level and cell it was selected from, whether that cell overlaps
    the box, how far the cell's centre is from the box's centre, and its starting box's IoU with the box;
  * the outcome at --threshold (default 0.5, the F1-optimal threshold of every run in #108): hit (detector score >=
    the threshold), low (detector below it) or none (no query ends with IoU >= 0.5), split by whether selection
    covered the box.
Per image it also records where the queries come from: the share per level, the share whose cell overlaps a box of
each class and the share on no box. Outcomes are per box from the raw queries (no one-to-one matching, before the
post-processor's top 300 over queries x classes), so they differ slightly from the error breakdown's tp / low_score /
missed. Sizes are sqrt(area) at a 1280-pixel long side, binned as in error_breakdown.py; distances use the same scale.
The run's best EMA is built the way training builds it.
"""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch

import common

LEVELS = ('stride8', 'stride16', 'stride32')
FOCUS = ('porosity', 'spatter', 'slag')
SIZE_EDGES = (8, 16, 32, 96)
SIZE_BINS = ('<8', '8-16', '16-32', '32-96', '>=96')
OUTCOMES = ('hit', 'low', 'none')
MATCH_IOU = 0.5
NEAR_RANKS = (600, 1200)
EPS = 1e-4  # in cells, as feature_focus.cell_masks: a box edge on a cell edge does not take the next cell
CSV_FIELDS = ('image_id', 'gt_index', 'class', 'size_px', 'size_bin', 'cells', 'selected_cells', 'covered',
              'covered_levels', 'best_rank', 'best_rank_level', 'enc_score', 'max_init_iou', 'best_final_iou',
              'detector_rank', 'detector_score', 'detector_level', 'detector_cell_in_box', 'detector_dist_px',
              'detector_init_iou', 'outcome', 'encoder_iou_ge50', 'decoder_iou_ge50', 'detector_score_full')
SUMMARY_INTRO = ('验证集、训练输入尺寸，各运行的 best EMA。RT-DETR 按编码器每格的最高类别分数取前 300 格作为查询；'
                 '“覆盖”指选中的格子里至少有一格与框重叠（任一层，框比格子小时取它所在的格子）；'
                 '“检出查询”指最终框与 GT 的 IoU ≥ 0.5 的查询里 GT 类分数最高的那个；'
                 '检出 / 低分 / 没框按阈值 0.5 划分（#108 各运行的 F1 最优阈值），逐框统计、不做一对一匹配，'
                 '所以与 #108 漏检去向的数字略有出入；尺寸和距离按长边 1280 像素。生成命令见 query_trace.py 开头。')


def size_bin(value):
    return SIZE_BINS[sum(value >= edge for edge in SIZE_EDGES)]


def _span(lo, hi, n):
    a = min(max(math.floor(lo + EPS), 0), n - 1)
    b = min(max(math.ceil(hi - EPS) - 1, a), n - 1)
    return torch.arange(a, b + 1)


def box_cells(box, shapes):
    """Flat indices (into the levels' cells concatenated, row-major per level, as RT-DETR flattens them) of the
    cells whose rectangle overlaps the normalised cxcywh box, one tensor per level."""
    cx, cy, bw, bh = [float(v) for v in box]
    out, start = [], 0
    for h, w in shapes:
        cols = _span((cx - bw / 2) * w, (cx + bw / 2) * w, w)
        rows = _span((cy - bh / 2) * h, (cy + bh / 2) * h, h)
        out.append((start + rows[:, None] * w + cols[None, :]).flatten())
        start += h * w
    return out


def cell_geometry(shapes):
    """Level and normalised centre of every flat cell."""
    levels, centres = [], []
    for k, (h, w) in enumerate(shapes):
        ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32),
                                indexing='ij')
        centres.append(torch.stack([(xs.flatten() + 0.5) / w, (ys.flatten() + 0.5) / h], -1))
        levels.append(torch.full((h * w,), k, dtype=torch.int64))
    return torch.cat(levels), torch.cat(centres)


def _xyxy(b):
    return torch.stack([b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2,
                        b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2], -1)


def box_iou(boxes, box):
    """IoU of every normalised cxcywh box in boxes [N, 4] with box [4]. The stretch resize scales x and y
    independently, which leaves IoU unchanged."""
    a, g = _xyxy(boxes.float()), _xyxy(box.float())
    iw = (torch.minimum(a[:, 2], g[2]) - torch.maximum(a[:, 0], g[0])).clamp(min=0)
    ih = (torch.minimum(a[:, 3], g[3]) - torch.maximum(a[:, 1], g[1])).clamp(min=0)
    inter = iw * ih
    union = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
    return torch.where(union > 0, inter / union.clamp(min=1e-12), torch.zeros_like(inter)).nan_to_num(0.0)


def trace_image(enc_logits, selected, shapes, init_boxes, final_boxes, final_logits, boxes, labels, orig_wh,
                classes, image_id=0, threshold=0.5):
    """One image -> (one row per GT box, the image's query budget).

    enc_logits [N, C] are enc_score_head's logits on all N cells; selected [Q] the selected cells in rank order (as
    torch.topk returns them); init_boxes [Q, 4] the queries' starting boxes (enc_topk_bboxes); final_boxes [Q, 4] and
    final_logits [Q, C] the last decoder layer's output; boxes [K, 4] normalised cxcywh GT, labels [K] class indices;
    orig_wh the original image size (for pixel sizes at a 1280 long side)."""
    n = enc_logits.shape[0]
    assert sum(h * w for h, w in shapes) == n, (shapes, n)
    q = len(selected)
    scores = enc_logits.float().sigmoid()
    order = scores.max(-1).values.argsort(descending=True)
    rank = torch.empty(n, dtype=torch.int64)
    rank[order] = torch.arange(n)
    rank[selected] = torch.arange(q)  # torch.topk's order wins on ties
    is_selected = torch.zeros(n, dtype=torch.bool)
    is_selected[selected] = True
    cell_level, centre = cell_geometry(shapes)
    final_scores = final_logits.float().sigmoid()
    width, height = [float(v) for v in orig_wh]
    px = 1280 / max(width, height)
    class_cells = {}
    rows = []
    for j, (box, label) in enumerate(zip(boxes, labels.tolist())):
        per_level = box_cells(box, shapes)
        cells = torch.cat(per_level)
        class_cells.setdefault(label, set()).update(cells.tolist())
        chosen = cells[is_selected[cells]]
        best = int(cells[rank[cells].argmin()])
        final_iou = box_iou(final_boxes, box)
        init_iou = box_iou(init_boxes, box)
        good = final_iou >= MATCH_IOU
        row = {'image_id': int(image_id), 'gt_index': j, 'class': classes[label],
               'size_px': math.sqrt(max(float(box[2]) * width * float(box[3]) * height, 0.0)) * px,
               'cells': len(cells), 'selected_cells': len(chosen), 'covered': bool(len(chosen)),
               'covered_levels': '/'.join(LEVELS[k][6:] for k, c in enumerate(per_level) if is_selected[c].any()),
               'best_rank': int(rank[best]), 'best_rank_level': LEVELS[int(cell_level[best])],
               'enc_score': float(scores[cells, label].max()), 'max_init_iou': float(init_iou.max()) if q else 0.0,
               'best_final_iou': float(final_iou.max()) if q else 0.0,
               'detector_rank': None, 'detector_score': None, 'detector_level': None, 'detector_cell_in_box': None,
               'detector_dist_px': None, 'detector_init_iou': None, 'outcome': 'none'}
        row['size_bin'] = size_bin(row['size_px'])
        if good.any():
            det = int(torch.where(good, final_scores[:, label], torch.full_like(final_scores[:, label], -1)).argmax())
            src = int(selected[det])
            dx = (float(centre[src, 0]) - float(box[0])) * width * px
            dy = (float(centre[src, 1]) - float(box[1])) * height * px
            row.update(detector_rank=det, detector_score=float(final_scores[det, label]),
                       detector_level=LEVELS[int(cell_level[src])], detector_cell_in_box=bool((cells == src).any()),
                       detector_dist_px=math.hypot(dx, dy), detector_init_iou=float(init_iou[det]),
                       outcome='hit' if final_scores[det, label] >= threshold else 'low')
        rows.append(row)
    sel_level = cell_level[selected]
    in_class = {}
    for label, cells in class_cells.items():
        mask = torch.zeros(n, dtype=torch.bool)
        mask[torch.tensor(sorted(cells))] = True
        in_class[label] = mask[selected]
    any_box = torch.zeros(q, dtype=torch.bool)
    for mask in in_class.values():
        any_box |= mask
    budget = {'queries': q,
              'level_share': [float((sel_level == k).float().mean()) if q else None for k in range(len(shapes))],
              'class_share': {classes[label]: float(mask.float().mean()) for label, mask in sorted(in_class.items())},
              'background_share': float((~any_box).float().mean()) if q else None}
    return rows, budget


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def pct(part, whole):
    return 100.0 * part / whole if whole else None


def class_summary(rows, budgets, cls):
    g = [r for r in rows if r['class'] == cls]
    n = len(g)
    out = {'gts': n}
    if not n:
        return out
    count = lambda pred: sum(1 for r in g if pred(r))
    out['covered'] = pct(count(lambda r: r['covered']), n)
    for o in OUTCOMES:
        out[o] = pct(count(lambda r, o=o: r['outcome'] == o), n)
        for cov in (True, False):
            out[f'{"covered" if cov else "uncovered"}_{o}'] = pct(
                count(lambda r, o=o, cov=cov: r['outcome'] == o and r['covered'] == cov), n)
    unc = [r for r in g if not r['covered']]
    out['uncovered_best_rank_median'] = median([r['best_rank'] for r in unc])
    for near in NEAR_RANKS:
        out[f'uncovered_rank_lt{near}'] = pct(sum(1 for r in unc if r['best_rank'] < near), len(unc))
    out['selected_cells_median'] = median([r['selected_cells'] for r in g])
    out['enc_score_median'] = {o: median([r['enc_score'] for r in g if r['outcome'] == o]) for o in OUTCOMES}
    det = [r for r in g if r['detector_rank'] is not None]
    out['detector_level_share'] = {lv: pct(sum(1 for r in det if r['detector_level'] == lv), len(det)) for lv in LEVELS}
    out['detector_cell_in_box'] = pct(sum(1 for r in det if r['detector_cell_in_box']), len(det))
    out['detector_dist_px_median'] = median([r['detector_dist_px'] for r in det])
    out['detector_init_iou_median'] = median([r['detector_init_iou'] for r in det])
    out['detector_score_median_low'] = median([r['detector_score'] for r in det if r['outcome'] == 'low'])
    out['query_share_mean'] = mean([b['class_share'].get(cls) for b in budgets])
    sizes = {}
    for b in SIZE_BINS:
        s = [r for r in g if r['size_bin'] == b]
        sizes[b] = {'gts': len(s), 'covered': pct(sum(1 for r in s if r['covered']), len(s)),
                    **{o: pct(sum(1 for r in s if r['outcome'] == o), len(s)) for o in OUTCOMES}}
    out['sizes'] = sizes
    return out


def aggregate(rows, budgets, classes):
    order = list(FOCUS) + [c for c in classes if c not in FOCUS]
    return {'images': len(budgets), 'queries': budgets[0]['queries'] if budgets else None,
            'encoder_box_coverage': encoder_box_coverage(rows, classes),
            'level_share': {lv: mean([b['level_share'][k] for b in budgets]) for k, lv in enumerate(LEVELS)},
            'background_share': mean([b['background_share'] for b in budgets]),
            'classes': {c: class_summary(rows, budgets, c) for c in order}}


def encoder_box_coverage(rows, classes):
    """Fraction of GTs covered by any selected initial encoder box, before decoder refinement."""
    def counts(selected):
        total = len(selected)
        hits = {str(t): sum(row['max_init_iou'] >= t for row in selected) for t in (0.50, 0.75)}
        return {'gt': total, 'hits': hits, 'fraction': {k: n / total if total else None for k, n in hits.items()}}

    def by_size(selected):
        # COCO small range includes area = 32**2, after scaling original long side to 1280.
        return {'all': counts(selected), 'small': counts([r for r in selected if r['size_px'] <= 32])}

    return {'all_classes': by_size(rows),
            'per_class': {c: by_size([r for r in rows if r['class'] == c]) for c in classes}}


def fmt(value, digits=1):
    return '—' if value is None else f'{value:.{digits}f}'


def markdown(name, result):
    s = result['summary']
    lines = [f'## {name}', '',
             f'{result["images"]} 张验证图，{result["run"]["experiment"]} seed {result["run"]["seed"]}，'
             f'{result["run"]["weights"]}（第 {result["run"]["epoch"]} 轮），每张图 {s["queries"]} 个查询，'
             f'阈值 {result["threshold"]}。', '',
             '查询来自哪一层、落在哪里（每张图的平均占比 %；某类框上的占比只在有该类的图上平均）：', '',
             '| stride 8 | stride 16 | stride 32 | 不在任何框上 | ' +
             ' | '.join(f'{c} 框上' for c in s['classes']) + ' |',
             '|---|---|---|---|' + '---|' * len(s['classes']),
             '| ' + ' | '.join(fmt(None if s['level_share'][lv] is None else 100 * s['level_share'][lv])
                              for lv in LEVELS) +
             f' | {fmt(None if s["background_share"] is None else 100 * s["background_share"])} | ' +
             ' | '.join(fmt(None if e.get('query_share_mean') is None else 100 * e['query_share_mean'])
                        for e in s['classes'].values()) + ' |', '',
             '每类框的去向（% of GT；覆盖 = 选中的格子与框重叠）：', '',
             '| 类别 | GT | 覆盖 % | 检出 % | 低分 % | 没框 % | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 未覆盖·检出 | '
             '每框选中格数（中位） |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for cls, e in s['classes'].items():
        if not e['gts']:
            lines.append(f'| {cls} | 0 |' + ' — |' * 10)
            continue
        lines.append(f'| {cls} | {e["gts"]} | {fmt(e["covered"])} | {fmt(e["hit"])} | {fmt(e["low"])} | '
                     f'{fmt(e["none"])} | {fmt(e["covered_low"])} | {fmt(e["uncovered_low"])} | '
                     f'{fmt(e["covered_none"])} | {fmt(e["uncovered_none"])} | {fmt(e["uncovered_hit"])} | '
                     f'{fmt(e["selected_cells_median"], 0)} |')
    lines += ['', '检出查询从哪里来（有 IoU ≥ 0.5 查询的框；层占比 %，起点格在框内 %，起点格中心到框中心的距离和起点框 IoU 取中位数）：',
              '', '| 类别 | 有检出查询的框 | stride 8 | stride 16 | stride 32 | 起点在框内 % | 距离 px | 起点 IoU | 低分框的分数 |',
              '|---|---|---|---|---|---|---|---|---|']
    for cls, e in s['classes'].items():
        if not e['gts']:
            continue
        found = round(e['gts'] * (e['hit'] + e['low']) / 100)
        lines.append(f'| {cls} | {found} | ' + ' | '.join(fmt(e['detector_level_share'][lv]) for lv in LEVELS) +
                     f' | {fmt(e["detector_cell_in_box"])} | {fmt(e["detector_dist_px_median"])} | '
                     f'{fmt(e["detector_init_iou_median"], 2)} | {fmt(e["detector_score_median_low"], 3)} |')
    lines += ['', '没被选中的框差多少（框内格子的最好名次，0 为最高；编码器 GT 类分数按去向取中位数）：', '',
              '| 类别 | 未覆盖框 | 最好名次中位 | 名次 < 600 % | 名次 < 1200 % | 编码器分数·检出 | 编码器分数·低分 | 编码器分数·没框 |',
              '|---|---|---|---|---|---|---|---|']
    for cls, e in s['classes'].items():
        if not e['gts']:
            continue
        unc = round(e['gts'] * (100 - e['covered']) / 100)
        lines.append(f'| {cls} | {unc} | {fmt(e["uncovered_best_rank_median"], 0)} | '
                     f'{fmt(e["uncovered_rank_lt600"])} | {fmt(e["uncovered_rank_lt1200"])} | ' +
                     ' | '.join(fmt(e['enc_score_median'][o], 3) for o in OUTCOMES) + ' |')
    lines += ['', '按尺寸（长边 1280 像素下 sqrt(面积)）：GT 数，覆盖 / 检出 / 低分 / 没框 %', '',
              '| 类别 | ' + ' | '.join(SIZE_BINS) + ' |', '|---|' + '---|' * len(SIZE_BINS)]
    for cls in FOCUS:
        e = s['classes'].get(cls)
        if not e or not e['gts']:
            continue
        cells = []
        for b in SIZE_BINS:
            z = e['sizes'][b]
            cells.append('—' if not z['gts'] else
                         f'{z["gts"]}：{fmt(z["covered"], 0)} / {fmt(z["hit"], 0)} / {fmt(z["low"], 0)} / '
                         f'{fmt(z["none"], 0)}')
        lines.append(f'| {cls} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def read_boxes(path):
    with open(path, newline='') as handle:
        return {(int(r['image_id']), int(r['gt_index'])): r for r in csv.DictReader(handle)}


def transitions(ref, other):
    """For the focus classes: the reference's hits the other run misses, by the other run's outcome and coverage,
    and the other way round."""
    out = {}
    for cls in FOCUS:
        keys = [k for k, r in ref.items() if r['class'] == cls and k in other]
        lost = [other[k] for k in keys if ref[k]['outcome'] == 'hit' and other[k]['outcome'] != 'hit']
        gained = [k for k in keys if ref[k]['outcome'] != 'hit' and other[k]['outcome'] == 'hit']
        split = {f'{"covered" if cov else "uncovered"}_{o}': sum(
            1 for r in lost if r['outcome'] == o and (r['covered'] == 'True') == cov)
            for o in ('low', 'none') for cov in (True, False)}
        out[cls] = {'gts': len(keys), 'lost': len(lost), 'gained': len(gained), **split}
    return out


def summarize(directory, reference='A6_s42'):
    directory = Path(directory)
    results = sorted(p for p in directory.glob('*.json'))
    if not results:
        raise SystemExit(f'No query_trace results in {directory}')
    parts = ['# RT-DETR 的查询有没有选到小缺陷', '', SUMMARY_INTRO, '']
    ref_csv = directory / f'{reference}_boxes.csv'
    if ref_csv.exists():
        ref = read_boxes(ref_csv)
        parts += [f'## 与 {reference} 逐框对比', '',
                  f'“{reference} 检出、本运行没检出”的框按本运行的去向拆开（框数）；最后一列是反过来的框数。', '',
                  '| 运行 | 类别 | GT | 少检出 | 覆盖·低分 | 未覆盖·低分 | 覆盖·没框 | 未覆盖·没框 | 多检出 |',
                  '|---|---|---|---|---|---|---|---|---|']
        for path in results:
            if path.stem == reference or not (directory / f'{path.stem}_boxes.csv').exists():
                continue
            for cls, t in transitions(ref, read_boxes(directory / f'{path.stem}_boxes.csv')).items():
                parts.append(f'| {path.stem} | {cls} | {t["gts"]} | {t["lost"]} | {t["covered_low"]} | '
                             f'{t["uncovered_low"]} | {t["covered_none"]} | {t["uncovered_none"]} | {t["gained"]} |')
        parts.append('')
    for path in results:
        parts.append(markdown(path.stem, json.loads(path.read_text())))
    (directory / 'README.md').write_text('\n'.join(parts))
    print('WROTE', directory / 'README.md', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', help='run directory (or EXP_sSEED under the output root)')
    p.add_argument('--weights', default='best', choices=('best', 'last'))
    p.add_argument('--output', help='directory for <run>.json, <run>.md and <run>_boxes.csv')
    p.add_argument('--threshold', type=float, default=0.5, help='score threshold for hit / low')
    p.add_argument('--max-images', type=int, default=0, help='first N validation images (0: all)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--summarize', metavar='DIR', help='write DIR/README.md from the results in DIR')
    p.add_argument('--reference', default='A6_s42', help='run the summary compares every other run with, box by box')
    a = p.parse_args()
    if a.summarize:
        return summarize(common.resolve(a.summarize), a.reference)
    if not a.run or not a.output:
        raise SystemExit('--run and --output are required (or --summarize DIR)')
    fingerprint = common.verify_split()
    run = common.resolve(a.run)
    if not run.is_dir():
        run = common.resolve(common.matrix()['output_root']) / a.run
    import rtdetr_lib
    model, _, _, cfg, exp = rtdetr_lib.build_from_run(run)
    ck_path = run / ('best.pth' if a.weights == 'best' else 'checkpoint.pth')
    ck = torch.load(ck_path, map_location='cpu')
    if ck.get('evaluation_pending'):
        raise SystemExit(f'{ck_path} was saved before its epoch was validated')
    common.load_run_ema(model, ck, exp)
    model = model.to(a.device).eval()
    decoder = model.decoder
    captured = {}
    decoder.enc_score_head.register_forward_hook(lambda m, i, o: captured.__setitem__('enc_logits', o))
    original = decoder._get_decoder_input

    def traced(memory, spatial_shapes, *rest, **kwargs):
        out = original(memory, spatial_shapes, *rest, **kwargs)
        captured['shapes'] = [(int(h), int(w)) for h, w in spatial_shapes]
        captured['init_boxes'], captured['topk_logits'] = out[2], out[3]
        return out

    decoder._get_decoder_input = traced
    dataset = rtdetr_lib.ComparisonDataset('val', int(cfg['size']), training=False, normalize=False, experiment=exp)
    count = min(len(dataset), a.max_images) if a.max_images else len(dataset)
    classes = list(common.CLASSES)
    rows, budgets, started = [], [], time.time()
    with torch.inference_mode():
        for i in range(count):
            image, target = dataset[i]
            captured.clear()
            out = model(image[None].to(a.device))
            enc = captured['enc_logits']
            selected = torch.topk(enc.max(-1).values, decoder.num_queries, dim=1).indices  # as _get_decoder_input
            gathered = enc.gather(1, selected.unsqueeze(-1).repeat(1, 1, enc.shape[-1]))
            if not torch.equal(gathered, captured['topk_logits']):
                raise SystemExit('the recomputed query selection does not match the decoder input '
                                 f'({exp["id"]} may change _get_decoder_input)')
            h, w = [int(v) for v in target['orig_size']]
            r, budget = trace_image(enc[0].float().cpu(), selected[0].cpu(), captured['shapes'],
                                    captured['init_boxes'][0].float().cpu(), out['pred_boxes'][0].float().cpu(),
                                    out['pred_logits'][0].float().cpu(), target['boxes'], target['labels'], (w, h),
                                    classes, int(target['image_id']), a.threshold)
            rows += r
            budgets.append(budget)
            if i % 25 == 0:
                print('QUERY_TRACE', i + 1, count, f'{time.time() - started:.0f}s', flush=True)
    out_dir = common.resolve(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {'run': {'path': str(run), 'experiment': exp['id'], 'seed': cfg['seed'], 'weights': a.weights,
                      'epoch': int(ck['epoch']) + 1, 'checkpoint_sha256': common.sha256(ck_path)},
              'split': fingerprint, 'images': count, 'threshold': a.threshold, 'classes': classes,
              'summary': aggregate(rows, budgets, classes), 'seconds': round(time.time() - started, 1)}
    name = run.name
    (out_dir / f'{name}.json').write_text(json.dumps(result, indent=1, ensure_ascii=False))
    (out_dir / f'{name}.md').write_text(markdown(name, result))
    with open(out_dir / f'{name}_boxes.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            item = {k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()}
            item['encoder_iou_ge50'] = int(r['max_init_iou'] >= MATCH_IOU)
            item['decoder_iou_ge50'] = int(r['detector_rank'] is not None)
            item['detector_score_full'] = r['detector_score']
            writer.writerow(item)
    print('QUERY_TRACE_DONE', json.dumps({c: {k: round(e[k], 1) for k in ('covered', 'hit', 'low', 'none')}
                                          for c, e in result['summary']['classes'].items()
                                          if c in FOCUS and e['gts']}), flush=True)


if __name__ == '__main__':
    main()
