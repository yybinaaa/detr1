#!/usr/bin/env python
"""Where the encoder-feature distillation losses put their weight (no training, validation images).

    bash rtdetr_vs_yolo26/run.sh feature-focus --run KDGF18_s42 --output DIR   # one student against A6
    bash rtdetr_vs_yolo26/run.sh feature-focus --summarize DIR                 # README.md over DIR's students

Relative paths are under the server root (DETR_ROOT); --run also takes EXP_sSEED under the output root.

Issue 108's smoke runs put 99.98% (FGD18) and 99.1% (FGDN18, standardised maps) of FGD's spatial
attention, softmax(mean_c |f| / 0.5) over the cells, on a single cell of the teacher's stride-8 map. This
script measures, on the validation images at the training input, how concentrated the teacher's encoder maps
are and where the feature losses of KDGF18 (CWD), PKD18 (PKD) and FGD would put their weight: on a few
outlier cells, or on the defects.

For every image and encoder level (strides 8, 16, 32) it records
  * the teacher's map: the share of FGD's spatial attention (T = 0.5) on its largest cell, for the raw and
    the standardised map; the largest over the median of mean_c |f|; whether the largest cell lies on the
    outer ring of cells or inside a box; how much of CWD's per-channel spatial softmax (T = 1) sits in the
    top 1% of cells of each channel; and the share of that softmax inside the boxes of each class;
  * the student against the teacher: how CWD's gradient on the student's map (per cell the sum over
    channels of |p_s - p_t|, since d KL / d s = (p_s - p_t) / T; the per-cell terms of the KL itself can be
    negative) and the per-cell PKD term (sum over channels of the squared difference of the standardised
    maps) divide between the teacher's outlier cells (its top 1% cells by mean_c |f|, at least one) and
    the boxes of each class.
A cell belongs to a class's boxes when its rectangle overlaps one of them. Standardisation is per image
(one image per batch here; training standardises over the batch of 6). Shares inside boxes are compared
with the boxes' share of the cells (enrichment = share / area), averaged over the images with that class.
The teacher is frozen A6 from the pinned checkpoint (distill.build_teacher), the student is the run's
best EMA, both built the way training builds them.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

import common

LEVELS = ('stride8', 'stride16', 'stride32')
TEACHER_KEYS = ('teacher', 'teacher_native_config', 'teacher_weights', 'teacher_weights_sha256')
FGD_TEMP = 0.5  # FGD's released temperature (distill.FGD18)
CWD_TAU = 1.0  # KDGF18's
OUTLIER_SHARE = 0.01
SUMMARY_INTRO = ('验证集、训练输入尺寸，老师为冻结的 A6，学生为各运行的 best EMA。FGD 注意力是 softmax(mean_c |f| / 0.5)；'
                 'CWD 目标是每个通道在格子上的 softmax(f / 1)；离群格是老师 mean_c |f| 最大的 1% 格子（至少一格）；'
                 'CWD 梯度是学生每格 Σ_c |p_s − p_t|；格子与框有重叠就算在框内；标准化按单张图做（训练时按 6 张一批）。'
                 '生成命令见 feature_focus.py 开头。')


def standardize(f):
    """[C, H, W] map with every channel at zero mean and unit (unbiased) standard deviation, as distill.pkd_norm
    does over a batch."""
    c = f.shape[0]
    x = f.float().reshape(c, -1)
    x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
    return x.reshape(f.shape)


def cell_masks(boxes, labels, h, w, num_classes):
    """[num_classes, h, w] bool: cells whose rectangle overlaps a box of the class (a box smaller than a cell still
    takes the cell it lies in); boxes normalised cxcywh."""
    masks = torch.zeros(num_classes, h, w, dtype=torch.bool)
    if not len(boxes):
        return masks
    b = boxes.float()
    x0, x1 = (b[:, 0] - b[:, 2] / 2) * w, (b[:, 0] + b[:, 2] / 2) * w
    y0, y1 = (b[:, 1] - b[:, 3] / 2) * h, (b[:, 1] + b[:, 3] / 2) * h
    xs = torch.arange(w, dtype=torch.float32)
    ys = torch.arange(h, dtype=torch.float32)
    eps = 1e-4  # in cells: a box edge that lands on a cell edge (up to rounding) does not take the next cell
    inside_x = (xs[None] < x1[:, None] - eps) & (xs[None] + 1 > x0[:, None] + eps)  # [K, w]
    inside_y = (ys[None] < y1[:, None] - eps) & (ys[None] + 1 > y0[:, None] + eps)  # [K, h]
    cover = inside_y[:, :, None] & inside_x[:, None, :]
    for k, cls in enumerate(labels.tolist()):
        masks[cls] |= cover[k]
    return masks


def top_cells(score, share):
    """Indices (flattened) of the largest `share` of the cells, at least one."""
    n = score.numel()
    return torch.topk(score.flatten(), max(1, int(round(n * share)))).indices


def teacher_stats(t, masks):
    """Concentration of one teacher map [C, H, W] and where CWD's target mass lies."""
    c, h, w = t.shape
    t = t.float()
    act = t.abs().mean(0)  # mean_c |f| per cell, FGD's spatial value
    att = F.softmax(act.flatten() / FGD_TEMP, 0)
    att_std = F.softmax(standardize(t).abs().mean(0).flatten() / FGD_TEMP, 0)
    top = int(act.flatten().argmax())
    row, col = divmod(top, w)
    p = F.softmax(t.reshape(c, -1) / CWD_TAU, 1)  # CWD target: per channel over the cells
    k = max(1, int(round(h * w * OUTLIER_SHARE)))
    flat = masks.reshape(masks.shape[0], -1)
    return {
        'fgd_top_cell': float(att.max()), 'fgd_top_cell_std': float(att_std.max()),
        'act_max_over_median': float(act.max() / act.median().clamp(min=1e-12)),
        'top_on_border': row in (0, h - 1) or col in (0, w - 1),
        'top_in_box': bool(flat[:, top].any()), 'top_cell': (row, col),
        'cwd_top1pct_mass': float(p.topk(k, 1).values.sum(1).mean()),
        'cwd_class_mass': [float(p[:, m].sum(1).mean()) if m.any() else None for m in flat],
        'class_area': [float(m.float().mean()) if m.any() else None for m in flat],
    }


def pair_stats(s, t, masks):
    """How CWD's gradient (per cell, sum over channels of |p_s - p_t|) and the per-cell PKD term of a student map
    against the teacher's split between the teacher's outlier cells and the boxes of each class."""
    c, h, w = t.shape
    s, t = s.float(), t.float()
    out_idx = top_cells(t.abs().mean(0), OUTLIER_SHARE)
    ps, pt = F.softmax(s.reshape(c, -1) / CWD_TAU, 1), F.softmax(t.reshape(c, -1) / CWD_TAU, 1)
    cwd = (ps - pt).abs().sum(0)  # per cell, summed over channels
    pkd = ((standardize(s) - standardize(t)) ** 2).sum(0).flatten()
    flat = masks.reshape(masks.shape[0], -1)
    res = {}
    for name, cell in (('cwd', cwd), ('pkd', pkd)):
        total = cell.sum()
        if not total > 0:
            res[name] = None
            continue
        res[name] = {'total': float(total), 'outlier_share': float(cell[out_idx].sum() / total),
                     'class_share': [float(cell[m].sum() / total) if m.any() else None for m in flat]}
    return res


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def median(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def aggregate(rows, classes):
    """Per level: medians of the concentration figures, shares of top cells on the border or in a box, and per
    class the CWD target mass, the CWD / PKD loss shares and their enrichment over the class's area."""
    summary = {}
    for li, level in enumerate(LEVELS):
        ts = [r['teacher'][li] for r in rows]
        ss = [r['student'][li] for r in rows]
        ps = [r['pair'][li] for r in rows]
        entry = {
            'images': len(rows),
            'fgd_top_cell_median': median(x['fgd_top_cell'] for x in ts),
            'fgd_top_cell_std_median': median(x['fgd_top_cell_std'] for x in ts),
            'act_max_over_median_median': median(x['act_max_over_median'] for x in ts),
            'top_on_border_share': mean(float(x['top_on_border']) for x in ts),
            'top_in_box_share': mean(float(x['top_in_box']) for x in ts),
            'most_common_top_cells': [[list(cell), n] for cell, n in
                                      Counter(tuple(x['top_cell']) for x in ts).most_common(5)],
            'cwd_top1pct_mass_mean': mean(x['cwd_top1pct_mass'] for x in ts),
            'student_fgd_top_cell_median': median(x['fgd_top_cell'] for x in ss),
            'student_top_on_border_share': mean(float(x['top_on_border']) for x in ss),
            'student_top_same_cell_share': mean(float(x['top_cell'] == y['top_cell']) for x, y in zip(ss, ts)),
            'outlier_share': {name: mean(p[name]['outlier_share'] for p in ps if p[name]) for name in ('cwd', 'pkd')},
            'classes': {},
        }
        for ci, cls in enumerate(classes):
            area = [x['class_area'][ci] for x in ts]
            rec = {'images': sum(a is not None for a in area), 'area_mean': mean(area),
                   'cwd_target_mass_mean': mean(x['cwd_class_mass'][ci] for x in ts)}
            rec['cwd_target_enrichment'] = mean(x['cwd_class_mass'][ci] / x['class_area'][ci]
                                                for x in ts if x['class_area'][ci])
            for name in ('cwd', 'pkd'):
                pairs = [(p[name]['class_share'][ci], x['class_area'][ci]) for p, x in zip(ps, ts)
                         if p[name] and x['class_area'][ci]]
                rec[f'{name}_loss_share_mean'] = mean(sh for sh, _ in pairs)
                rec[f'{name}_loss_enrichment'] = mean(sh / a for sh, a in pairs)
            entry['classes'][cls] = rec
        summary[level] = entry
    return summary


def fmt(value, digits=3, pct=False):
    if value is None:
        return '—'
    return f'{value * 100:.1f}' if pct else f'{value:.{digits}g}'


def markdown(name, result):
    lines = [f'## {name}', '', f'学生 `{result["student"]["run"]}`（{result["student"]["weights"]}），老师 '
             f'{result["teacher"]["teacher"]}（`{result["teacher"]["sha256"][:12]}`），验证图 {result["images"]} 张。', '',
             '| 层 | FGD 注意力最大格占比 %（原始 / 标准化，中位） | 最大/中位 mean\\|f\\| | 最大格在边缘 % | 最大格在框内 % | CWD 目标在前 1% 格的质量 % | CWD 梯度在离群格 % | PKD 损失在离群格 % | 学生最大格占比 %（中位） | 学生最大格与老师同格 % |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for level, e in result['summary'].items():
        lines.append(f'| {level} | {fmt(e["fgd_top_cell_median"], pct=True)} / {fmt(e["fgd_top_cell_std_median"], pct=True)} | '
                     f'{fmt(e["act_max_over_median_median"])} | {fmt(e["top_on_border_share"], pct=True)} | '
                     f'{fmt(e["top_in_box_share"], pct=True)} | {fmt(e["cwd_top1pct_mass_mean"], pct=True)} | '
                     f'{fmt(e["outlier_share"]["cwd"], pct=True)} | {fmt(e["outlier_share"]["pkd"], pct=True)} | '
                     f'{fmt(e["student_fgd_top_cell_median"], pct=True)} | {fmt(e["student_top_same_cell_share"], pct=True)} |')
    lines += ['', '各类框内（含该类的图上平均；富集 = 占比 / 框所占格子比例，1 表示与面积相当）：', '',
              '| 层 | 类别 | 图数 | 框占格子 % | CWD 目标质量 % | CWD 目标富集 | CWD 梯度占比 % | CWD 梯度富集 | PKD 损失占比 % | PKD 损失富集 |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for level, e in result['summary'].items():
        for cls, r in e['classes'].items():
            lines.append(f'| {level} | {cls} | {r["images"]} | {fmt(r["area_mean"], pct=True)} | '
                         f'{fmt(r["cwd_target_mass_mean"], pct=True)} | {fmt(r["cwd_target_enrichment"])} | '
                         f'{fmt(r["cwd_loss_share_mean"], pct=True)} | {fmt(r["cwd_loss_enrichment"])} | '
                         f'{fmt(r["pkd_loss_share_mean"], pct=True)} | {fmt(r["pkd_loss_enrichment"])} |')
    lines += ['', '老师最大格最常出现的位置（行, 列：图数）：' + '；'.join(
        f'{level} ' + '、'.join(f'({c[0]}, {c[1]})：{n}' for c, n in e['most_common_top_cells'])
        for level, e in result['summary'].items()), '']
    return '\n'.join(lines)


def summarize(directory):
    directory = Path(directory)
    results = sorted(directory.glob('*.json'))
    if not results:
        raise SystemExit(f'No feature_focus results in {directory}')
    parts = ['# 编码器特征蒸馏的权重落在哪里', '', SUMMARY_INTRO, '']
    for path in results:
        parts.append(markdown(path.stem, json.loads(path.read_text())))
    (directory / 'README.md').write_text('\n'.join(parts) + '\n')
    print('WROTE', directory / 'README.md', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', help='student run directory (or EXP_sSEED under the output root)')
    p.add_argument('--weights', default='best', choices=('best', 'last'))
    p.add_argument('--teacher-exp', default='KDG18', help='distillation entry whose teacher keys name the teacher')
    p.add_argument('--output', help='directory for <run>.json and <run>.md')
    p.add_argument('--max-images', type=int, default=0, help='first N validation images (0: all)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--summarize', metavar='DIR', help='write DIR/README.md from the results in DIR')
    a = p.parse_args()
    if a.summarize:
        return summarize(common.resolve(a.summarize))
    if not a.run or not a.output:
        raise SystemExit('--run and --output are required (or --summarize DIR)')
    fingerprint = common.verify_split()
    run = common.resolve(a.run)
    if not run.is_dir():
        run = common.resolve(common.matrix()['output_root']) / a.run
    import distill
    import rtdetr_lib
    model, _, _, cfg, exp = rtdetr_lib.build_from_run(run)
    ck_path = run / ('best.pth' if a.weights == 'best' else 'checkpoint.pth')
    ck = torch.load(ck_path, map_location='cpu')
    if ck.get('evaluation_pending'):
        raise SystemExit(f'{ck_path} was saved before its epoch was validated')
    common.load_run_ema(model, ck, exp)
    teacher_distill = common.experiment(a.teacher_exp)['distill']
    teacher, record = distill.build_teacher({k: teacher_distill[k] for k in TEACHER_KEYS}, a.device)
    model = model.to(a.device).eval()
    captured = {}
    model.encoder.register_forward_hook(lambda m, i, o: captured.__setitem__('s', o))
    teacher.encoder.register_forward_hook(lambda m, i, o: captured.__setitem__('t', o))
    dataset = rtdetr_lib.ComparisonDataset('val', int(cfg['size']), training=False, normalize=False, experiment=exp)
    count = min(len(dataset), a.max_images) if a.max_images else len(dataset)
    classes = list(common.CLASSES)
    rows, started = [], time.time()
    with torch.inference_mode():
        for i in range(count):
            image, target = dataset[i]
            x = image[None].to(a.device)
            model(x)
            teacher(x)
            s_feats, t_feats = captured['s'], captured['t']
            if len(s_feats) != len(LEVELS) or any(sf.shape != tf.shape for sf, tf in zip(s_feats, t_feats)):
                raise SystemExit(f'student maps {[tuple(f.shape) for f in s_feats]} != teacher maps '
                                 f'{[tuple(f.shape) for f in t_feats]}')
            row = {'image_id': int(target['image_id']), 'teacher': [], 'student': [], 'pair': []}
            for sf, tf in zip(s_feats, t_feats):
                sf, tf = sf[0].cpu(), tf[0].cpu()
                masks = cell_masks(target['boxes'], target['labels'], tf.shape[1], tf.shape[2], len(classes))
                row['teacher'].append(teacher_stats(tf, masks))
                row['student'].append(teacher_stats(sf, masks))
                row['pair'].append(pair_stats(sf, tf, masks))
            rows.append(row)
            if i % 25 == 0:
                print('FEATURE_FOCUS', i + 1, count, f'{time.time() - started:.0f}s', flush=True)
    out = common.resolve(a.output)
    out.mkdir(parents=True, exist_ok=True)
    result = {'student': {'run': str(run), 'experiment': exp['id'], 'seed': cfg['seed'], 'weights': a.weights,
                          'epoch': int(ck['epoch']) + 1, 'checkpoint_sha256': common.sha256(ck_path)},
              'teacher': record, 'split': fingerprint, 'images': count, 'classes': classes,
              'settings': {'fgd_temperature': FGD_TEMP, 'cwd_tau': CWD_TAU, 'outlier_share': OUTLIER_SHARE},
              'summary': aggregate(rows, classes), 'seconds': round(time.time() - started, 1)}
    name = run.name
    (out / f'{name}.json').write_text(json.dumps(result, indent=1, ensure_ascii=False))
    (out / f'{name}.md').write_text(markdown(name, result) + '\n')
    print('FEATURE_FOCUS_DONE', json.dumps({level: {k: e[k] for k in ('fgd_top_cell_median', 'top_on_border_share',
                                                                       'outlier_share')}
                                            for level, e in result['summary'].items()}), flush=True)


if __name__ == '__main__':
    main()
