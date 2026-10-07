#!/usr/bin/env python
"""Collect all runs into the document's tables (8, 9, 10), convergence checks and the stage-2 plan.

    python summarize.py                 # writes <output_root>/summary/
    python summarize.py --plan-stage 2  # also prints the stage-2 commands for the chosen configs

Rules implemented from the document:
  * reported number = last-epoch EMA (eval/last_metrics.json); best-validation EMA is a reference
    column, and a best-last gap > 0.5 points is flagged (3.4);
  * convergence: over the final 20 epochs the validation AP50:95 varies by <= 0.3 points and is not
    still rising (3.3); for YOLO the curve is Ultralytics' native per-epoch mAP, and the 20 epochs
    after mosaic closes must not drop below the epoch-180 value by more than 0.3 points;
  * main table: the queue freezes its stage-2 recipe from seed-42 last-EMA AP50:95; additional
    seeds aggregate that recipe without reselecting a single-seed alternative. Without a frozen
    queue selection, the available candidate means determine the provisional choice;
  * mean +- std over seeds; "different" only if the mean gap exceeds the larger std and every
    shared seed points the same way, otherwise "comparable" (5.3).
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import common

WINDOW = 20
TOLERANCE = 0.3
BEST_LAST_GAP = 0.5
METRIC_KEYS = ('ap50_95', 'ap50', 'ar100', 'ar50_100')
WORKING_POINT_KEYS = ('recall_at_p90', 'miss_rate_at_fppi1')
MAIN_SCALES = ('RT-DETR-R50', 'RT-DETR-R18', 'YOLO26-n', 'YOLO26-l', 'YOLO26-x')
STAGE2_SCALES = ('RT-DETR-R50', 'RT-DETR-R18', 'YOLO26-l', 'YOLO26-x')
METRIC_LABELS = {'ap50_95': 'AP50:95', 'ap50': 'AP50', 'ar100': 'AR100', 'ar50_100': 'AR50_100',
                 'recall_at_p90': 'Recall@precision≥0.9', 'miss_rate_at_fppi1': 'Miss rate@1 FPPI'}
METRIC_PROTOCOL = {
    'units': 'percent (0..100)', 'area': 'all', 'max_detections': 100,
    'ap50_95': 'COCO AP, 101 recall points, IoU 0.50:0.05:0.95',
    'ap50': 'COCO AP, 101 recall points, IoU 0.50',
    'ar100': 'COCO maximum recall averaged over IoU 0.50:0.05:0.95, maxDets=100',
    'ar50_100': 'COCO maximum recall at IoU 0.50, maxDets=100',
    'recall_at_p90': 'Separate IoU 0.50 PR-curve working point at precision >= 0.9',
    'aggregation': 'Unweighted category mean; seed mean and sample std (ddof=1)',
    'missing_values': 'null / blank CSV / em dash; never substituted with zero',
    'single_seed_std': 'undefined (null), not evidence of zero variability',
}
FLOPS_PROTOCOL = {
    'flops_scope': 'partial: convolution, matrix multiplication and attention multiply-accumulate operations only',
    'excluded_operations': ['grid_sample', 'softmax', 'normalisation', 'interpolation', 'element-wise operations'],
    'convention': 'FLOPs = 2 * MACs, batch=1, input=1280x1280',
    'total_gflops': None,
    'total_gflops_note': 'Full-model GFLOPs have not been verified; gflops remains a compatibility field for partial GFLOPs',
}


def pts(x):
    return None if x is None else 100.0 * x


def metric_value(report, key, category=None):
    """Read old/new eval JSON without inventing missing recall metrics.

    Old COCO summary metrics[8] can recover overall AR100, but contains no
    per-class recall or IoU-0.50-only maximum recall. Those remain unavailable.
    """
    if not report:
        return None
    data = report if category is None else report.get('per_class', {}).get(category, {})
    value = data.get(key)
    if value is None and category is None:
        index = {'ap50_95': 0, 'ap50': 1, 'ap75': 2, 'ar100': 8}.get(key)
        summary = report.get('metrics', [])
        if index is not None and len(summary) > index:
            value = summary[index]
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) and 0 <= value <= 1 else None


def seed_metrics(report):
    return {
        'overall': {key: pts(metric_value(report, key)) for key in METRIC_KEYS},
        'per_class': {c: {key: pts(metric_value(report, key, c))
                          for key in METRIC_KEYS + WORKING_POINT_KEYS} for c in common.CLASSES},
    }


def load_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def curve(run, family):
    if family == 'rtdetr':
        path = run / 'metrics.jsonl'
        if not path.exists():
            return []
        return [(r['epoch'], 100 * r['coco_metrics'][0]) for r in map(json.loads, path.read_text().splitlines()) if r]
    path = run / 'results.csv'
    if not path.exists():
        return []
    rows = list(csv.DictReader(path.open()))
    key = next((k for k in rows[0] if k.strip() == 'metrics/mAP50-95(B)'), None) if rows else None
    return [(int(float(r['epoch'])), 100 * float(r[key])) for r in rows] if key else []


def convergence(points, family, planned):
    if len(points) < WINDOW:
        return {'status': 'incomplete', 'epochs': len(points), 'planned': planned}
    tail = points[-WINDOW:]
    values = [v for _, v in tail]
    xs = list(range(WINDOW))
    mx, my = statistics.mean(xs), statistics.mean(values)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, values)) / sum((x - mx) ** 2 for x in xs)
    rise = slope * (WINDOW - 1)
    spread = max(values) - min(values)
    report = {'epochs': len(points), 'planned': planned, 'last20_range_pts': spread, 'last20_fitted_rise_pts': rise,
              'converged': spread <= TOLERANCE and rise <= TOLERANCE / 2}
    report['status'] = 'converged' if report['converged'] else ('still_rising' if rise > TOLERANCE / 2 else 'fluctuating')
    if family == 'rtdetr' and report['status'] == 'still_rising':
        report['action'] = 'retrain with --epochs 200 --lr-drop 170 (doc 3.3)'
    if family == 'yolo' and len(points) >= 181:
        at180 = dict(points).get(180)
        after = [v for e, v in points if e > 180]
        report['mosaic_off_check'] = {'epoch180_pts': at180, 'mean_181_200_pts': statistics.mean(after),
                                      'dropped': at180 is not None and statistics.mean(after) < at180 - TOLERANCE}
    return report


def collect(mx):
    root = common.resolve(mx['output_root'])
    runs = {}
    for exp_id, exp in mx['experiments'].items():
        for seed in mx['seeds']:
            run = root / f'{exp_id}_s{seed}'
            last = load_json(run / 'eval/last_metrics.json')
            if not run.exists():
                continue
            meta = load_json(run / 'comparison_run.json') or {}
            best = load_json(run / 'eval/best_metrics.json')
            points = curve(run, exp['family'])
            entry = {'experiment': exp_id, 'seed': seed, 'run': str(run), 'last': last, 'best': best,
                     'epochs_planned': meta.get('epochs', exp['epochs']),
                     'convergence': convergence(points, exp['family'], meta.get('epochs', exp['epochs']))}
            last_ap, best_ap = metric_value(last, 'ap50_95'), metric_value(best, 'ap50_95')
            if last_ap is not None and best_ap is not None:
                gap = pts(best_ap - last_ap)
                entry['best_minus_last_pts'] = gap
                entry['best_last_flag'] = gap > BEST_LAST_GAP
            runs[(exp_id, seed)] = entry
    return runs


def stat(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return None
    return {'mean': statistics.mean(values), 'std': statistics.stdev(values) if len(values) > 1 else None,
            'n': len(values), 'values': values, 'std_ddof': 1}


def metric_stat(reports, key, category=None):
    values = {seed: pts(metric_value(report, key, category)) for seed, report in reports.items()}
    available = {seed: value for seed, value in values.items() if value is not None}
    result = stat(list(available.values()))
    if result:
        result['seeds'] = sorted(available)
    return result


def fmt(s, digits=2):
    if not s:
        return '—'
    return f"{s['mean']:.{digits}f}" + (f" ± {s['std']:.{digits}f}" if s['n'] > 1 else '') + ('' if s['n'] > 1 else ' (1 seed)')


def per_experiment(runs, mx):
    table = {}
    for exp_id, exp in mx['experiments'].items():
        done = {seed: r for (e, seed), r in runs.items() if e == exp_id and r['last']}
        if not done:
            continue
        reports = {seed: r['last'] for seed, r in done.items()}
        lasts = list(reports.values())
        classes = {c: {key: metric_stat(reports, key, c) for key in METRIC_KEYS + WORKING_POINT_KEYS}
                   for c in common.CLASSES}
        worst = {m.get('worst_class') for m in lasts} - {None}
        row = {'experiment': exp_id, 'title': exp['title'], 'seeds': sorted(done),
               **{key: metric_stat(reports, key) for key in METRIC_KEYS + ('ap75',)},
               'ap_small_1280': stat([pts(m.get('size_ap_1280', {}).get('small'))
                                     if m.get('size_ap_1280', {}).get('small', -1) is not None
                                     and m.get('size_ap_1280', {}).get('small', -1) >= 0 else None for m in lasts]),
               'worst_class_ap': stat([pts(metric_value(m, 'ap50_95', m.get('worst_class')))
                                      if m.get('worst_class') else None for m in lasts]),
               'worst_class': sorted(worst),
               # Keep the previous AP-only field for existing consumers and plotting.
               'per_class': {c: classes[c]['ap50_95'] for c in common.CLASSES},
               'per_class_metrics': classes,
               'val_boxes': {c: next((m.get('per_class', {}).get(c, {}).get('val_boxes') for m in lasts
                                      if m.get('per_class', {}).get(c, {}).get('val_boxes') is not None), None)
                             for c in common.CLASSES},
               'best_ckpt_ap50_95': stat([pts(metric_value(r['best'], 'ap50_95')) for r in done.values() if r['best']]),
               'by_seed': {seed: pts(metric_value(r['last'], 'ap50_95')) for seed, r in done.items()},
               'seed_metrics': {seed: seed_metrics(r['last']) for seed, r in done.items()},
               'epochs_planned': sorted({r.get('epochs_planned', exp['epochs']) for r in done.values()})}
        table[exp_id] = row
    return table


def recipe_label(exp):
    if exp['family'] == 'yolo':
        return {'heavy': '重增强', 'light': '轻增强'}[exp['augment']]
    if exp['resize'] == 'letterbox':
        return '保比例填充'
    return {'native': '原增强（拉伸）', 'official': '官方增强（拉伸）'}[exp['augment']]


def frozen_stage2_selection(mx):
    """Read the queue's declared selection, rejecting a different experiment matrix."""
    path = common.ROOT / 'reports/rtdetr_vs_yolo26/queue_status.json'
    if not path.is_file():
        return {}
    state = json.loads(path.read_text())
    selection = state.get('selected_stage2', {})
    if not selection:
        return {}
    if not isinstance(selection, dict) or set(selection) != set(STAGE2_SCALES):
        raise ValueError('Frozen stage-2 selection must contain exactly the four comparison scales')
    identity = state.get('identity', {})
    if identity.get('experiments') != mx['experiments'] or identity.get('main_table') != mx['main_table']:
        raise ValueError('Frozen stage-2 selection belongs to a different experiment matrix')
    for scale, key in selection.items():
        if key not in mx['main_table'][scale]:
            raise ValueError(f'{scale}: frozen stage-2 recipe is outside its declared candidates')
    return selection


def choose_main(table, mx, frozen_selection=None):
    frozen_selection = frozen_selection or {}
    for scale, key in frozen_selection.items():
        if scale not in STAGE2_SCALES or key not in mx['main_table'].get(scale, []):
            raise ValueError(f'{scale}: invalid frozen stage-2 recipe {key}')
    chosen = {}
    for scale, candidates in mx['main_table'].items():
        have = [c for c in candidates if c in table and table[c]['ap50_95']]
        if not have:
            continue
        if scale in frozen_selection:
            pick = frozen_selection[scale]
            if pick not in have:
                raise ValueError(f'{scale}: frozen recipe {pick} has no last-EMA result')
            expected = [42, *mx['stages'][2]['seeds']]
            source = 'frozen_stage2_seed42_last_EMA'
        else:
            pick = max(have, key=lambda c: table[c]['ap50_95']['mean'])
            expected = [42] if scale == 'YOLO26-n' else None
            source = 'available_candidate_mean'
        seeds = sorted(table[pick].get('seeds', table[pick]['ap50_95'].get('seeds', [])))
        chosen[scale] = {'experiment': pick, 'candidates': have, 'complete': len(have) == len(candidates),
                         'selection_source': source, 'seeds': seeds, 'seed_count': len(seeds),
                         'expected_seeds': expected,
                         'seed_complete': expected is not None and seeds == sorted(expected)}
    return chosen


def compare(a, b):
    """Rule of doc 5.3 for two per-experiment rows (AP50:95 in points)."""
    sa, sb = a['ap50_95'], b['ap50_95']
    diff = sa['mean'] - sb['mean']
    shared = sorted(s for s in set(a['by_seed']) & set(b['by_seed'])
                    if a['by_seed'][s] is not None and b['by_seed'][s] is not None)
    directions = {(a['by_seed'][s] > b['by_seed'][s]) for s in shared}
    consistent = len(directions) == 1 and len(shared) >= 2
    threshold = max(sa['std'] or 0.0, sb['std'] or 0.0)
    if sa['n'] < 2 or sb['n'] < 2:
        verdict = '单种子，暂不判断'
    elif abs(diff) > threshold and consistent:
        verdict = '前者更优' if diff > 0 else '后者更优'
    else:
        verdict = '相当'
    return {'diff_pts': diff, 'larger_std': threshold, 'shared_seeds': shared, 'direction_consistent': consistent,
            'verdict': verdict}


def interpret(table, chosen, prof):
    notes = []
    get = lambda scale: table[chosen[scale]['experiment']] if scale in chosen else None
    res = lambda scale: prof.get(mx_base_id(chosen[scale]['experiment'])) if scale in chosen else None
    r50, r18, yl, yx = get('RT-DETR-R50'), get('RT-DETR-R18'), get('YOLO26-l'), get('YOLO26-x')
    if r50 and yx and yl:
        vx, vl = compare(r50, yx), compare(r50, yl)
        p50, px = res('RT-DETR-R50'), res('YOLO26-x')
        cheaper = bool(p50 and px and p50['params_m'] < px['params_m'] and p50['gflops'] < px['gflops'])
        if min(r50['ap50_95']['n'], yx['ap50_95']['n'], yl['ap50_95']['n']) < 3:
            notes.append('主表配置还没有 3 个种子，先不按表 6 下结论。')
        elif vx['verdict'] == '前者更优' or (vx['verdict'] == '相当' and cheaper):
            notes.append(f"R50 对 YOLO26-x：{vx['verdict']}（差 {vx['diff_pts']:+.2f}）"
                         + ('，且参数量和部分算子 GFLOPs 都更少' if vx['verdict'] == '相当' else '') + ' → 表 6 第 1 行：选型成立。')
        elif vl['verdict'] == '后者更优':
            notes.append(f"R50 低于 YOLO26-l（差 {vl['diff_pts']:+.2f}）→ 表 6 第 3 行：差距主要来自规模，需重新考虑选型。")
        else:
            notes.append(f"R50 介于 YOLO26-l（{vl['diff_pts']:+.2f}）和 x（{vx['diff_pts']:+.2f}）之间"
                         + ('（与 x 相当但资源不更少）' if vx['verdict'] == '相当' else '')
                         + ' → 表 6 第 2 行：整体相当，需用小目标 AP、类别 AP 或工作点召回率支撑选型。')
    if r50 and r18:
        gap = r50['ap50_95']['mean'] - r18['ap50_95']['mean']
        within = (gap <= max(r50['ap50_95']['std'] or 0.0, r18['ap50_95']['std'] or 0.0)
                  and min(r50['ap50_95']['n'], r18['ap50_95']['n']) >= 3)
        notes.append(f"R18 比 R50 低 {gap:.2f} 点" + ('，在一个标准差内 → 表 6 第 4 行：后续改进可改用 R18。' if within else '。'))
    return notes


def stage2_commands(chosen, mx):
    lines = []
    for scale in ['RT-DETR-R50', 'RT-DETR-R18', 'YOLO26-l', 'YOLO26-x']:
        if scale not in chosen:
            lines.append(f'# {scale}: no stage-1 result yet')
            continue
        exp_id = chosen[scale]['experiment']
        for seed in mx['stages'][2]['seeds']:
            lines.append(f'bash rtdetr_vs_yolo26/run.sh train {exp_id} --seed {seed}   # {scale}')
    return lines


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def detailed_metric_rows(runs, mx):
    """Machine-readable percentages for each checkpoint/seed and each aggregate.

    Best checkpoints stay explicitly marked as references. Missing old fields
    retain None, and each aggregate records exactly which seeds provided it.
    """
    per_seed, aggregates = [], []
    for exp_id, exp in mx['experiments'].items():
        for checkpoint in ('last', 'best'):
            reports = {seed: r[checkpoint] for (e, seed), r in sorted(runs.items())
                       if e == exp_id and r.get(checkpoint)}
            for seed, report in reports.items():
                for category in (None, *common.CLASSES):
                    source = report.get('per_class', {}).get(category, {}) if category else {}
                    per_seed.append({
                        'experiment': exp_id, 'title': exp['title'], 'seed': seed,
                        'checkpoint': checkpoint, 'scope': 'class' if category else 'overall',
                        'class': category, 'val_boxes': source.get('val_boxes'),
                        **{key: pts(metric_value(report, key, category)) for key in METRIC_KEYS},
                        **{key: pts(metric_value(report, key, category)) if category else None
                           for key in WORKING_POINT_KEYS},
                        'units': 'percent', 'area': 'all', 'max_dets': 100,
                    })
            if not reports:
                continue
            for category in (None, *common.CLASSES):
                for key in METRIC_KEYS + (WORKING_POINT_KEYS if category else ()):
                    result = metric_stat(reports, key, category)
                    aggregates.append({
                        'experiment': exp_id, 'title': exp['title'], 'checkpoint': checkpoint,
                        'scope': 'class' if category else 'overall', 'class': category,
                        'metric': key, 'mean': result['mean'] if result else None,
                        'std': result['std'] if result else None, 'n': result['n'] if result else 0,
                        'seeds': result['seeds'] if result else [], 'std_ddof': 1,
                        'units': 'percent', 'area': 'all', 'max_dets': 100,
                    })
    return per_seed, aggregates


def write_metric_details(out, runs, mx):
    per_seed, aggregates = detailed_metric_rows(runs, mx)
    seed_header = ['experiment', 'title', 'seed', 'checkpoint', 'scope', 'class', 'val_boxes',
                   *METRIC_KEYS, *WORKING_POINT_KEYS, 'units', 'area', 'max_dets']
    aggregate_header = ['experiment', 'title', 'checkpoint', 'scope', 'class', 'metric', 'mean', 'std', 'n',
                        'seeds', 'std_ddof', 'units', 'area', 'max_dets']
    write_csv(out / 'per_seed_metrics.csv', seed_header, [[row.get(k) for k in seed_header] for row in per_seed])
    write_csv(out / 'aggregate_metrics.csv', aggregate_header,
              [[','.join(map(str, row[k])) if k == 'seeds' else row.get(k) for k in aggregate_header]
               for row in aggregates])
    common.save_json(out / 'metric_details.json', {'protocol': METRIC_PROTOCOL,
                                                  'per_seed': per_seed, 'aggregates': aggregates})
    return per_seed, aggregates


def append_seed_tables(md, per_seed, aggregates):
    md += ['', '## 每个种子的总体指标', '',
           'last 为主报告的最后一轮 EMA；best 为最佳验证权重的参考结果。所有指标单位为 %，缺失用 — 表示。', '',
           '| 实验 | Seed | 权重 | AP50:95 | AP50 | AR100 | AR50_100 |', '|---|---|---|---|---|---|---|']
    for row in per_seed:
        if row['scope'] == 'overall':
            cells = [row['experiment'], row['seed'], row['checkpoint'],
                     *[format_point(row[key]) for key in METRIC_KEYS]]
            md.append('| ' + ' | '.join(map(str, cells)) + ' |')
    md += ['', '## 每个种子的六类指标', '',
           '| 实验 | Seed | 权重 | 类别 | 验证集框数 | AP50:95 | AP50 | AR100 | AR50_100 | Recall@P≥0.9 |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for row in per_seed:
        if row['scope'] == 'class':
            cells = [row['experiment'], row['seed'], row['checkpoint'], row['class'],
                     row['val_boxes'] if row['val_boxes'] is not None else '—',
                     *[format_point(row[key]) for key in METRIC_KEYS + ('recall_at_p90',)]]
            md.append('| ' + ' | '.join(map(str, cells)) + ' |')
    md += ['', '## 全部配置、权重及类别的跨种子汇总', '',
           '均值 ± 样本标准差（ddof=1）；n 是该指标实际可用的种子数，单种子标准差未定义。', '',
           '| 实验 | 权重 | 范围/类别 | 指标 | 均值 ± 样本标准差 (%) | n | Seeds |',
           '|---|---|---|---|---|---|---|']
    for row in aggregates:
        result = {'mean': row['mean'], 'std': row['std'], 'n': row['n']} if row['n'] else None
        cells = [row['experiment'], row['checkpoint'], row['class'] or 'overall',
                 METRIC_LABELS[row['metric']], fmt(result), row['n'], ','.join(map(str, row['seeds'])) or '—']
        md.append('| ' + ' | '.join(map(str, cells)) + ' |')


def format_point(value):
    return '—' if value is None else f'{value:.2f}'


def plots(out, table, chosen, profile):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return ['matplotlib not available: plots skipped']
    gflops = {m['experiment']: m['gflops'] for m in (profile or {}).get('models', [])}
    fig, ax = plt.subplots(figsize=(6, 4))
    for family, scales, color in [('RT-DETR', ['RT-DETR-R18', 'RT-DETR-R50'], '#1f6feb'),
                                  ('YOLO26', ['YOLO26-n', 'YOLO26-l', 'YOLO26-x'], '#d9822b')]:
        xs, ys, es, labels = [], [], [], []
        for scale in scales:
            if scale in chosen:
                row = table[chosen[scale]['experiment']]
                g = gflops.get(chosen[scale]['experiment']) or gflops.get(mx_base_id(chosen[scale]['experiment']))
                if g:
                    xs.append(g), ys.append(row['ap50_95']['mean']), es.append(row['ap50_95']['std'] or 0.0), labels.append(scale)
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker='o', capsize=3, label=family, color=color)
            for x, y, label in zip(xs, ys, labels):
                ax.annotate(label.split('-')[-1], (x, y), textcoords='offset points', xytext=(4, 4), fontsize=8)
    ax.set_xlabel('Partial GFLOPs @1280 (FLOPs = 2×MACs)')
    ax.set_ylabel('AP50:95 (val, last-epoch EMA)')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'ap_vs_gflops.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    scales = [s for s in MAIN_SCALES if s in chosen]
    width = 0.8 / max(1, len(scales))
    for i, scale in enumerate(scales):
        row = table[chosen[scale]['experiment']]
        vals = [row['per_class'][c]['mean'] if row['per_class'][c] else float('nan') for c in common.CLASSES]
        errs = [(row['per_class'][c]['std'] or 0.0) if row['per_class'][c] else float('nan') for c in common.CLASSES]
        ax.bar([j + i * width for j in range(len(common.CLASSES))], vals, width, yerr=errs, capsize=2, label=scale)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(common.CLASSES))])
    ax.set_xticklabels(common.CLASSES)
    ax.set_ylabel('AP50:95')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'per_class_ap.png', dpi=160)
    plt.close(fig)
    return []


def mx_base_id(exp_id):
    # Recipes share the model of their main-table counterpart (B1_l -> A4, A6/B2 -> A1).
    return {'B1_l': 'A4', 'B1_x': 'A5', 'A6': 'A1', 'B2': 'A1'}.get(exp_id, exp_id)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output')
    p.add_argument('--plan-stage', type=int, choices=[2])
    a = p.parse_args()
    mx = common.matrix()
    root = common.resolve(mx['output_root'])
    out = Path(a.output) if a.output else root / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    runs = collect(mx)
    table = per_experiment(runs, mx)
    frozen_selection = frozen_stage2_selection(mx)
    chosen = choose_main(table, mx, frozen_selection)
    profile = load_json(root / 'profile.json')
    prof = {m['experiment']: m for m in (profile or {}).get('models', [])}
    md = ['# RT-DETR 与 YOLO26 对比结果（验证集，最后一轮 EMA 权重）', '',
          'AP/AR 均按 COCO area=all、maxDets=100 统计；每图先以 score≥0.001 保留最多 300 个预测。',
          'AP50:95 与 AR100 的 IoU 范围为 0.50:0.05:0.95；AP50 与 AR50_100 使用 IoU=0.50。',
          '总体是有效类别的等权均值。AR 为 COCO 最大召回，不是固定置信度或精确率下的召回。',
          '各数值单位为 %；跨种子报告均值 ± 样本标准差（ddof=1）。单种子标准差未定义。',
          '旧评估缺失字段保持为空；只能从旧 metrics[8] 补回总体 AR100。Recall@P≥0.9 单独列出。', '']
    md += ['GFLOPs 为部分算子统计：仅计卷积、矩阵乘及注意力乘加；不计 grid_sample、softmax、归一化、插值及逐元素运算。完整模型 GFLOPs 未验证。', '']
    if frozen_selection:
        md += ['主表沿用 seed 42 最后一轮 EMA 指标选定并冻结的方案；seed 43、44 只用于该方案的重复实验，'
               '不会因新增种子的均值降低而换回单种子方案。未齐三个种子时明确列出已有种子。YOLO26-n 为单种子规模参照。', '']

    md += ['## 表 8 主结果', '', '| 模型 | 增强方案 | 种子 | n | 轮数 | Params (M) | 部分算子 GFLOPs | AP50:95 | AP50 | AR100 | AR50_100 | AP_S (1280) | 最差类 AP |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    main_rows = []
    for scale, pick in chosen.items():
        exp = mx['experiments'][pick['experiment']]
        row = table[pick['experiment']]
        pr = prof.get(pick['experiment']) or prof.get(mx_base_id(pick['experiment'])) or {}
        cells = [scale, recipe_label(exp) + ('' if pick['complete'] else '（候选未齐）'),
                 ','.join(map(str, pick['seeds'])), pick['seed_count'],
                 '/'.join(map(str, row['epochs_planned'])),
                 f"{pr['params_m']:.2f}" if pr else '—', f"{pr['gflops']:.1f}" if pr else '—',
                 *[fmt(row[key]) for key in METRIC_KEYS], fmt(row['ap_small_1280']),
                 fmt(row['worst_class_ap']) + f" ({'/'.join(row['worst_class'])})"]
        md.append('| ' + ' | '.join(map(str, cells)) + ' |')
        main_rows.append(cells)
    write_csv(out / 'main_table.csv', ['model', 'recipe', 'seeds', 'seed_count', 'epochs', 'params_m', 'gflops',
                                     *METRIC_KEYS, 'ap_s_1280', 'worst_class_ap'], main_rows)

    md += ['', '## 表 9 各类别 AP 与 COCO 召回率', '']
    cols = [s for s in MAIN_SCALES if s in chosen]
    class_headers = [f"{scale} (n={chosen[scale]['seed_count']})" for scale in cols]
    md += ['| 类别 | 验证集框数 | 指标 | ' + ' | '.join(class_headers) + ' |', '|---|---|---|' + '---|' * len(cols)]
    class_rows = []
    for c in common.CLASSES:
        boxes = next((table[chosen[s]['experiment']]['val_boxes'][c] for s in cols), '—')
        for key in METRIC_KEYS:
            cells = [c, boxes if boxes is not None else '—', METRIC_LABELS[key]] + [
                fmt(table[chosen[s]['experiment']]['per_class_metrics'][c][key]) for s in cols]
            md.append('| ' + ' | '.join(map(str, cells)) + ' |')
            class_rows.append(cells)
    write_csv(out / 'per_class.csv', ['class', 'val_boxes', 'metric'] + cols, class_rows)

    md += ['', '## 表 10 受控实验', '', '| 对比 | 设置 1 | 设置 2 | AP50:95 差值（1−2） | 结论 |', '|---|---|---|---|---|']
    ctrl_rows = []
    for item in mx['controlled']:
        ra, rb = table.get(item['a']), table.get(item['b'])
        if ra and rb:
            c = compare(ra, rb)
            cells = [item['name'], f"{item['a']} {fmt(ra['ap50_95'])}", f"{item['b']} {fmt(rb['ap50_95'])}",
                     f"{c['diff_pts']:+.2f}", c['verdict']]
        else:
            cells = [item['name'], item['a'], item['b'], '—', '缺结果']
        md.append('| ' + ' | '.join(cells) + ' |')
        ctrl_rows.append(cells)
    write_csv(out / 'controlled.csv', ['comparison', 'setting1', 'setting2', 'diff_pts', 'verdict'], ctrl_rows)

    md += ['', '## 全部配置（含未入选方案，供读者判断选择带来的差异）', '',
           '| 编号 | 配置 | 种子 | AP50:95 | AP50 | AR100 | AR50_100 | 最佳 checkpoint AP50:95（参考） |',
           '|---|---|---|---|---|---|---|---|']
    for exp_id, row in table.items():
        md.append(f"| {exp_id} | {row['title']} | {','.join(map(str, row['seeds']))} | {fmt(row['ap50_95'])} | "
                  f"{fmt(row['ap50'])} | {fmt(row['ar100'])} | {fmt(row['ar50_100'])} | {fmt(row['best_ckpt_ap50_95'])} |")

    per_seed, aggregates = write_metric_details(out, runs, mx)
    append_seed_tables(md, per_seed, aggregates)

    md += ['', '## 收敛检查（3.3）与取权重检查（3.4）', '', '| 运行 | 轮数 | 末 20 轮极差 | 末 20 轮拟合上升 | 状态 | 最佳−最后 | 备注 |',
           '|---|---|---|---|---|---|---|']
    for (exp_id, seed), r in sorted(runs.items()):
        cv = r['convergence']
        notes = []
        if cv.get('action'):
            notes.append(cv['action'])
        if cv.get('mosaic_off_check', {}).get('dropped'):
            notes.append('关闭 mosaic 后下降')
        if r.get('best_last_flag'):
            notes.append('最佳与最后相差 > 0.5，需在收敛检查中说明')
        if not r['last']:
            notes.append('未评估')
        md.append(f"| {exp_id}_s{seed} | {cv.get('epochs')}/{cv.get('planned')} | "
                  f"{cv.get('last20_range_pts', float('nan')):.2f} | {cv.get('last20_fitted_rise_pts', float('nan')):.2f} | "
                  f"{cv['status']} | {r.get('best_minus_last_pts', float('nan')):+.2f} | {'；'.join(notes)} |")
    md += ['', 'YOLO 的曲线是 Ultralytics 原生逐轮 mAP50-95，RT-DETR 的曲线是统一评估脚本的逐轮结果。', '']

    notes = interpret(table, chosen, prof)
    if notes:
        md += ['## 判读提示（表 6，自动生成，需人工确认）', ''] + [f'- {n}' for n in notes] + ['']
    md += plots(out, table, chosen, profile)
    plan = stage2_commands(chosen, mx)
    md += ['## 第 2 轮命令（按上表入选的方案）', '', '```bash', *plan, '```', '']
    (out / 'summary.md').write_text('\n'.join(md), encoding='utf-8')
    common.save_json(out / 'summary.json', {'metric_protocol': METRIC_PROTOCOL,
                                            'flops_protocol': FLOPS_PROTOCOL,
                                            'frozen_stage2_selection': frozen_selection,
                                            'per_experiment': table, 'main_table_choice': chosen,
                                            'per_seed_metrics': per_seed, 'aggregate_metrics': aggregates,
                                            'runs': {f'{e}_s{s}': r for (e, s), r in runs.items()},
                                            'interpretation': notes, 'stage2_commands': plan})
    print('\n'.join(md))
    if a.plan_stage:
        print('\n'.join(plan))
    print('SUMMARY_WRITTEN', out)


if __name__ == '__main__':
    main()
