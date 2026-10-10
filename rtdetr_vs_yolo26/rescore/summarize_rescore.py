#!/usr/bin/env python
"""Rescoring variants against the detector itself, over seeds (any environment with numpy).

    python rescore/summarize_rescore.py --exp A6 --seeds 42 43 44 --weights best \
        --variants identity valcv_tabpfn-v2 train_tabpfn-v2 valcv_logreg train_logreg --output <dir>

Reads <run>/eval/<weights>_metrics.json (the detector, "baseline") and, per variant,
<run>/rescore/<weights>_<variant>/metrics.json and report.json. Writes summary.md, summary.csv and
summary.json: overall AP50:95 / AP50 / AP75 / AR100 / AP_S (1280), per-class AP50:95, the ranking
AUC of detector and rescored scores, each as mean ± sample std (ddof=1) over seeds in percent, and
the paired difference to the baseline. Missing files are listed, never filled with zeros.

Pre-declared rule (as for C1 in issue #34): a variant counts as an improvement when its mean paired
AP50:95 gain exceeds twice the baseline's seed standard deviation. identity must reproduce the
baseline (|difference| <= 0.01 points on every reported metric).
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from rescore import candidates  # noqa: E402

OVERALL = [('ap50_95', 'AP50:95'), ('ap50', 'AP50'), ('ap75', 'AP75'), ('ar100', 'AR100'), ('ap_s', 'AP_S(1280)')]
IDENTITY_TOLERANCE = 1e-4  # proportions, i.e. 0.01 points


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    m = sum(values) / len(values)
    s = math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else None
    return m, s, len(values)


def fmt(m, s, scale=100.0, digits=2):
    if m is None:
        return '—'
    return f'{m * scale:.{digits}f}' + (f' ± {s * scale:.{digits}f}' if s is not None else '')


def metric_values(metrics, classes):
    """Proportions; COCO's -1 (no GT in that slice) becomes None like an absent category."""
    out = {key: metrics.get(key) for key, _ in OVERALL if key != 'ap_s'}
    out['ap_s'] = (metrics.get('size_ap_1280') or {}).get('small')
    for name in classes:
        out[f'class/{name}'] = (metrics.get('per_class') or {}).get(name, {}).get('ap50_95')
    return {k: None if v is None or v < 0 else v for k, v in out.items()}


def load_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp', default='A6')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--weights', default='best')
    p.add_argument('--variants', nargs='+', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    classes = common.CLASSES
    out_dir = common.resolve(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = candidates.weights_tag(a.weights)
    missing, per_seed = [], {}
    names = ['baseline'] + a.variants
    for seed in a.seeds:
        run = common.run_dir(a.exp, seed)
        base = load_json(run / 'eval' / f'{tag}_metrics.json')
        if base is None:
            missing.append(str(run / 'eval' / f'{tag}_metrics.json'))
            continue
        per_seed[seed] = {'baseline': {'metrics': metric_values(base, classes), 'report': None}}
        for variant in a.variants:
            vdir = candidates.rescore_dir(run) / f'{tag}_{variant}'
            metrics, report = load_json(vdir / 'metrics.json'), load_json(vdir / 'report.json')
            if metrics is None:
                missing.append(str(vdir / 'metrics.json'))
                continue
            per_seed[seed][variant] = {'metrics': metric_values(metrics, classes), 'report': report}

    keys = [k for k, _ in OVERALL] + [f'class/{n}' for n in classes]
    table = {}
    for name in names:
        row = {}
        for key in keys:
            vals = [per_seed[s][name]['metrics'][key] for s in per_seed if name in per_seed[s]]
            diffs = [per_seed[s][name]['metrics'][key] - per_seed[s]['baseline']['metrics'][key]
                     for s in per_seed if name in per_seed[s]
                     and per_seed[s][name]['metrics'][key] is not None
                     and per_seed[s]['baseline']['metrics'][key] is not None]
            m, sd, n = mean_std(vals)
            dm, dsd, _ = mean_std(diffs)
            row[key] = {'mean': m, 'std': sd, 'n': n, 'diff_mean': dm, 'diff_std': dsd,
                        'diff_max_abs': max((abs(d) for d in diffs), default=None)}
        aucs = {}
        for scope in ['all'] + classes:
            old = [per_seed[s][name]['report']['ranking'][scope]['auc_detector'] for s in per_seed
                   if name in per_seed[s] and (per_seed[s][name]['report'] or {}).get('ranking')]
            new = [per_seed[s][name]['report']['ranking'][scope]['auc_rescored'] for s in per_seed
                   if name in per_seed[s] and (per_seed[s][name]['report'] or {}).get('ranking')]
            aucs[scope] = {'detector': mean_std(old)[:2], 'rescored': mean_std(new)[:2]}
        table[name] = {'metrics': row, 'auc': aucs, 'seeds': [s for s in per_seed if name in per_seed[s]]}

    base_sd = table['baseline']['metrics']['ap50_95']['std']
    threshold = 2 * base_sd if base_sd is not None else None
    verdicts = {}
    for name in a.variants:
        row = table[name]['metrics']
        if name.startswith('identity'):
            worst = max((row[k]['diff_max_abs'] for k in keys if row[k]['diff_max_abs'] is not None), default=None)
            verdicts[name] = {'kind': 'identity check', 'max_abs_diff': worst,
                              'passed': worst is not None and worst <= IDENTITY_TOLERANCE}
        else:
            gain = row['ap50_95']['diff_mean']
            verdicts[name] = {'kind': 'improvement rule', 'ap50_95_gain': gain, 'threshold': threshold,
                              'improvement': None if gain is None or threshold is None else gain > threshold}

    lines = [f'# TabPFN 重打分汇总：{a.exp}（{tag} 权重）', '',
             f'种子：{", ".join(map(str, per_seed))}；数值为百分比，均值 ± 样本标准差（ddof=1）；'
             'Δ 为同一种子上与检测器原分数（baseline）的配对差。', '']
    lines += ['## 总体', '', '| 方案 | n | ' + ' | '.join(lbl for _, lbl in OVERALL) + ' | Δ AP50:95 |',
              '| --- | --- | ' + ' | '.join('---' for _ in OVERALL) + ' | --- |']
    for name in names:
        row = table[name]['metrics']
        delta = '—' if name == 'baseline' else fmt(row['ap50_95']['diff_mean'], row['ap50_95']['diff_std'])
        lines.append(f'| {name} | {row["ap50_95"]["n"]} | ' +
                     ' | '.join(fmt(row[k]['mean'], row[k]['std']) for k, _ in OVERALL) + f' | {delta} |')
    lines += ['', '## 各类 AP50:95（括号内为与 baseline 的配对差均值）', '',
              '| 方案 | ' + ' | '.join(classes) + ' |', '| --- | ' + ' | '.join('---' for _ in classes) + ' |']
    for name in names:
        row = table[name]['metrics']
        cells = []
        for c in classes:
            cell = fmt(row[f'class/{c}']['mean'], row[f'class/{c}']['std'])
            if name != 'baseline' and row[f'class/{c}']['diff_mean'] is not None:
                cell += f' ({row[f"class/{c}"]["diff_mean"] * 100:+.2f})'
            cells.append(cell)
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## 排序 AUC（重打分行内“命中 / 未命中”，检测器分数 → 新分数）', '',
              '| 方案 | ' + ' | '.join(['all'] + classes) + ' |', '| --- | ' + ' | '.join('---' for _ in ['all'] + classes) + ' |']
    for name in a.variants:
        if name.startswith('identity'):
            continue
        cells = []
        for scope in ['all'] + classes:
            (om, _), (nm, _) = table[name]['auc'][scope]['detector'], table[name]['auc'][scope]['rescored']
            cells.append('—' if om is None or nm is None else f'{om:.3f} → {nm:.3f}')
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## 判定', '',
              f'改进阈值：baseline AP50:95 种子标准差的 2 倍 = {fmt(threshold, None)} 个百分点。', '']
    for name, v in verdicts.items():
        if v['kind'] == 'identity check':
            lines.append(f'- {name}：最大绝对差 {fmt(v["max_abs_diff"], None, digits=4)} 点，'
                         f'{"通过" if v["passed"] else "未通过"}（容差 0.01 点）')
        else:
            lines.append(f'- {name}：AP50:95 配对提升 {fmt(v["ap50_95_gain"], None)} 点，'
                         + {True: '超过阈值', False: '未超过阈值', None: '无法判定'}[v['improvement']])
    if missing:
        lines += ['', '## 缺失文件', ''] + [f'- `{m}`' for m in missing]
    (out_dir / 'summary.md').write_text('\n'.join(lines) + '\n')
    with (out_dir / 'summary.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['variant', 'metric', 'n', 'mean_pct', 'std_pct', 'diff_mean_pct', 'diff_std_pct'])
        for name in names:
            for key in keys:
                r = table[name]['metrics'][key]
                pct = [None if v is None else round(v * 100, 4) for v in (r['mean'], r['std'], r['diff_mean'], r['diff_std'])]
                writer.writerow([name, key, r['n'], *pct])
    common.save_json(out_dir / 'summary.json', {'experiment': a.exp, 'weights': tag, 'seeds': list(per_seed),
                                                'table': table, 'verdicts': verdicts, 'missing': missing,
                                                'per_seed': per_seed})
    print('RESCORE_SUMMARY', out_dir / 'summary.md', json.dumps(verdicts, default=str), flush=True)


if __name__ == '__main__':
    main()
