#!/usr/bin/env python3
"""从 #57 归档派生 review.md 用到的表：逐 IoU AP 对 A6 三种子、同阈值下的 GT 去向、候选覆盖率、低分漏检的分数分布、飞溅漏检的逐 GT 配对。

只读 results/dfine_weld_errors_2026-10-18/，不改归档：
  python3 research_reviews/drafts/dfine_errors_57/derive.py
"""
import csv
import json
import statistics as st
from pathlib import Path

BASE = Path(__file__).resolve().parents[3] / 'results/dfine_weld_errors_2026-10-18'
A6 = ['R50/s42', 'R50/s43', 'R50/s44']
CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']
GT_KINDS = ['tp', 'low_score', 'grouped', 'loc', 'cls', 'missed']


def mean_sd(values):
    return st.mean(values), st.stdev(values)


def per_iou():
    runs = json.loads((BASE / 'iou_breakdown/iou_breakdown.json').read_text())['runs']
    ious = [0.5 + 0.05 * i for i in range(10)]
    print('## 逐 IoU AP（百分点）：D2、D1、A6 seed 42、A6 三种子均值 ± 样本标准差')
    for key in ['six', 'five'] + CLASSES:
        print(f'### {key}')
        print('| IoU | D2 | D1 | A6 s42 | A6 均值 ± SD | D2 − A6 均值 | D1 − A6 均值 |')
        print('|---|---|---|---|---|---|---|')
        rows = [(f'{t:.2f}', lambda r, i=i: r['per_iou'][key][i]) for i, t in enumerate(ious)]
        rows.append(('50:95', lambda r: sum(r['per_iou'][key]) / 10))
        for label, get in rows:
            a = [get(runs[n]) * 100 for n in A6]
            m, s = mean_sd(a)
            d2, d1 = get(runs['D2/s42']) * 100, get(runs['D1/s42']) * 100
            print(f'| {label} | {d2:.2f} | {d1:.2f} | {a[0]:.2f} | {m:.2f} ± {s:.2f} | {d2 - m:+.2f} | {d1 - m:+.2f} |')


def outcomes():
    data = json.loads((BASE / 'error_breakdown/error_breakdown.json').read_text())['runs']
    print('\n## 每个运行的 GT 去向（%），候选 = 检对 + 低分（存在同类 IoU ≥ 0.5 的候选框，任意分数）')
    print('| 类别 | 运行 | 阈值 | 检对 | 低分 | 候选 | 框不准 | 完全没框 |')
    print('|---|---|---|---|---|---|---|---|')
    for c in CLASSES:
        for name, r in data.items():
            counts = r['counts']['gt'][c]
            x = {k: sum(counts[b].get(k, 0) for b in counts) for k in GT_KINDS}
            n = sum(x.values())
            p = {k: 100 * v / n for k, v in x.items()}
            print(f'| {c} | {name} | {r["threshold"]:.2f} | {p["tp"]:.1f} | {p["low_score"]:.1f} | '
                  f'{p["tp"] + p["low_score"]:.1f} | {p["loc"]:.1f} | {p["missed"]:.1f} |')
    print('\n## 气孔按大小（1280 下 √面积）')
    print('| 大小 | 运行 | 阈值 | GT | 候选 | 检对 | 完全没框 |')
    print('|---|---|---|---|---|---|---|')
    for b in ['<8', '8-16', '16-32']:
        for name, r in data.items():
            counts = r['counts']['gt']['porosity'][b]
            n = sum(counts.values())
            cand = counts.get('tp', 0) + counts.get('low_score', 0)
            print(f'| {b} | {name} | {r["threshold"]:.2f} | {n} | {100 * cand / n:.1f} | '
                  f'{100 * counts.get("tp", 0) / n:.1f} | {100 * counts.get("missed", 0) / n:.1f} |')


def low_score_scores():
    rows = list(csv.DictReader(open(BASE / 'error_breakdown/missed_boxes.csv')))
    print('\n## 低分漏检的最高同类分数（每组第一个运行：D2/s42、D1/s42、R50/s42）')
    print('| 组 | 类别 | 个数 | 中位数 | ≥ 0.3 的比例 |')
    print('|---|---|---|---|---|')
    for g in ['D2', 'D1', 'R50']:
        for c in ['porosity', 'slag', 'spatter']:
            s = [float(r['best_same_class_score']) for r in rows
                 if r['group'] == g and r['class'] == c and r['kind'] == 'low_score']
            print(f'| {g} | {c} | {len(s)} | {st.median(s):.3f} | {100 * sum(v >= 0.3 for v in s) / len(s):.1f}% |')


def spatter_pairing():
    """missed_boxes.csv 只含每组第一个运行，飞溅只能在 D2/s42（阈值 0.55）与 R50/s42（0.50）之间逐 GT 配对。"""
    rows = [r for r in csv.DictReader(open(BASE / 'error_breakdown/missed_boxes.csv')) if r['class'] == 'spatter']
    miss = {}
    for r in rows:
        miss.setdefault((r['image_id'], r['bbox']), {})[r['run']] = r
    d2, a6 = 'D2/s42', 'R50/s42'
    sets = [('D2 漏、A6 s42 检对', d2, [g for g in miss if d2 in miss[g] and a6 not in miss[g]]),
            ('A6 s42 漏、D2 检对', a6, [g for g in miss if a6 in miss[g] and d2 not in miss[g]]),
            ('两者都漏（D2 视角）', d2, [g for g in miss if d2 in miss[g] and a6 in miss[g]])]
    print('\n## 飞溅漏检逐 GT 配对（D2/s42 对 R50/s42）')
    print('| 集合 | GT 数 | 漏检类型 | 最高同类分数中位数 | 分数在 0.50–0.55 | 1280 下大小中位数 |')
    print('|---|---|---|---|---|---|')
    for label, run, gts in sets:
        kinds = {}
        for g in gts:
            kinds[miss[g][run]['kind']] = kinds.get(miss[g][run]['kind'], 0) + 1
        sc = [float(miss[g][run]['best_same_class_score']) for g in gts if miss[g][run]['best_same_class_score']]
        sz = [float(miss[g][run]['size_1280']) for g in gts]
        print(f'| {label} | {len(gts)} | {", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))} | '
              f'{st.median(sc):.2f} | {sum(0.50 <= v < 0.55 for v in sc)} | {st.median(sz):.1f} |')
    runs = json.load(open(BASE / 'error_breakdown/error_breakdown.json'))['runs']
    print('\n## 飞溅“被大框合并”计数（同类预测框覆盖 GT ≥ 70% 且面积 ≥ 2 倍 GT；预测侧为覆盖两个以上 GT 的框）')
    print('| 运行 | 阈值 | GT grouped | 预测 grouped |')
    print('|---|---|---|---|')
    for name, r in runs.items():
        gt = sum(v.get('grouped', 0) for v in r['counts']['gt']['spatter'].values())
        det = sum(v.get('grouped', 0) for v in r['counts']['det']['spatter'].values())
        print(f'| {name} | {r["threshold"]:.2f} | {gt} | {det} |')


if __name__ == '__main__':
    per_iou()
    outcomes()
    low_score_scores()
    spatter_pairing()
