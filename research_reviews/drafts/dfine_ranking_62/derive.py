#!/usr/bin/env python3
"""从 #62 归档派生 review.md 用到的表：按召回区间拆 AP50 差距、排序前段的误检数、#57 配对飞溅框的排名。

只读 results/dfine_weld_ranking_2026-10-18/ 与 results/dfine_weld_errors_2026-10-18/，不改归档：
  python3 research_reviews/drafts/dfine_ranking_62/derive.py > research_reviews/drafts/dfine_ranking_62/derived_tables.md
"""
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[3] / 'results'
RANK = RESULTS / 'dfine_weld_ranking_2026-10-18/score_ranking'
ERRORS = RESULTS / 'dfine_weld_errors_2026-10-18/error_breakdown'
RUNS = ['D2/s42', 'D1/s42', 'R50/s42', 'R50/s43', 'R50/s44']
A6 = RUNS[2:]
RECALL = np.linspace(0, 1, 101)
BANDS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]

rows = list(csv.DictReader(open(RANK / 'gt_ranks.csv')))
summary = json.load(open(RANK / 'score_ranking.json'))['runs']


def tps(run, c):
    return sorted((r for r in rows if r['run'] == run and r['class'] == c and r['matched'] == '1'),
                  key=lambda r: (float(r['rank_fraction']), int(r['fp_above'])))  # rank_fraction is rounded


def curve(run, c):
    """COCO 插值精确率曲线：第 k 个 TP 处的精确率 = k / (k + 排在它前面的 FP 数)。"""
    tp = tps(run, c)
    n = sum(r['run'] == run and r['class'] == c for r in rows)
    k = np.arange(1, len(tp) + 1)
    p = np.maximum.accumulate((k / (k + np.array([int(r['fp_above']) for r in tp])))[::-1])[::-1]
    idx = np.searchsorted(k / n, RECALL, side='left')
    q = np.zeros(len(RECALL))
    q[idx < len(p)] = p[idx[idx < len(p)]]
    return q


def bands():
    print('## AP50 按召回区间拆分（百分点，各区间之和 = AP50）')
    for c in ['spatter', 'slag', 'porosity']:
        qs = {r: curve(r, c) for r in RUNS}
        for r in RUNS:
            if abs(qs[r].mean() - summary[r]['classes'][c]['ap50']) > 1e-9:
                raise SystemExit(f'{r} {c}: rebuilt AP50 disagrees with score_ranking.json')
        a6 = np.mean([qs[r] for r in A6], axis=0)
        print(f'\n### {c}\n')
        print('| 召回区间 | ' + ' | '.join(RUNS) + ' | D2 − A6 均值 | D1 − A6 均值 |')
        print('|---|' + '---|' * (len(RUNS) + 2))
        for lo, hi in BANDS + [(0.0, 1.01)]:
            m = (RECALL >= lo) & (RECALL < hi)
            part = {r: 100 * qs[r][m].sum() / len(RECALL) for r in RUNS}
            ref = 100 * a6[m].sum() / len(RECALL)
            label = '合计' if (lo, hi) == (0.0, 1.01) else f'{lo:.1f}–{min(hi, 1):.1f}'
            print(f'| {label} | ' + ' | '.join(f'{part[r]:.2f}' for r in RUNS)
                  + f' | {part["D2/s42"] - ref:+.2f} | {part["D1/s42"] - ref:+.2f} |')


def top_of_ranking():
    print('\n## 飞溅排序前段：排在第 k 个 TP 前面的误检数')
    print('| 运行 | k = 13（召回 0.1） | k = 26（召回 0.2） | k = 52（召回 0.4） |')
    print('|---|---|---|---|')
    for r in RUNS:
        tp = tps(r, 'spatter')
        print(f'| {r} | ' + ' | '.join(tp[k - 1]['fp_above'] for k in (13, 26, 52)) + ' |')
    print('\n## 飞溅误检：分数高于 TP 中位数的个数，以及去掉这类误检后的 AP50')
    print('| 运行 | AP50 | 背景（高于中位数） | 框不准（高于中位数） | 去掉背景后 | 去掉框不准后 |')
    print('|---|---|---|---|---|---|')
    for r in RUNS:
        s = summary[r]['classes']['spatter']
        print(f"| {r} | {100 * s['ap50']:.2f} | {s['fp_above_median_tp']['bg']} | {s['fp_above_median_tp']['loc']} | "
              f"{100 * s['ap50_without']['bg']:.2f} | {100 * s['ap50_without']['loc']:.2f} |")


def paired():
    missed = {}
    for r in csv.DictReader(open(ERRORS / 'missed_boxes.csv')):
        if r['class'] == 'spatter':
            missed.setdefault((r['image_id'], r['bbox']), set()).add(r['run'])
    gts = [k for k, v in missed.items() if 'D2/s42' in v and 'R50/s42' not in v]
    index = {(r['run'], r['image_id'], r['bbox']): r for r in rows if r['class'] == 'spatter'}
    print(f'\n## #57 中 D2 漏、A6 s42 检对的 {len(gts)} 个飞溅框在各运行中的排名（中位数，按选取方式天然偏向 A6）')
    print('| 运行 | 检对数 | 前面 FP 数 | 排名分位 | 分数 |')
    print('|---|---|---|---|---|')
    for r in RUNS:
        m = [index[(r,) + k] for k in gts if index[(r,) + k]['matched'] == '1']
        print(f'| {r} | {len(m)} / {len(gts)} | {st.median(int(x["fp_above"]) for x in m):.0f} | '
              f'{st.median(float(x["rank_fraction"]) for x in m):.3f} | {st.median(float(x["score"]) for x in m):.2f} |')


if __name__ == '__main__':
    bands()
    top_of_ranking()
    paired()
