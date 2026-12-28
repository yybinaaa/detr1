#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复算本归档的全部统计量（只读 data/*.csv，不联网）。
用法：python3 data/recompute_stats.py
输出：统计项、分子/分母、纳入编号；并断言与 README/evidence/stats_basis.md 一致。"""
import csv, statistics as st
from pathlib import Path

D = Path(__file__).resolve().parent

def load(name):
    with open(D / name, encoding='utf-8') as f:
        return list(csv.DictReader(f))

lit = load('01_literature_index.csv')
ds = load('02_datasets.csv')
rel = load('06_reliability.csv')
eng = load('07_engineering.csv')

def quant(xs):
    inc = st.quantiles(xs, n=4, method='inclusive')
    exc = st.quantiles(xs, n=4, method='exclusive')
    return len(xs), st.median(xs), inc[0], inc[2], exc[0], exc[2], min(xs), max(xs)

lit58 = [r for r in lit if r['原编号'] != 'S01']   # 原 58 条口径；S01 单列
print('== 阅读等级（原 58，S01 单列）==')
cnt = {}
for r in lit58:
    cnt[r['阅读等级']] = cnt.get(r['阅读等级'], 0) + 1
print(cnt, '| S01:', [r['阅读等级'] for r in lit if r['原编号'] == 'S01'])
assert sum(cnt.values()) == 58 and cnt == {'A': 28, 'B': 6, 'C': 10, 'D': 14}

print('\n== 随机性六分类 ==')
rc = {}
for r in rel:
    if r['原编号'] == 'S01': continue
    rc[r['随机性编码']] = rc.get(r['随机性编码'], 0) + 1
for k, v in rc.items():
    print(f'  {k}: {v}', [r['原编号'] for r in rel if r['随机性编码'] == k and r['原编号'] != 'S01'])
print('  （S01 单列：', [r['随机性编码'] for r in rel if r['原编号'] == 'S01'], '）')
assert rc.get('多个随机种子') == 3 and rc.get('K折交叉验证') == 2 and rc.get('明确只进行一次训练') == 1
assert rc.get('未报告') == 22 and rc.get('无法确认') == 30

print('\n== 焊缝/焊接数据集规模（n=13，清单内）==')
DS = {r['原编号']: r for r in ds}
WELD = ['F01','F02','F03','F04','F06','F07','F08','F10','A01','A16','A17','A18','T12']
def dval(k):
    v = DS[k]['原始图']
    return int(v) if v else int(DS[k]['增强后'])
w13 = [dval(k) for k in WELD]
print('n=13', quant(w13))          # 中位 3200；inclusive Q1 1134 / Q3 4000
print('n=12（剔 F07 增强后）', quant([x for x in w13 if x != 20800]))
w8 = [dval(k) for k in ['F01','F02','F03','F04','F08','A01','A16','T12']]
print('可见光表面 n=8', quant(w8))
assert quant(w13)[1] == 3200 and quant(w13)[2] == 1134

print('\n== mAP50 绝对提升（n=18，来自 data/10 口径）==')
g = [8.20, 0.13, 3.70, 8.90, 1.30, 6.30, 15.90, 7.70, 5.80, 4.59, 3.50, 1.83, 3.50, 2.50, 2.80, 8.20, 3.40, 2.50]
print(quant(g))

print('\n== 工程属性（分母 = A 级 22 篇英文应用类）==')
keys = [k for k in eng[0].keys() if k not in ('原编号', '阅读等级', '证据/说明')]
A22 = [r for r in eng if r['阅读等级'] == 'A' and (r['原编号'].startswith('F') or r['原编号'] == 'A03')]
for k in keys:
    hit = [r['原编号'] for r in A22 if r[k].startswith('Y')]
    print(f'  {k}: {len(hit)}/{len(A22)} {hit}')
assert len(A22) == 22

print('\n== 由 01 表核对：A 级中非 F 且非 A03 的条数（应为方法论文 6）==')
a_other = [r['原编号'] for r in lit if r['阅读等级'] == 'A' and not r['原编号'].startswith('F') and r['原编号'] != 'A03']
print(a_other)
print('\n全部断言通过。')
