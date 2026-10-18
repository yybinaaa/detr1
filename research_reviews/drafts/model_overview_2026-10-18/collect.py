"""汇总已归档模型的总体指标、逐类 AP、逐轮曲线和已有误差分解（只读 results/，不改归档）。

    python3 research_reviews/drafts/model_overview_2026-10-18/collect.py

输出写在本目录：runs.csv（每个运行一行，含逐类 AP）、overall.csv、per_class.csv、curves.csv、
errors_gt.csv、errors_fp.csv。数值单位为百分点。
"""
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R = ROOT / 'results'
OLD = R / 'rtdetr_vs_yolo26_2026-10-06/runs'
RUNS = R / 'runs/rtdetr_vs_yolo26'
YC = R / 'yolo_controls_300ep_2026-10-09'
DF = R / 'runs/dfine_weld'
CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']

# (编号, 名称, 组, {seed: 归档目录}, 曲线格式)
MODELS = [
    ('A6', 'RT-DETR-R50（基线）', 'RT-DETR', {s: OLD / f'A6_s{s}' for s in (42, 43, 44)}, 'jsonl'),
    ('A2', 'RT-DETR-R18', 'RT-DETR', {s: OLD / f'A2_s{s}' for s in (42, 43, 44)}, 'jsonl'),
    ('C1', 'RT-DETR-R50 + MAL', 'RT-DETR', {42: RUNS / 'C1_s42', 43: RUNS / 'C1_s43'}, 'jsonl'),
    ('A3', 'YOLO26-n（batch 6，300 轮）', 'YOLO26',
     {42: RUNS / 'A3_b6_e300_s42', 43: YC / 'A3_b6_e300_s43', 44: YC / 'A3_b6_e300_s44'}, 'yolo'),
    ('A4', 'YOLO26-l（batch 6，300 轮）', 'YOLO26',
     {42: RUNS / 'A4_b6_e300_s42', 43: YC / 'A4_b6_e300_s43', 44: YC / 'A4_b6_e300_s44'}, 'yolo'),
    ('A5', 'YOLO26-x（200 轮）', 'YOLO26', {s: OLD / f'A5_s{s}' for s in (42, 43, 44)}, 'yolo'),
    ('D1', 'D-FINE-L（含 GO-LSD）', 'D-FINE', {42: DF / 'D1_s42'}, 'dfine'),
    ('D2', 'D-FINE-L（去 GO-LSD）', 'D-FINE', {42: DF / 'D2_s42'}, 'dfine'),
    ('D3', 'D2，60 轮', 'D-FINE', {42: DF / 'D3_s42'}, 'dfine'),
    ('G1', 'D3 + GO-LSD 1.5', 'D-FINE', {42: DF / 'G1_s42'}, 'dfine'),
    ('G2', 'D3 + GO-LSD 3.0', 'D-FINE', {42: DF / 'G2_s42'}, 'dfine'),
]


def pct(x, nd=4):
    return None if x is None else round(100 * x, nd)


def cpct(x):  # 曲线多保留一位，避免四舍五入后 best 轮次并列
    return pct(x, 3)


def curve(run, fmt):
    """逐轮验证 (epoch, AP50:95, AP50, AP75)，epoch 从 1 起。"""
    rows = []
    if fmt == 'jsonl':
        for line in (run / 'metrics.jsonl').read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                m = d['coco_metrics']
                rows.append((d['epoch'], cpct(m[0]), cpct(m[1]), cpct(m[2])))
    elif fmt == 'dfine':
        for line in (run / 'log.txt').read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                m = d['test_coco_eval_bbox']
                rows.append((d['epoch'] + 1, cpct(m[0]), cpct(m[1]), cpct(m[2])))
    else:  # Ultralytics 自带验证，口径与统一评估不同，且没有 AP75
        with open(run / 'results.csv') as f:
            for d in csv.DictReader(f):
                d = {k.strip(): v for k, v in d.items()}
                rows.append((int(float(d['epoch'])), cpct(float(d['metrics/mAP50-95(B)'])),
                             cpct(float(d['metrics/mAP50(B)'])), None))
    return rows


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return round(statistics.mean(xs), 2), (round(statistics.stdev(xs), 2) if len(xs) > 1 else None)


def main():
    overall, per_class, curves, data = [], [], [], {'models': []}
    for mid, name, group, seeds, fmt in MODELS:
        entry = {'id': mid, 'name': name, 'group': group, 'seeds': sorted(seeds), 'curve_source': fmt,
                 'runs': {}}
        for seed, run in sorted(seeds.items()):
            r = {'dir': str(run.relative_to(ROOT))}
            for w in ('best', 'last'):
                m = json.loads((run / 'eval' / f'{w}_metrics.json').read_text())
                r[w] = {
                    'ap50_95': pct(m['ap50_95']), 'ap50': pct(m['ap50']), 'ap75': pct(m['ap75']),
                    'ar100': pct(m['ar100']),
                    'ap_small': pct(m['size_ap_1280']['small']), 'ap_medium': pct(m['size_ap_1280']['medium']),
                    'ap_large': pct(m['size_ap_1280']['large']),
                    'per_class': {c: {'ap50_95': pct(m['per_class'][c]['ap50_95']),
                                      'ap50': pct(m['per_class'][c]['ap50'])} for c in CLASSES},
                }
                overall.append({'id': mid, 'name': name, 'seed': seed, 'weights': w,
                                **{k: v for k, v in r[w].items() if k != 'per_class'}})
                for c in CLASSES:
                    per_class.append({'id': mid, 'seed': seed, 'weights': w, 'class': c, **r[w]['per_class'][c]})
            c_rows = curve(run, fmt)
            r['curve'] = c_rows
            best_ep = max(c_rows, key=lambda t: t[1])
            r['curve_best_epoch'], r['curve_epochs'] = best_ep[0], len(c_rows)
            for e, ap, ap50, ap75 in c_rows:
                curves.append({'id': mid, 'seed': seed, 'epoch': e, 'ap50_95': ap, 'ap50': ap50, 'ap75': ap75,
                               'source': 'ultralytics_native' if fmt == 'yolo' else 'coco_training_eval'})
            entry['runs'][seed] = r
        # 多种子均值 ± 样本标准差（ddof=1）
        agg = {}
        for w in ('best', 'last'):
            a = {k: mean_sd([entry['runs'][s][w][k] for s in entry['runs']])
                 for k in ('ap50_95', 'ap50', 'ap75', 'ar100', 'ap_small', 'ap_medium', 'ap_large')}
            a['per_class'] = {c: mean_sd([entry['runs'][s][w]['per_class'][c]['ap50_95'] for s in entry['runs']])
                              for c in CLASSES}
            agg[w] = a
        entry['mean'] = agg
        data['models'].append(entry)

    # 已有误差分解（#27，best 权重，阈值按 F1 最优，三种子）
    errs = []
    with open(R / 'rtdetr_vs_yolo26_errors_2026-10-10/gt_outcomes_summary.csv') as f:
        errs = list(csv.DictReader(f))
    data['errors_gt'] = errs
    with open(R / 'rtdetr_vs_yolo26_errors_2026-10-10/fp_sources_summary.csv') as f:
        data['errors_fp'] = list(csv.DictReader(f))

    def write(name, rows):
        with open(HERE / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write('overall.csv', overall)
    write('per_class.csv', per_class)
    write('curves.csv', curves)
    write('errors_gt.csv', errs)
    write('errors_fp.csv', data['errors_fp'])
    write('runs.csv', [
        {'id': e['id'], 'name': e['name'], 'group': e['group'], 'seed': s, 'weights': w,
         **{k: v for k, v in r[w].items() if k != 'per_class'},
         **{f'ap_{c}': r[w]['per_class'][c]['ap50_95'] for c in CLASSES},
         'curve_best_epoch': r['curve_best_epoch'], 'curve_epochs': r['curve_epochs'], 'archive': r['dir']}
        for e in data['models'] for s, r in e['runs'].items() for w in ('best', 'last')])
    for e in data['models']:
        b = e['mean']['best']
        print(e['id'], b['ap50_95'], b['ap50'], b['ap75'], {c: b['per_class'][c][0] for c in CLASSES},
              [e['runs'][s]['curve_best_epoch'] for s in e['runs']])


if __name__ == '__main__':
    main()
