#!/usr/bin/env python
"""AP with some validation images left out: how much a result depends on a few images (CPU only).

Each --pred is GROUP/NAME=PATH (a unified-eval predictions file) or GROUP/NAME=EXP:SEED (that run's
eval/<--weights>_predictions.json). Every run is scored twice with the rules of unified_eval.py
(score >= 0.001, at most 300 detections per image, StableCOCOeval, maxDets 100, unweighted class
mean): on the full validation set, and without the images named by --exclude (their GT boxes and
detections of every class removed). When the run's <weights>_metrics.json sits next to the
predictions, the full-set numbers must equal it, so the two columns differ only by the left-out
images. The official results stay the full-set ones; this is a sensitivity check and changes no
archive.

Reported per run and as group mean ± sample std: six-class AP50:95 / AP50 / AP75 and per-class
AP50:95 / AP50, full, without the images, and the difference.

  python exclude_images.py --exclude spatter_IMG_6314.jpg --exclude spatter_IMG_6317.jpg \
      --pred D2/s42=<D2 run>/eval/best_predictions.json --pred R50/s42=A6:42 --output <dir>
"""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path

import numpy as np

import common
import error_breakdown as eb
from unified_eval import load_predictions, run_eval, standard_metrics

METRICS = ['ap50_95', 'ap50']
SCOPES = ['six'] + common.CLASSES
TOL = 1e-9


def subset(gt_data, names):
    """COCO of the validation set without the images whose file_name is in names, their ids and GT box counts."""
    from pycocotools.coco import COCO
    by_name = {im['file_name']: im['id'] for im in gt_data['images']}
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        raise SystemExit(f'--exclude names no validation image: {unknown}')
    drop = {by_name[n] for n in names}
    cats = {c['id']: c['name'] for c in gt_data['categories']}
    removed = {cats[c]: 0 for c in sorted(cats)}
    for a in gt_data['annotations']:
        if a['image_id'] in drop and not a.get('iscrowd', 0):
            removed[cats[a['category_id']]] += 1
    data = {**gt_data, 'images': [im for im in gt_data['images'] if im['id'] not in drop],
            'annotations': [a for a in gt_data['annotations'] if a['image_id'] not in drop]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = data
        gt.createIndex()
    return gt, drop, removed


def scores(gt, dets):
    ev = run_eval(gt, dets, img_ids=sorted(gt.getImgIds()))
    overall, per_category = standard_metrics(ev)
    names = {c['id']: c['name'] for c in gt.loadCats(gt.getCatIds())}
    return {'images': len(ev.params.imgIds), **{k: overall[k] for k in METRICS}, 'ap75': float(ev.stats[2]),
            'per_class': {names[c]: {k: m[k] for k in METRICS} for c, m in per_category.items()}}


def check_archived(path, full):
    """The full-set numbers must reproduce the run's archived metrics file; returns its path, or None if absent."""
    archived = Path(str(path).replace('_predictions.json', '_metrics.json'))
    if archived == Path(path) or not archived.exists():
        return None
    ref = json.loads(archived.read_text())
    pairs = [('images', full['images'], ref.get('images'))] + [(k, full[k], ref.get(k)) for k in METRICS + ['ap75']]
    pairs += [(f'{c}.{k}', m[k], ref.get('per_class', {}).get(c, {}).get(k))
              for c, m in full['per_class'].items() for k in METRICS]
    bad = [(k, a, b) for k, a, b in pairs if (a is None) != (b is None) or (a is not None and abs(a - b) > TOL)]
    if bad:
        raise SystemExit(f'{path}: full-set AP differs from {archived}: {bad[:4]}')
    return str(archived)


def analyse(path, gt_full, gt_sub, drop):
    dets, _, _ = load_predictions(path, sorted(gt_full.getImgIds()))
    full = scores(gt_full, dets)
    kept = [d for d in dets if d['image_id'] not in drop]
    return {'predictions': str(path), 'archived_metrics': check_archived(path, full),
            'detections_removed': len(dets) - len(kept), 'full': full, 'excluded': scores(gt_sub, kept)}


def value(r, scope, metric):
    return r[metric] if scope == 'six' else r['per_class'].get(scope, {}).get(metric)


def stat(values):
    v = np.array([x for x in values if x is not None], float)
    if not v.size:
        return None, None
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else None)


def fmt(mean, std=None, sign=False):
    if mean is None:
        return '—'
    return f'{mean * 100:{"+" if sign else ""}.2f}' + (f' ± {std * 100:.2f}' if std is not None else '')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pred', action='append', required=True, metavar='GROUP/NAME=PATH|EXP:SEED')
    p.add_argument('--weights', choices=['best', 'last'], default='best', help='for the EXP:SEED form')
    p.add_argument('--exclude', action='append', required=True, metavar='FILE_NAME',
                   help='file_name of a validation image to leave out (repeat for several)')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    common.verify_split()
    from pycocotools.coco import COCO
    annotations = common.annotation_path('val')
    gt_data = json.loads(Path(annotations).read_text())
    if [c['name'] for c in sorted(gt_data['categories'], key=lambda c: c['id'])] != common.CLASSES:
        raise SystemExit('Unexpected categories')
    with contextlib.redirect_stdout(io.StringIO()):
        gt_full = COCO(str(annotations))
    gt_sub, drop, removed = subset(gt_data, a.exclude)
    runs, groups = {}, {}
    for item in a.pred:
        if '=' not in item:
            raise SystemExit(f'--pred {item}: expected GROUP/NAME=PATH|EXP:SEED')
        name, spec = item.split('=', 1)
        if name in runs:
            raise SystemExit(f'duplicate --pred name {name}')
        runs[name] = analyse(eb.resolve_pred(spec, a.weights), gt_full, gt_sub, drop)
        groups.setdefault(name.split('/', 1)[0], []).append(name)
        r = runs[name]
        print('EXCLUDE_IMAGES', name, json.dumps({'ap50_95': [round(r['full']['ap50_95'] * 100, 2),
                                                              round(r['excluded']['ap50_95'] * 100, 2)],
                                                  'archived_check': r['archived_metrics'] is not None}), flush=True)

    out = common.resolve(a.output)
    out.mkdir(parents=True, exist_ok=True)
    n_full = len(gt_full.getImgIds())
    md = ['# 剔除指定验证图后的 AP', '',
          f'剔除 {len(drop)} 张：' + '、'.join(f'`{n}`' for n in a.exclude) + f'；验证集 {n_full} → {n_full - len(drop)} 张。'
          '剔除的标注框：' + '，'.join(f'{c} {k}' for c, k in removed.items() if k) + '。',
          '',
          '计算规则与 unified_eval.py 相同；完整验证集一列已与各运行归档的 metrics 文件核对（“核对”列）。'
          '正式结果仍以完整验证集为准，本表只作敏感性检查。数值为百分点，差值 = 剔除后 − 完整；组均值为 mean ± 样本标准差。', '']
    rows = []
    for scope in SCOPES:
        metrics = METRICS + (['ap75'] if scope == 'six' else [])
        heads = {'ap50_95': 'AP50:95', 'ap50': 'AP50', 'ap75': 'AP75'}
        md += [f'## {"六类平均" if scope == "six" else scope}', '',
               '| 运行 | 核对 | ' + ' | '.join(f'{heads[m]} 完整 | 剔除后 | 差值' for m in metrics) + ' |',
               '|---|---|' + '---|---|---|' * len(metrics)]
        for name, r in runs.items():
            cells = []
            for m in metrics:
                full, kept = value(r['full'], scope, m), value(r['excluded'], scope, m)
                diff = None if full is None or kept is None else kept - full
                cells += [fmt(full), fmt(kept), fmt(diff, sign=True)]
                rows.append({'run': name, 'scope': scope, 'metric': m, 'full': full, 'excluded': kept, 'diff': diff})
            md.append(f'| {name} | {"✓" if r["archived_metrics"] else "—"} | ' + ' | '.join(cells) + ' |')
        for g, names in groups.items():
            if len(names) < 2:
                continue
            cells = []
            for m in metrics:
                full = [value(runs[n]['full'], scope, m) for n in names]
                kept = [value(runs[n]['excluded'], scope, m) for n in names]
                diff = [None if f is None or k is None else k - f for f, k in zip(full, kept)]
                cells += [fmt(*stat(full)), fmt(*stat(kept)), fmt(stat(diff)[0], sign=True)]
            md.append(f'| {g} 均值（n={len(names)}） | | ' + ' | '.join(cells) + ' |')
        md.append('')
    (out / 'exclude_images.md').write_text('\n'.join(md) + '\n')
    with open(out / 'exclude_images.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['run', 'scope', 'metric', 'full', 'excluded', 'diff'])
        writer.writeheader()
        writer.writerows(rows)
    common.save_json(out / 'exclude_images.json', {
        'excluded_file_names': a.exclude, 'excluded_image_ids': sorted(drop), 'gt_boxes_removed': removed,
        'images_full': n_full, 'images_excluded': n_full - len(drop), 'runs': runs, 'groups': groups,
        'annotations': str(annotations), 'annotations_sha256': common.sha256(annotations),
        'definition': 'unified_eval.py rules (score >= 0.001, <= 300 detections per image, StableCOCOeval, '
                      'maxDets 100, unweighted mean over valid classes) on the validation set without the '
                      'excluded images; full-set values checked against the archived metrics file'})
    print('EXCLUDE_IMAGES_DONE', out / 'exclude_images.md')


if __name__ == '__main__':
    main()
