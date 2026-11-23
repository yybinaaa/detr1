#!/usr/bin/env python
"""Scores the re-check probe written by recheck_predict.py: every variant of every run, paired with the
same run's whole-image list, aggregated over seeds, and gate 1 decided as configured.

    bash rtdetr_vs_yolo26/run.sh recheck evaluate --output OUT [--workers 8]

Variants per run (those its modes allow):
  base                 whole image at the training size (must reproduce the run's archived AP50:95)
  s1600                whole image at the larger input, no retraining
  tta_nms / tta_wbf    base and s1600 fused per image (class-wise NMS / ensemble_ap.py weighted box fusion)
  v4e:<stage>          historical stages; sahi_base / v3e / v4e keep score >= 0.18 (their AP is truncated,
                       compare them through recall at 1 FPPI), the *_all stages keep every score
  cr:<preset>:<fusion>:k<k>:s<scales>   CR re-check with the first k regions and the listed crop scales
                       (s01 = both, s0 / s1 = one), see recheck_core.fuse_cr
Each variant is scored with unified_eval.py's rules (score >= 0.001, top 300 per image, StableCOCOeval,
maxDets 100) on the whole validation set and on two fixed halves: A = even and B = odd positions of the sorted
image ids. Gate 1 selects the best CR variant of the gate model on half A and checks it on half B.

Cost per image: canvases = forward passes in units of one training-size canvas (a 1600 pass counts
(1600/1280)^2); seconds = measured batch-one wall clock (base pass + views used x the preset's mean seconds
per re-check crop for CR variants).

Writes OUT/summary/recheck.json (everything), recheck.md (tables, gate), manifests/<run>.json; OUT/summary/SMOKE when any run was
a --limit smoke run (run.sh then does not archive).
"""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common
import recheck_core

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / 'configs/recheck.yaml'
STAGES_THRESHOLDED = ('sahi_base', 'v3e', 'v4e')

_GT = {}
_RUNS = {}


# ----------------------------------------------------------------------------- loading

def halves(image_ids):
    ids = sorted(int(i) for i in image_ids)
    return {'all': ids, 'A': ids[0::2], 'B': ids[1::2]}


def load_run(path):
    """Per-image arrays of one probe directory (cached per process)."""
    path = str(path)
    if path in _RUNS:
        return _RUNS[path]
    manifest = json.loads((Path(path) / 'manifest.json').read_text())
    raw = np.load(Path(path) / 'raw.npz')
    image_ids = [int(i) for i in raw['image_ids']]

    def split(key, member=None):
        if key not in raw.files:
            return None
        rows = raw[key]
        col = rows[:, 0].astype(np.int64)
        return {i: rows[col == i, 1:] for i in image_ids}

    data = {'manifest': manifest, 'image_ids': image_ids, 'base': split('base'), 's1600': split('s1600'),
            'v4e': {s: split(f'v4e__{s}') for s in recheck_core.V4E_STAGES}, 'cr': {}}
    if 'base' in raw.files:
        col = raw['base'][:, 0].astype(np.int64)
        base_index = {i: np.flatnonzero(col == i) for i in image_ids}
    for name in manifest['config']['cr'] if 'cr' in manifest['modes'] else []:
        member = raw[f'cr__{name}__member']
        data['cr'][name] = {'member': {i: member[base_index[i]] for i in image_ids},
                            'views': split(f'cr__{name}__views'), 'recheck': split(f'cr__{name}__recheck')}
    _RUNS[path] = data
    return data


def coco_dets(per_image, cat_ids):
    """{image_id: (N, >= 6) rows} -> COCO dicts, unified_eval's rules (score >= 0.001, top 300 per image)."""
    import unified_eval
    out = []
    for image_id, rows in per_image.items():
        rows = np.asarray(rows, dtype=float).reshape(-1, rows.shape[1] if np.size(rows) else 6)
        rows = rows[rows[:, 4] >= unified_eval.SCORE_THRESHOLD]
        rows = rows[np.argsort(-rows[:, 4], kind='stable')[:unified_eval.MAX_DETECTIONS]]
        for x1, y1, x2, y2, score, cls in rows[:, :6]:
            out.append({'image_id': int(image_id), 'category_id': cat_ids[int(cls)],
                        'bbox': [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))],
                        'score': float(score)})
    return out


# ----------------------------------------------------------------------------- variants

def variant_names(manifest, ev_cfg):
    modes = manifest['modes']
    names = []
    if 'base' in modes:
        names.append('base')
    if 's1600' in modes:
        names += ['s1600', 'tta_nms', 'tta_wbf'] if 'base' in modes else ['s1600']
    if 'v4e' in modes:
        names += [f'v4e:{s}' for s in recheck_core.V4E_STAGES]
    if 'cr' in modes:
        for preset, cfg in manifest['config']['cr'].items():
            scales = recheck_core.n_scales(cfg)
            both = ''.join(str(j) for j in range(scales))
            for fusion in ev_cfg['grid']['fusions']:
                names.append(f'cr:{preset}:{fusion}:k{ev_cfg["grid"]["k"]}:s{both}')
            for fusion in ev_cfg['sweep']['fusions']:
                for k in ev_cfg['sweep']['k']:
                    for sub in [str(j) for j in range(scales)] + ([both] if scales > 1 else []):
                        names.append(f'cr:{preset}:{fusion}:k{k}:s{sub}')
    return list(dict.fromkeys(names))


def parse_cr(name):
    _, preset, fusion, k, scales = name.split(':')
    return preset, fusion, int(k[1:]), [int(c) for c in scales[1:]]


def build(data, name, ev_cfg):
    """{image_id: (N, 6)} detections of one variant, and the number of re-check views per image (CR)."""
    ids = data['image_ids']
    if name == 'base':
        return data['base'], None
    if name == 's1600':
        return data['s1600'], None
    if name == 'tta_nms':
        iou = ev_cfg['tta']['nms_iou']
        return {i: recheck_core.nms(np.concatenate([data['base'][i], data['s1600'][i]]), iou) for i in ids}, None
    if name == 'tta_wbf':
        return 'wbf', None  # fused on COCO dicts in score_variant
    if name.startswith('v4e:'):
        return {i: rows[:, :6] for i, rows in data['v4e'][name[4:]].items()}, None
    preset, fusion, k, scales = parse_cr(name)
    cr = data['cr'][preset]
    cfg = data['manifest']['config']['cr'][preset]
    out, views = {}, []
    for i in ids:
        rows, n = recheck_core.fuse_cr(data['base'][i], cr['member'][i], cr['views'][i], cr['recheck'][i],
                                       fusion, k, scales, cfg)
        out[i] = rows
        views.append(n)
    return out, views


def cost(manifest, name, views):
    t = manifest['timing']
    large = manifest.get('large_size')
    big = (large / manifest['train_size']) ** 2 if large else None
    if name == 'base':
        return {'canvases': 1.0, 'seconds': t['base_seconds']}
    if name == 's1600':
        return {'canvases': big, 'seconds': t['s1600_seconds']}
    if name.startswith('tta'):
        return {'canvases': 1.0 + big, 'seconds': (t['base_seconds'] or 0) + (t['s1600_seconds'] or 0)}
    if name.startswith('v4e:'):
        return {'canvases': t.get('v4e_views_per_image'), 'seconds': t['v4e_seconds'],
                'note': 'whole V4E pipeline (all stages share one run)'}
    preset = parse_cr(name)[0]
    per_crop = t['cr'][preset]['seconds_per_crop'] or 0.0
    mean_views = float(np.mean(views)) if views else 0.0
    return {'canvases': 1.0 + mean_views, 'views_per_image': round(mean_views, 4),
            'seconds': (t['base_seconds'] or 0) + mean_views * per_crop}


# ----------------------------------------------------------------------------- scoring

def _init(annotations):
    import contextlib
    import io
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotations))
    cats = sorted(gt.loadCats(gt.getCatIds()), key=lambda c: c['id'])
    names = [c['name'] for c in cats]
    if names != common.CLASSES:
        raise SystemExit(f'Unexpected categories {names}')
    _GT.update(gt=gt, cat_ids=[c['id'] for c in cats], names=names)


def metrics(dets, ids, with_size):
    import unified_eval
    gt, cat_ids, names = _GT['gt'], _GT['cat_ids'], _GT['names']
    keep = set(ids)
    dets = [d for d in dets if d['image_id'] in keep]
    ev = unified_eval.run_eval(gt, dets, img_ids=ids)
    overall, per_cat = unified_eval.standard_metrics(ev)
    wp, overall_wp = unified_eval.working_points(ev, gt, cat_ids)

    def recall(w):
        m = w.get('miss_rate_at_fppi1')
        return None if m is None else 1.0 - m
    out = {'ap50_95': overall['ap50_95'], 'ap50': overall['ap50'], 'ap75': float(ev.stats[2]),
           'recall_1fppi': recall(overall_wp), 'images': len(ids), 'detections': len(dets),
           'classes': {n: {'ap50_95': per_cat[c]['ap50_95'], 'ap50': per_cat[c]['ap50'],
                           'recall_1fppi': recall(wp[c]), 'recall_p90': wp[c]['recall_at_p90']}
                       for c, n in zip(cat_ids, names)}}
    if with_size:
        sgt, sdets = unified_eval.rescaled(gt.dataset, dets, unified_eval.SIZE_REFERENCE)
        out['ap_small_1280'] = float(unified_eval.run_eval(sgt, sdets, img_ids=ids).stats[3])
    return out


def score_variant(task):
    path, name, ev_cfg = task
    data = load_run(path)
    started = time.time()
    per_image, views = build(data, name, ev_cfg)
    if per_image == 'wbf':
        import ensemble_ap
        x, y = coco_dets(data['base'], _GT['cat_ids']), coco_dets(data['s1600'], _GT['cat_ids'])
        dets = ensemble_ap.limit(ensemble_ap.fuse_wbf(x, y, ev_cfg['tta']['wbf_iou']))
    else:
        dets = coco_dets(per_image, _GT['cat_ids'])
    parts = halves(data['image_ids'])
    result = {part: metrics(dets, ids, part == 'all') for part, ids in parts.items()}
    result['cost'] = cost(data['manifest'], name, views)
    result['eval_seconds'] = round(time.time() - started, 2)
    return path, name, result


# ----------------------------------------------------------------------------- aggregation and gate

def pts(x):
    return None if x is None else 100.0 * x


def value(res, part, metric, cls=None):
    m = res[part] if cls is None else res[part]['classes'][cls]
    return m.get(metric)


def paired(runs, model, name, part, metric, cls=None):
    """Seed-paired differences variant - base (points) and the variant's own values for one model."""
    deltas, values = [], []
    for run in runs.values():
        if run['experiment'] != model or name not in run['variants'] or 'base' not in run['variants']:
            continue
        v = value(run['variants'][name], part, metric, cls)
        b = value(run['variants']['base'], part, metric, cls)
        if v is None or b is None:
            continue
        values.append(pts(v))
        deltas.append(pts(v) - pts(b))
    return values, deltas


def stats(xs):
    if not xs:
        return {'n': 0, 'mean': None, 'std': None}
    return {'n': len(xs), 'mean': float(np.mean(xs)), 'std': float(np.std(xs, ddof=1)) if len(xs) > 1 else None}


def gate(runs, ev_cfg):
    g = ev_cfg['gate']
    model = g['model']
    names = sorted({n for r in runs.values() if r['experiment'] == model for n in r['variants']
                    if n.startswith('cr:')})
    if not names:
        return {'model': model, 'status': 'no CR variants for the gate model'}

    def mean_delta(name, part, metric, cls=None):
        return stats(paired(runs, model, name, part, metric, cls)[1])['mean']

    def best(score):
        scored = [(score(n), n) for n in names]
        scored = [(s, n) for s, n in scored if s is not None]
        return max(scored) if scored else (None, None)
    a_ap, v_ap = best(lambda n: mean_delta(n, 'A', 'ap50_95'))
    rec = {c: best(lambda n, c=c: mean_delta(n, 'A', 'recall_1fppi', c)) for c in g['recall_classes']}
    rec_class = max((c for c in rec if rec[c][0] is not None), key=lambda c: rec[c][0], default=None)
    v_rec = rec[rec_class][1] if rec_class else None
    b_ap = mean_delta(v_ap, 'B', 'ap50_95') if v_ap else None
    b_rec = mean_delta(v_rec, 'B', 'recall_1fppi', rec_class) if v_rec else None
    effect_ap = b_ap is not None and b_ap >= g['ap_gain']
    effect_rec = b_rec is not None and b_rec >= g['recall_gain']

    def cost_of(name):
        cs = [r['variants'][name]['cost'] for r in runs.values() if r['experiment'] == model and name in r['variants']]
        secs = [c['seconds'] for c in cs if c.get('seconds') is not None]
        return float(np.mean(secs)) if secs else None

    def versus_large(name, metric, cls=None):
        """(variant B-half delta, s1600 B-half delta, variant seconds, s1600 seconds, ok)."""
        mine = mean_delta(name, 'B', metric, cls)
        large = mean_delta('s1600', 'B', metric, cls)
        secs, large_secs = cost_of(name), cost_of('s1600')
        if large is None:
            return {'variant': mine, 's1600': None, 'ok': None, 'note': 'no s1600 pass'}
        ok = mine is not None and (mine >= large or (secs is not None and large_secs is not None
                                                     and secs <= large_secs))
        return {'variant': mine, 's1600': large, 'variant_seconds': secs, 's1600_seconds': large_secs, 'ok': ok}
    cost_ap = versus_large(v_ap, 'ap50_95') if v_ap else None
    cost_rec = versus_large(v_rec, 'recall_1fppi', rec_class) if v_rec else None
    passed = (effect_ap and bool(cost_ap and cost_ap['ok'])) or (effect_rec and bool(cost_rec and cost_rec['ok']))
    return {
        'model': model, 'seeds': sorted({r['seed'] for r in runs.values() if r['experiment'] == model}),
        'candidates': len(names),
        'ap': {'selected_on_A': v_ap, 'A_mean_delta': a_ap, 'B_mean_delta': b_ap, 'threshold': g['ap_gain'],
               'effect': effect_ap, 'versus_s1600': cost_ap},
        'recall': {'class': rec_class, 'selected_on_A': v_rec, 'A_mean_delta': rec[rec_class][0] if rec_class else None,
                   'B_mean_delta': b_rec, 'threshold': g['recall_gain'], 'effect': effect_rec,
                   'versus_s1600': cost_rec},
        'passed': passed,
        'rule': 'pass = (AP effect and AP no worse than s1600 or cheaper) or (recall effect and recall no worse than '
                's1600 or cheaper); effects are seed-mean paired deltas on half B of the variant selected on half A',
    }


# ----------------------------------------------------------------------------- report

def fmt(x, digits=2, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '—'
    return f'{x:+.{digits}f}' if sign else f'{x:.{digits}f}'


def cell(values, deltas, sign_only=False):
    v, d = stats(values), stats(deltas)
    if v['n'] == 0:
        return '—'
    text = fmt(v['mean'])
    if d['mean'] is not None and not sign_only:
        text += f' ({fmt(d["mean"], sign=True)}' + (f' ± {fmt(d["std"])}' if d['std'] is not None else '') + ')'
    return text


COLUMNS = [('AP50:95', 'ap50_95', None), ('AP50', 'ap50', None), ('AP_S', 'ap_small_1280', None),
           ('气孔 AP50', 'ap50', 'porosity'), ('气孔 R@1FPPI', 'recall_1fppi', 'porosity'),
           ('飞溅 AP50', 'ap50', 'spatter'), ('飞溅 R@1FPPI', 'recall_1fppi', 'spatter'),
           ('总 R@1FPPI', 'recall_1fppi', None)]


def table(runs, model, names, part='all'):
    head = '| 变体 | ' + ' | '.join(c[0] for c in COLUMNS) + ' | 画布/图 | 秒/图 |'
    lines = [head, '|' + '---|' * (len(COLUMNS) + 3)]
    for name in names:
        row = [name]
        for _, metric, cls in COLUMNS:
            if metric == 'ap_small_1280' and part != 'all':
                row.append('—')
                continue
            values, deltas = paired(runs, model, name, part, metric, cls)
            row.append(cell(values, [] if name == 'base' else deltas))
        cs = [r['variants'][name]['cost'] for r in runs.values() if r['experiment'] == model and name in r['variants']]
        row.append(fmt(np.mean([c['canvases'] for c in cs if c.get('canvases') is not None])
                       if any(c.get('canvases') is not None for c in cs) else None))
        row.append(fmt(np.mean([c['seconds'] for c in cs if c.get('seconds') is not None])
                       if any(c.get('seconds') is not None for c in cs) else None, 3))
        if any(r['experiment'] == model and name in r['variants'] for r in runs.values()):
            lines.append('| ' + ' | '.join(row) + ' |')
    return lines


def markdown(summary, ev_cfg):
    runs = summary['runs']
    lines = ['# 复检探针：V4E 整套流水线与 CR 弱响应区域复检（免训练）', '']
    if summary['smoke']:
        lines += ['> **冒烟运行（--limit）**：只覆盖部分验证图，数字不能用于判读。', '']
    lines += ['生成命令见 `rtdetr_vs_yolo26/recheck_predict.py`、`recheck_eval.py` 开头；配置 '
              '`rtdetr_vs_yolo26/configs/recheck.yaml`。数字为百分点；括号内是与同种子整图 `base` 的配对差，'
              '多种子时为均值 ± 标准差。R@1FPPI = 每图 1 个误检时的召回（IoU 0.5，=1−unified_eval 的 miss rate）。'
              'v4e 的 `sahi_base` / `v3e` / `v4e` 只保留 ≥0.18 的框，AP 被截断，只看召回列；`*_all` 不截断。', '',
              '## 自检：base 复现已归档指标', '', '| 运行 | 权重 | base AP50:95 | 归档 AP50:95 | 差 | 结果 |',
              '|---|---|---|---|---|---|']
    for key, run in sorted(runs.items()):
        c = run['base_check']
        lines.append(f'| {run["run_name"]} | {run["weights"]} | {fmt(pts(c.get("base")))} | '
                     f'{fmt(pts(c.get("reference")))} | {fmt(pts(c.get("difference")), 3, True)} | {c["status"]} |')
    models = list(dict.fromkeys(r['experiment'] for r in runs.values()))
    for model in models:
        mine = [r for r in runs.values() if r['experiment'] == model]
        names = list(dict.fromkeys(n for r in mine for n in r['variants']))
        seeds = sorted({r['seed'] for r in mine})
        lines += ['', f'## {model}（种子 {", ".join(str(s) for s in seeds)}，全验证集）', '']
        lines += table(runs, model, [n for n in names if not n.startswith('cr:')])
        grid = [n for n in names if n.startswith('cr:') and n.split(':')[3] == f'k{ev_cfg["grid"]["k"]}'
                and n.split(':')[2] in ev_cfg['grid']['fusions'] and len(n.split(':')[4]) > 2]
        if grid:
            lines += ['', f'### {model} CR 复检：k={ev_cfg["grid"]["k"]}、两个尺度、全部融合方式', '']
            lines += table(runs, model, grid)
        sweep = [n for n in names if n.startswith('cr:') and n not in grid]
        if sweep and model == ev_cfg['gate']['model']:
            lines += ['', f'### {model} CR 复检代价扫描（区域数 × 尺度）', '']
            lines += table(runs, model, sorted(sweep))
    g = summary['gate']
    lines += ['', '## 关卡 1', '']
    if 'ap' not in g:
        lines.append(f'- {g.get("status")}')
    else:
        ap, rc = g['ap'], g['recall']
        lines += [f'- 模型 {g["model"]}，种子 {g["seeds"]}，候选 CR 变体 {g["candidates"]} 个；A 半选择、B 半核对。',
                  f'- AP：A 半最优 `{ap["selected_on_A"]}`，A 半 {fmt(ap["A_mean_delta"], sign=True)}，'
                  f'B 半 {fmt(ap["B_mean_delta"], sign=True)}（门槛 +{ap["threshold"]}）→ '
                  f'{"达到" if ap["effect"] else "未达到"}；'
                  f'对比 s1600：{json.dumps(ap["versus_s1600"], ensure_ascii=False)}',
                  f'- 召回（{rc["class"]}）：A 半最优 `{rc["selected_on_A"]}`，A 半 {fmt(rc["A_mean_delta"], sign=True)}，'
                  f'B 半 {fmt(rc["B_mean_delta"], sign=True)}（门槛 +{rc["threshold"]}）→ '
                  f'{"达到" if rc["effect"] else "未达到"}；'
                  f'对比 s1600：{json.dumps(rc["versus_s1600"], ensure_ascii=False)}',
                  f'- **结论：{"通过，进入阶段二" if g["passed"] else "未通过"}**',
                  f'- 规则：{g["rule"]}']
    lines += ['', f'耗时：{summary["elapsed_seconds"]} 秒，评估任务 {summary["tasks"]} 个。']
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', required=True, help='the probe directory given to recheck_predict.py')
    p.add_argument('--config', default=str(DEFAULT_CONFIG), help='evaluate section (variants, gate)')
    p.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument('--annotations', default=str(common.annotation_path('val')))
    a = p.parse_args()
    started = time.time()
    root = common.resolve(a.output)
    ev_cfg = common.load_yaml(a.config)['evaluate']
    dirs = sorted(d for d in root.iterdir() if (d / 'manifest.json').exists())
    if not dirs:
        raise SystemExit(f'no recheck_predict.py output under {root}')
    manifests = {str(d): json.loads((d / 'manifest.json').read_text()) for d in dirs}
    image_sets = {tuple(sorted(np.load(d / 'raw.npz')['image_ids'].tolist())) for d in dirs}
    if len(image_sets) != 1:
        raise SystemExit('the probe runs cover different validation images')
    smoke = any(m.get('limit') for m in manifests.values())
    if not smoke:
        common.verify_split()
    tasks = [(path, name, ev_cfg) for path, m in manifests.items() for name in variant_names(m, ev_cfg)]
    print('RECHECK_EVAL', len(dirs), 'runs', len(tasks), 'variants', a.workers, 'workers', flush=True)
    runs = {path: {'run_name': m['run_name'], 'experiment': m['experiment'], 'seed': m['seed'],
                   'weights': m['weights'], 'checkpoint_sha256': m['checkpoint_sha256'], 'modes': m['modes'],
                   'timing': m['timing'], 'images': m['images'], 'variants': {}}
            for path, m in manifests.items()}
    done = 0
    if a.workers > 1:
        with Pool(a.workers, initializer=_init, initargs=(a.annotations,)) as pool:
            for path, name, result in pool.imap_unordered(score_variant, tasks, chunksize=1):
                runs[path]['variants'][name] = result
                done += 1
                if done % 25 == 0 or done == len(tasks):
                    print('RECHECK_EVAL', done, len(tasks), f'{time.time() - started:.0f}s', flush=True)
    else:
        _init(a.annotations)
        for task in tasks:
            path, name, result = score_variant(task)
            runs[path]['variants'][name] = result
    tol = ev_cfg['base_check_tolerance']
    for path, run in runs.items():
        ref = (manifests[path].get('reference') or {}).get('ap50_95')
        base = run['variants'].get('base', {}).get('all', {}).get('ap50_95')
        if base is None:
            run['base_check'] = {'status': 'no base pass'}
        elif ref is None:
            run['base_check'] = {'status': 'no archived metrics', 'base': base}
        elif smoke:
            run['base_check'] = {'status': 'smoke (subset)', 'base': base, 'reference': ref}
        else:
            diff = base - ref
            run['base_check'] = {'status': 'ok' if abs(diff) <= tol else 'MISMATCH', 'base': base,
                                 'reference': ref, 'difference': diff, 'tolerance': tol}
    by_name = {r['run_name'] + '_' + r['weights']: r for r in runs.values()}
    summary = {'smoke': smoke, 'config': ev_cfg, 'runs': by_name, 'tasks': len(tasks),
               'halves': 'A = even, B = odd positions of the sorted validation image ids'}
    summary['gate'] = gate(by_name, ev_cfg)
    summary['elapsed_seconds'] = round(time.time() - started, 1)
    out = root / 'summary'
    out.mkdir(exist_ok=True)
    # Run manifests (checkpoint SHA-256, resolved presets, timing) travel with the summary; raw.npz stays here.
    (out / 'manifests').mkdir(exist_ok=True)
    for path, m in manifests.items():
        common.save_json(out / 'manifests' / f'{Path(path).name}.json', m)
    common.save_json(out / 'recheck.json', summary)
    (out / 'recheck.md').write_text(markdown(summary, ev_cfg))
    smoke_marker = out / 'SMOKE'
    if smoke:
        smoke_marker.write_text('subset run (--limit); not for reporting\n')
    elif smoke_marker.exists():
        smoke_marker.unlink()
    mismatches = [r['run_name'] for r in by_name.values() if r['base_check']['status'] == 'MISMATCH']
    print('RECHECK_SUMMARY', out / 'recheck.md', 'gate passed' if summary['gate'].get('passed') else 'gate not passed',
          ('BASE_MISMATCH ' + ','.join(mismatches)) if mismatches else '', flush=True)


if __name__ == '__main__':
    main()
