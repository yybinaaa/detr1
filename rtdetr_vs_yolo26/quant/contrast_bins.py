#!/usr/bin/env python
"""Does the INT8 loss follow each image's own contrast in the unmodified data? (#195, natural contrast)

    # DETR environment (pycocotools): AP of the FP16 and INT8 TensorRT predictions per contrast bin
    python quant/contrast_bins.py ap --exp NEU-R18A --seed 42
    # quant environment (ONNX Runtime): stem-output SQNR of the fake-quantized stem per image
    python quant/contrast_bins.py sqnr --exp NEU-R18A --seed 42

Every earlier contrast result (#188-#194) changed the images on purpose. Here nothing is changed: the images of the
split are grouped by their own contrast, as the network sees them (the preprocessed [0, 1] canvas, all channels):
mean mu, standard deviation sigma and relative contrast rho = sigma / mu (the size of the signal next to the mean that
the weight-rounding shift eps * mu scales with, #193).

ap: reads the archived predictions <run>/quant/<split>_tensorrt_<tag>_predictions.json of --tags (default fp16 int8)
and computes COCO AP50:95 (pycocotools, bbox) on the images of each bin. Groupings:
    within_class_rho  primary: each image belongs to the class with most boxes in it (NEU-DET has one class per
                      image); images are cut into --bins equal groups by rho inside their class, and group k pools
                      the k-th group of every class. Class difficulty cannot masquerade as a contrast effect.
    rho, sigma        secondary: --bins equal groups over all images by rho, or by sigma.
L = AP(fp16) - AP(int8) per bin, in points. Output: <run>/quant/contrast_bins.json.

sqnr: the stem of the FP32 export with weights (w) or weights and activations (wa) fake-quantized as TensorRT does
(quant/stem_fakequant.stem_graph, scales from the plain INT8 calibration cache); for every image of the split the
SQNR in dB of the stem output against FP32, and its Spearman correlation with rho and with sigma.
Output: <run>/quant/contrast_sqnr.json.

stats (DETR environment, no model): mu, sigma, rho of the split's images of the active dataset and of the contrast
levels given with --domains (common.sibling_root), RT-DETR preprocessing. The median rho places each level, scaled or
physical, on one contrast axis (#195 H1). Output: <ROOT>/outputs/rtdetr_vs_yolo26/contrast195/
domain_stats_<family>.json.
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import pipeline  # noqa: E402

GROUPINGS = ('within_class_rho', 'rho', 'sigma')


def image_stats(x):
    """(mu, sigma, rho) of a preprocessed image (any shape, [0, 1])."""
    x = np.asarray(x, np.float64)
    mu, sigma = float(x.mean()), float(x.std())
    return mu, sigma, sigma / max(mu, 1e-12)


def equal_bins(values, bins):
    """Bin index 0..bins-1 of each value: rank order cut into equal groups (ties broken by position)."""
    values = np.asarray(values, np.float64)
    order = np.argsort(values, kind='stable')
    out = np.empty(len(values), int)
    out[order] = (np.arange(len(values)) * bins) // max(len(values), 1)
    return out


def dominant_class(gt, image_ids):
    """{image id: category with most boxes in the image (lowest id on ties), or None without boxes}."""
    counts = {i: {} for i in image_ids}
    for ann in gt['annotations']:
        if ann['image_id'] in counts and not ann.get('iscrowd', 0):
            c = counts[ann['image_id']]
            c[ann['category_id']] = c.get(ann['category_id'], 0) + 1
    return {i: (min(c, key=lambda k: (-c[k], k)) if c else None) for i, c in counts.items()}


def assign(stats, classes, bins):
    """{grouping: {image id: bin}} for the three groupings."""
    ids = sorted(stats)
    out = {'rho': dict(zip(ids, equal_bins([stats[i]['rho'] for i in ids], bins))),
           'sigma': dict(zip(ids, equal_bins([stats[i]['sigma'] for i in ids], bins)))}
    within = {}
    for cls in sorted({classes[i] for i in ids}, key=lambda c: (c is None, c)):
        members = [i for i in ids if classes[i] == cls]
        within.update(zip(members, equal_bins([stats[i]['rho'] for i in members], bins)))
    out['within_class_rho'] = within
    return {k: {i: int(b) for i, b in v.items()} for k, v in out.items()}


def spearman(a, b):
    """Spearman rank correlation (no tie correction; continuous values)."""
    ra = np.argsort(np.argsort(np.asarray(a, np.float64), kind='stable'), kind='stable').astype(np.float64)
    rb = np.argsort(np.argsort(np.asarray(b, np.float64), kind='stable'), kind='stable').astype(np.float64)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float('nan')


_GT = {}


def coco_ap(gt_path, results, image_ids):
    """COCO bbox AP50:95 and AP50 (points) of `results` on the given images, with the evaluator of unified_eval.py
    (StableCOCOeval, maxDets 1/10/100)."""
    from pycocotools.coco import COCO
    import unified_eval
    key = str(gt_path)
    if key not in _GT:
        with contextlib.redirect_stdout(io.StringIO()):
            _GT[key] = COCO(key)
    keep = set(image_ids)
    dets = [r for r in results if r['image_id'] in keep]
    ev = unified_eval.run_eval(_GT[key], dets, img_ids=sorted(keep))
    return {'ap': 100.0 * float(ev.stats[0]), 'ap50': 100.0 * float(ev.stats[1]), 'images': len(keep),
            'detections': len(dets)}


def split_stats(family, split, images):
    root = common.DATA_ROOT / 'images' / split
    stats = {}
    for n, info in enumerate(images, 1):
        x, _, _ = pipeline.PREPROCESS[family](root / info['file_name'])
        mu, sigma, rho = image_stats(x)
        stats[info['id']] = {'file_name': info['file_name'], 'mu': mu, 'sigma': sigma, 'rho': rho}
        if n % 100 == 0:
            print('CONTRAST_STATS', n, len(images), flush=True)
    return stats


def run_ap(a, run, qdir, export):
    gt_path = common.annotation_path(a.split)
    gt = json.loads(gt_path.read_text())
    images = sorted(gt['images'], key=lambda x: x['id'])
    preds = {}
    for tag in a.tags:
        path = qdir / f'{a.split}_tensorrt_{tag}_predictions.json'
        if not path.exists():
            raise SystemExit(f'{path} is missing: run quant-eval --backend tensorrt --precision ... --split {a.split}')
        record = json.loads(path.read_text())
        if record.get('image_domain'):
            raise SystemExit(f'{path} was evaluated on another contrast level; use the own-domain predictions')
        preds[tag] = record['results']
    stats = split_stats(export['family'], a.split, images)
    classes = dominant_class(gt, list(stats))
    bins = assign(stats, classes, a.bins)
    out = {'all': {tag: coco_ap(gt_path, preds[tag], list(stats)) for tag in a.tags}}
    for grouping in GROUPINGS:
        rows = []
        for b in range(a.bins):
            ids = [i for i, k in bins[grouping].items() if k == b]
            row = {'bin': b, 'images': len(ids),
                   'rho_mean': float(np.mean([stats[i]['rho'] for i in ids])) if ids else None,
                   'sigma_mean': float(np.mean([stats[i]['sigma'] for i in ids])) if ids else None,
                   'mu_mean': float(np.mean([stats[i]['mu'] for i in ids])) if ids else None}
            for tag in a.tags:
                row[tag] = coco_ap(gt_path, preds[tag], ids)
            if len(a.tags) == 2:
                row['loss'] = row[a.tags[0]]['ap'] - row[a.tags[1]]['ap']
            rows.append(row)
        out[grouping] = rows
        if len(a.tags) == 2:
            print('CONTRAST_BINS', grouping, json.dumps([round(r['loss'], 2) for r in rows]), flush=True)
    report = {'experiment': export['experiment'], 'dataset': common.DATASET, 'run': str(run), 'split': a.split,
              'tags': list(a.tags), 'bins': a.bins, 'loss_definition': f'AP({a.tags[0]}) - AP({a.tags[-1]}), points',
              'results': out,
              'images': {str(i): {**stats[i], 'class': classes[i],
                                  **{g: bins[g][i] for g in GROUPINGS}} for i in stats},
              'split_fingerprint': common.verify_split(), 'environment': common.environment_record()}
    common.save_json(qdir / a.output, report)
    print('CONTRAST_BINS_DONE', qdir / a.output, flush=True)


def run_sqnr(a, run, qdir, export):
    import onnx
    import onnxruntime as ort
    from quant import precision_segments
    from quant.build_engine import calibration_cache_key
    from quant.stem_fakequant import MODES, stem_graph, with_output
    if export['family'] != 'rtdetr':
        raise SystemExit('sqnr is defined for RT-DETR (PResNet stem) exports')
    fingerprint = common.verify_split()
    calib_list = str(common.calibration_list())
    cache = qdir / f"int8_calibration_{calibration_cache_key(export, calib_list, fingerprint, 'entropy2')}.cache"
    if not cache.exists():
        raise SystemExit(f'{cache} is missing: build the plain INT8 engine first')
    scales = precision_segments.read_calibration_scales(cache.read_text())
    base = onnx.load(export['onnx'])
    inits = {t.name for t in base.graph.initializer}
    input_name = next(i.name for i in base.graph.input if i.name not in inits)
    providers = (['CUDAExecutionProvider', 'CPUExecutionProvider'] if a.device.startswith('cuda')
                 else ['CPUExecutionProvider'])
    _, ref_name = stem_graph(base, input_name, False, False, scales)
    sessions = {'fp32': (ort.InferenceSession(with_output(base, ref_name).SerializeToString(), providers=providers),
                         ref_name)}
    for mode in a.modes:
        qw, qa = MODES[mode]
        m, name = stem_graph(base, input_name, qw, qa, scales)
        sessions[mode] = (ort.InferenceSession(with_output(m, name).SerializeToString(), providers=providers), name)
    gt = json.loads(common.annotation_path(a.split).read_text())
    images = sorted(gt['images'], key=lambda x: x['id'])
    root = common.DATA_ROOT / 'images' / a.split
    rows = []
    for n, info in enumerate(images, 1):
        x, _, _ = pipeline.PREPROCESS['rtdetr'](root / info['file_name'])
        mu, sigma, rho = image_stats(x)
        outs = {k: np.asarray(s.run([name], {input_name: x})[0], np.float64) for k, (s, name) in sessions.items()}
        ref = outs['fp32']
        row = {'image_id': info['id'], 'mu': mu, 'sigma': sigma, 'rho': rho}
        for mode in a.modes:
            noise = float(np.sum((ref - outs[mode]) ** 2))
            row[f'sqnr_{mode}'] = float('inf') if noise == 0 else 10.0 * np.log10(float(np.sum(ref ** 2)) / noise)
        rows.append(row)
        if n % 100 == 0:
            print('CONTRAST_SQNR', n, len(images), flush=True)
    corr = {mode: {'rho': spearman([r['rho'] for r in rows], [r[f'sqnr_{mode}'] for r in rows]),
                   'sigma': spearman([r['sigma'] for r in rows], [r[f'sqnr_{mode}'] for r in rows]),
                   'mu': spearman([r['mu'] for r in rows], [r[f'sqnr_{mode}'] for r in rows])} for mode in a.modes}
    report = {'experiment': export['experiment'], 'dataset': common.DATASET, 'run': str(run), 'split': a.split,
              'modes': list(a.modes), 'spearman': corr, 'images': rows, 'calibration_cache': str(cache),
              'calibration_cache_sha256': common.sha256(cache), 'onnx_sha256': export['onnx_sha256'],
              'providers': sessions['fp32'][0].get_providers(), 'split_fingerprint': fingerprint,
              'environment': common.environment_record()}
    common.save_json(qdir / a.output, report)
    print('CONTRAST_SQNR_DONE', json.dumps(corr), flush=True)


STATS_DIR = common.ROOT / 'outputs/rtdetr_vs_yolo26/contrast195'


def run_stats(a):
    gt = json.loads(common.annotation_path(a.split).read_text())
    images = sorted(gt['images'], key=lambda x: x['id'])
    out = {}
    for domain in [common.DATASET, *a.domains]:
        root = common.DATA_ROOT if domain == common.DATASET else common.sibling_root(domain, a.split)[0]
        values = []
        for info in images:
            x, _, _ = pipeline.PREPROCESS['rtdetr'](root / 'images' / a.split / info['file_name'])
            values.append(image_stats(x))
        mu, sigma, rho = (np.array(v) for v in zip(*values))
        out[domain] = {'images': len(values), 'rho_median': float(np.median(rho)), 'rho_mean': float(rho.mean()),
                       'sigma_mean': float(sigma.mean()), 'mu_mean': float(mu.mean())}
        print('CONTRAST_DOMAIN', domain, json.dumps(out[domain]), flush=True)
    family = common.contrast_family(common.DATASET)
    common.save_json(STATS_DIR / f'domain_stats_{family}.json',
                     {'dataset': common.DATASET, 'family': family, 'split': a.split, 'domains': out,
                      'preprocess': 'rtdetr', 'environment': common.environment_record()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['ap', 'sqnr', 'stats'])
    p.add_argument('--domains', nargs='+', default=[], help='stats: other contrast levels of the active dataset')
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--split', default='test')
    p.add_argument('--bins', type=int, default=4)
    p.add_argument('--tags', nargs='+', default=['fp16', 'int8'], help='ap: TensorRT engine tags, reference first')
    p.add_argument('--modes', nargs='+', default=['w', 'wa'], choices=['w', 'a', 'wa'], help='sqnr: stem modes')
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', help='file name in <run>/quant/ (default contrast_bins.json / contrast_sqnr.json)')
    a = p.parse_args()
    if a.split not in common.SPLITS or a.split == 'train':
        p.error(f'--split must be one of {[s for s in common.SPLITS if s != "train"]}')
    if a.bins < 2:
        p.error('--bins must be at least 2')
    if a.command == 'stats':
        common.verify_split()
        return run_stats(a)
    a.output = a.output or ('contrast_bins.json' if a.command == 'ap' else 'contrast_sqnr.json')
    if not a.output.endswith('.json') or '/' in a.output:
        p.error('--output is a plain .json file name')
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    (run_ap if a.command == 'ap' else run_sqnr)(a, run, qdir, export)


if __name__ == '__main__':
    main()
