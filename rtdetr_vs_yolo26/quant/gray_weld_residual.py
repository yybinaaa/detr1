"""P21-5. Repeatability of signed errors on small pores actually detected across seeds."""
import hashlib
from itertools import combinations
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_weld_paired_ap as weld, paired_int8_errors as paired
from quant.gray_report import check, read
from quant.gray_transfer import freeze

ROOT = common.ROOT
PARENTS = {
    'WELDAP_p213.json': 'd0d6202f9804115927e87229208a50b0fe88b3581269245256b4bb60d40203ae',
    'WELDCON_p214.json': '68c714f7ae817f2ebfb9eb4e919bb73a856d74c4be96525499f2674e2253a79b',
}
# FP16 only, INT8 only, both, neither among all pores (issue 155).
REFERENCE = ((40, 40, 661, 895), (42, 34, 649, 911), (36, 31, 634, 935))
PAIRS = tuple(combinations(range(3), 2))
FIELDS = ('center', 'half_size', 'center_minus_half_size')


def space():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'), 'Requires CPU queue')
    check(shutil.disk_usage(ROOT).free >= 17039360 * 1024, 'Insufficient output allowance')


def registration():
    base, ids, groups = weld.registration()
    source = ROOT / 'previous'
    refs = []
    for name, sha in PARENTS.items():
        path = source / name
        check(common.sha256(path) == sha, 'Incorrect upstream summary')
        ref = read(path)
        check(ref['inputs_sha256'] == common.sha256(source / (ref['phase'] + '_inputs.json')),
              'Upstream input manifest changed')
        refs.append(ref)
    prev, last = refs
    freeze(source / 'p213_inputs.json', base, 'report')
    check(all(prev[k] == v for k, v in base.items()) and last['views']['native'] == prev['paired_ap']
          and last['jobs'] == base['jobs'], 'Native references disagree')
    images, categories, gt, sha = paired.read_gt(common.annotation_path('val'))
    check(sha == weld.ANN_HASH and categories[1]['name'] == 'porosity', 'Unexpected annotations')
    pores = {r['id']: r for i in ids for r in gt[1, i] if not (r.get('ignore') or r.get('iscrowd'))}
    small = {k: r for k, r in pores.items() if is_small(r, images[r['image_id']])}
    check((len(pores), len(small)) == (1636, 1393), 'Unexpected population')
    reg = dict(base, phase='p215', parents=PARENTS, primary='fp16 own center_minus_half_size',
               pores=len(pores), small=len(small), score=.5, iou=.5, size_lt=16, long_side=1280,
               small_ids_sha256=weld.ap.digest(sorted(small)), metrics=list(FIELDS),
               categories=['porosity'], seeds=list(weld.ap.SEEDS), scale=10000,
               pairs=[[weld.ap.SEEDS[i], weld.ap.SEEDS[j]] for i, j in PAIRS])
    return reg, ids, groups, images, categories, gt, small


def is_small(row, image):
    w, h = row['bbox'][2:]
    return math.sqrt(w*h) * 1280 / max(image['width'], image['height']) < 16


def direct_match(gts, detections):
    """Independent check using the retained prefix and explicit IoU ordering."""
    remaining = {i: g for i, g in enumerate(gts) if not (g.get('ignore') or g.get('iscrowd'))}
    hits = {}
    for det in sorted(detections, key=lambda d: -d['score']):
        if det['score'] < .5 or not remaining:
            break
        x, y, w, h = det['bbox']
        candidates = []
        for i, g in remaining.items():
            a, b, u, v = g['bbox']
            area = max(0, min(x+w, a+u)-max(x, a)) * max(0, min(y+h, b+v)-max(y, b))
            candidates.append((area/(w*h + u*v - area), i))
        overlap, index = max(candidates)
        if overlap >= .5:
            hits[remaining.pop(index)['id']] = (det['bbox'], det['score'])
    return hits


def match_stream(job, ids, images, categories, gt):
    tag, seed = job['tag'], job['seed']
    path = ROOT / 'inputs' / str(seed) / tag / 'predictions.json'
    weld.validate_predictions(read(path), job, ids)
    pred, meta = paired.read_predictions(path, 'fp16' if tag == 'fp16' else 'int8',
                                         images, categories, job['engine'])
    check(meta['file_sha256'] == job['predictions_sha256'], 'Wrong native file')
    hits = {}
    for i in ids:
        rows, detections = gt[1, i], pred[1, i]
        _, matched = paired.classify(rows, detections, .5)
        actual = {k: (d['bbox'], d['score']) for k, d in matched.items() if d['score'] >= .5}
        check(actual == direct_match(rows, detections), 'Independent match differs')
        hits.update({k: box for k, (box, _) in actual.items()})
    print('VERIFIED p215', seed, tag, flush=True)
    return hits


def errors(gt, boxes):
    """Rows are GTs. Columns are seeds, then x/y center and half-extent."""
    check(gt.ndim == 2 and gt.shape[1] == 4 and boxes.shape == (len(gt), 3, 4)
          and np.isfinite(gt).all() and np.isfinite(boxes).all()
          and (gt[:, 2:] > 0).all() and (boxes[:, :, 2:] > 0).all(), 'Invalid rectangles')
    wh = gt[:, None, 2:]
    delta = (boxes - gt[:, None, :]).reshape(len(gt), 3, 2, 2) / wh[:, :, None, :]
    half = delta[:, :, 1] / 2
    return np.stack([delta[:, :, 0] + half, half], axis=2) * 100


def products(e):
    squared = (e*e).sum(axis=3)
    cross = np.stack([(e[:, i]*e[:, j]).sum(axis=2) for i, j in PAIRS], axis=1)
    # Mean cross product = mean squared norm minus the sample variance summed over axes.
    np.testing.assert_allclose(cross.mean(1), squared.mean(1) - e.var(1, ddof=1).sum(2),
                               atol=1.e-9, rtol=0)
    return squared, np.concatenate([cross, cross[:, :, :1]-cross[:, :, 1:]], axis=2)


def edge_audit(gt, boxes, order):
    """Explicit copies, using sides instead of center and extent as the starting point."""
    g, b = gt[order, None, :], boxes[order]
    low = 100 * (b[:, :, :2] - g[:, :, :2]) / g[:, :, 2:]
    high = 100 * ((b[:, :, :2] + b[:, :, 2:]) - (g[:, :, :2] + g[:, :, 2:])) / g[:, :, 2:]
    same, opposite = [], []
    for i, j in PAIRS:
        same.append(((low[:, i]*low[:, j] + high[:, i]*high[:, j])/2).sum(1))
        opposite.append(((low[:, i]*high[:, j] + high[:, i]*low[:, j])/2).sum(1))
    total, diff = np.mean(same), np.mean(opposite)
    return np.array([(total+diff)/2, (total-diff)/2, diff])


def cohort(small, streams, selected, groups, draws, audits):
    keys = sorted(selected)
    check(keys and set(keys) <= small.keys() and len(streams) == 3, 'Invalid matched cohort')
    gt = np.asarray([small[k]['bbox'] for k in keys], dtype=float)
    boxes = np.asarray([[s[k] for s in streams] for k in keys], dtype=float)
    squared, cross = products(errors(gt, boxes))
    by_image = {}
    for j, k in enumerate(keys):
        by_image.setdefault(small[k]['image_id'], []).append(j)
    # Sum sufficient statistics within groups, never take an unweighted mean of image means.
    rows = [[j for iid in group for j in by_image.get(iid, [])] for group in groups]
    check(sorted(j for ids in rows for j in ids) == list(range(len(keys))), 'Invalid groups')
    sizes = np.array(list(map(len, rows)))
    n = sizes[draws].sum(1)
    check((n > 0).all(), 'Empty resampled cohort')
    per_target = cross.mean(1)
    sums = np.array([per_target[idx].sum(0) for idx in rows])
    samples = sums[draws].sum(1) / n[:, None]
    point = per_target.mean(0)
    np.testing.assert_allclose(samples[:, 2], samples[:, 0]-samples[:, 1], atol=1.e-9, rtol=0)
    for t in (None, *audits):
        draw = range(len(rows)) if t is None else draws[t]
        order = [j for g in draw for j in rows[g]]
        check(len(order) == (len(keys) if t is None else n[t]), 'Lost repeated targets')
        np.testing.assert_allclose(edge_audit(gt, boxes, order), point if t is None else samples[t],
                                   atol=1.e-8, rtol=0)
    return dict(n=len(keys), images=len(by_image), groups=int((sizes > 0).sum()),
                ids_sha256=weld.ap.digest(keys), square_by_seed=squared.mean(0).tolist(),
                by_pair=cross.mean(0).tolist(), point=point.tolist(),
                percentile_95=np.quantile(samples, [.025, .975], axis=0, method='linear').tolist(),
                samples_sha256=hashlib.sha256(samples.astype('<f8').tobytes()).hexdigest())


def analyze(hits, groups, small):
    keys = set(small)
    check(set(hits) == set(weld.KEYS), 'Missing stream')
    history = []
    for seed, ref in zip(weld.ap.SEEDS, REFERENCE):
        p, i = [set(hits[seed, tag]) for tag in weld.TAGS[:2]]
        counts = (len(p-i), len(i-p), len(p&i), 1636-len(p|i))
        check(counts == ref, 'Issue 155 match counts differ')
        history.append(list(counts))
        print('VERIFIED p215', seed, 'paired', flush=True)
    shared = keys.intersection(*hits.values())
    draws = weld.ap.indices(len(groups))
    results = {}
    for tag in weld.TAGS:
        streams = [hits[seed, tag] for seed in weld.ap.SEEDS]
        own = keys.intersection(*streams)
        results[tag] = dict(all_hits=[len(r) for r in streams], small_hits=[len(keys & r.keys()) for r in streams],
                            own=cohort(small, streams, own, groups, draws, weld.ap.AUDIT),
                            shared=cohort(small, streams, shared, groups, draws, weld.ap.AUDIT))
    return dict(reference_fp16_only_int8_only_both_neither=history, results=results)


def process(phase, action, seal):
    space()
    reg, ids, groups, images, categories, gt, small = registration()
    path = ROOT / (phase + '_inputs.json')
    freeze(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED p215 native signed residual protocol')
        return
    hits = {(j['seed'], j['tag']): match_stream(j, ids, images, categories, gt) for j in reg['jobs']}
    summary = dict(reg, inputs_sha256=common.sha256(path), **analyze(hits, groups, small))
    check(registration()[0] == reg, 'Input changed')
    freeze(path, reg, 'report')
    space()
    freeze(ROOT / 'WELDRES_p215.json', summary, action)
    print('AUDITED p215 9 streams, 3 pairs, 6 cohorts, 2000 grouped draws, explicit edges', flush=True)


if __name__ == '__main__':
    weld.box.cli(__file__, __doc__, {'p215': 'weld'}, 'WELDRES', lambda _: 'weld', process)
