"""P9-6..8. Separate candidate coverage and assignment from score losses after correction."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_band_ap as bap
from quant.gray_report import check, read

ap, band = bap.ap, bap.band
PLANS = {'p96': 'p90', 'p97': 'p91', 'p98': 'p92'}
IOUS = band.hit.IOUS
FIELDS = ['hits', 'uncovered', 'competition', 'filtered', 'greedy', 'fp']
METRICS = ['ceiling', *FIELDS[:-1]]


def register(phase):
    info, tasks, ids, cats, _ = bap.register(PLANS[phase])
    parent = read(common.ROOT / 'band' / f"BAND_{info['parent']}.json")
    path = common.ROOT / 'point' / f"POINT_{parent['point']}.json"
    point = read(path)
    check(common.sha256(path) == parent['point_sha256'], 'Operating points changed')
    cuts = {(r['role'], r['seed']): [x['cutoff'] for x in r['folds']]
            for r in point['runs'] if r['precision'] == 'fp16'}
    images, categories, gt, sha = band.op.errors.read_gt(common.annotation_path('val'))
    check(sorted(images) == ids and cats == categories and sha == point['annotations_sha256']
          and all(band.hit.eligible(g) for group in gt.values() for g in group), 'Unexpected GT or ignored target')
    folds = band.op.partitions(ids)
    check(ap.digest(folds) == parent['folds_sha256'], 'Changed reference folds')
    assignment = {iid: j for j, fold in enumerate(folds) for iid in fold}
    weights = band.hit.refit.weights_for(len(ids), np.asarray([assignment[i] for i in ids]))
    totals = np.array([sum(len(gt[c, i]) for c in cats) for i in ids], dtype=np.int64)
    positives = weights @ totals
    check(positives[0] == parent['gt'] and np.all(positives > 0), 'Wrong GT count')
    reg = {k: v for k, v in info.items() if k not in ('phase', 'primary', 'reference', 'reference_sha256')}
    reg.update(phase=phase, point=parent['point'], point_sha256=parent['point_sha256'], gt=parent['gt'],
               classes=point['classes'], folds_sha256=parent['folds_sha256'], ious=list(IOUS),
               fields=FIELDS, metrics=METRICS, minimum_score=band.op.errors.SCORE_THRESHOLD,
               max_detections=band.op.errors.MAX_DETECTIONS,
               primary='B shifted corrected IoU .75 INT8 minus FP16 maximum recall')
    return reg, tasks, ids, cats, gt, cuts, assignment, weights, positives


def assignment(graph):
    """Each row is a ground truth's adjacent candidate indices. Allow augmenting paths."""
    owners = {}

    def augment(row, seen):
        for col in graph[row]:
            if col in seen:
                continue
            seen.add(col)
            if col not in owners or augment(owners[col], seen):
                owners[col] = row
                return True
        return False

    for row in range(len(graph)):
        augment(row, set())
    return owners


def maximum(graph):
    return len(assignment(graph))


def verified_size(edges):
    """Cross-check the augmenting path implementation against an independent linear assignment."""
    from scipy.optimize import linear_sum_assignment
    if not edges.size or not edges.any():
        return 0
    count = maximum([np.flatnonzero(row).tolist() for row in edges])
    rows, cols = linear_sum_assignment(edges.astype(np.int8), maximize=True)
    check(count == int(edges[rows, cols].sum()), 'Assignment algorithms disagree')
    return count


def decompose(truth, detections, threshold, overlap):
    """Telescoping differences of cardinalities, not identities of individual missed boxes."""
    active = np.array([band.op.errors.active(d['score'], threshold) for d in detections], dtype=bool)
    selected = [d for d, use in zip(detections, active) if use]
    if not truth or not detections:
        return [0, len(truth), 0, 0, 0, len(selected)]
    edges = np.array([[band.op.errors.iou(g['bbox'], d['bbox']) >= overlap for d in detections] for g in truth])
    covered = int(edges.any(1).sum())
    full = verified_size(edges)
    kept = verified_size(edges[:, active])
    greedy, fp, _ = band.op.errors.match(truth, selected, overlap)
    hits = len(greedy)
    check(len(truth) >= covered >= full >= kept >= hits and hits + len(fp) == len(selected),
          'Invalid matching order')
    return [hits, len(truth) - covered, covered - full, full - kept, kept - hits, len(fp)]


def counts(rows, ids, cats, gt, cutoffs, folds):
    by_image = defaultdict(list)
    for d in rows:
        if d['score'] >= band.op.errors.SCORE_THRESHOLD:
            by_image[d['image_id']].append(d)
    result = np.zeros((len(ids), len(IOUS), len(cats), len(FIELDS)), dtype=np.int64)
    for i, iid in enumerate(ids):
        groups = defaultdict(list)
        for d in sorted(by_image[iid], key=lambda x: -x['score'])[:band.op.errors.MAX_DETECTIONS]:
            groups[d['category_id']].append(d)
        for j, cid in enumerate(sorted(cats)):
            for u, overlap in enumerate(IOUS):
                result[i, u, j] = decompose(gt[cid, iid], groups[cid], cutoffs[folds[iid]], overlap)
    return result


def evaluate(task, inputs):
    reg, _, ids, cats, gt, cuts, folds = inputs[:7]
    job, archive, binding, changed, part, _, _ = task
    key, path, digest, engine, _ = job
    data = read(path)
    ap.verify_prediction(data, ids, key[2], engine, None if key[-1] == 'native' else reg['target'])
    with gzip.open(archive, 'rt', encoding='utf8') as f:
        replacements, timing = band.checked_packet(json.load(f), changed, binding, cats)
    check(common.sha256(archive) == part['cache_sha256'] and timing == part['changed_image_median_ms']
          and common.sha256(path) == digest, 'Source changed')
    orig = data['results']
    updated = band.substitute(orig, ids, replacements)
    result = np.stack([counts(rows, ids, cats, gt, cuts[key[:2]], folds) for rows in (orig, updated)], axis=1)
    check(np.array_equal(result.sum((0, 3))[..., [0, -1]], [part['before'], part['after']]),
          'Historical hit and FP margins differ')
    check(np.all(result[..., :-1].sum((0, 3, 4)) == reg['gt']), 'Missing target')
    return result


def rates(counts_by_image, weights, positives):
    # image, before/after, IoU, field. The upper bound is hits plus the final two losses.
    upper = counts_by_image[..., 0] + counts_by_image[..., 3] + counts_by_image[..., 4]
    metrics = np.concatenate((upper[..., None], counts_by_image[..., :-1]), axis=-1)
    weighted = (weights @ metrics.reshape(len(metrics), -1)).reshape(len(weights), *metrics.shape[1:])
    check(np.all(weighted[..., 1:].sum(-1) == positives[:, None, None]), 'Invalid weighted GT total')
    return 100 * weighted / positives[:, None, None, None]


def describe(x):
    check(x.shape == (ap.DRAWS + 1, len(METRICS)) and np.isfinite(x).all(), 'Incomplete contrasts')
    check(np.allclose(x[:, 1:].sum(1), 0, rtol=0, atol=1e-9)
          and np.allclose(x[:, 0], -x[:, 2:4].sum(1), rtol=0, atol=1e-9), 'Non-additive decomposition')
    return dict(point=x[0].tolist(), percentile_95=np.quantile(x[1:], [.025, .975], axis=0).tolist())


def summarize(data):
    result = {}
    for role in band.ROLES:
        result[role] = {}
        for view in ap.VIEWS:
            half, quant = [np.mean([data[role, seed, tag, view] for seed in ap.SEEDS], axis=0) for tag in ap.TAGS]
            gap = quant - half
            contrasts = dict(original_gap=gap[:, 0], corrected_gap=gap[:, 1], fp16=half[:, 1] - half[:, 0],
                             int8=quant[:, 1] - quant[:, 0], gap_change=gap[:, 1] - gap[:, 0])
            check(np.allclose(contrasts['int8'] - contrasts['fp16'], contrasts['gap_change'],
                              rtol=0, atol=1e-9), 'Inconsistent change in gap')
            result[role][view] = {key: [describe(values[:, i]) for i in range(2)]
                                  for key, values in contrasts.items()}
    return result


def process(phase, action, seal):
    inputs = register(phase)
    reg, tasks = inputs[:2]
    frozen = common.ROOT / f'{phase}_inputs.json'
    bap.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(tasks), 'paired streams, no ignored targets')
        return
    runs, data = [], {}
    for task in tasks:
        key = task[0][0]
        values = evaluate(task, inputs)
        data[key] = rates(values.sum(3), *inputs[-2:])
        runs.append(dict(role=key[0], seed=key[1], precision=key[2], view=key[3], engine_sha256=task[0][3],
                         counts_sha256=hashlib.sha256(values.astype('<i8').tobytes()).hexdigest(),
                         counts=values.sum(0).tolist()))
        print('VERIFIED', phase, *key, flush=True)
    check(len(data) == 24 and register(phase)[:2] == (reg, tasks), 'Incomplete or changed inputs')
    bap.FREEZE(frozen, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), runs=runs, results=summarize(data))
    if action == 'run':
        check(shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 2**20, 'Low disk space')
    bap.FREEZE(common.ROOT / f'CEIL_{phase}.json', summary, action)
    print('AUDITED', phase, '24 paired streams, two assignments, 2000 draws, 240 intervals', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('CEIL' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(ap.PLANS[bap.PLANS[PLANS[args.phase]][1]])[0]
    if args.action == 'plan':
        print('CEIL', dataset)
        return
    if args.action != 'run' and (common.DATASET != dataset or 'DETR_SPLIT_MANIFEST' in os.environ):
        env = dict(os.environ, DETR_DATASET=dataset, CUDA_VISIBLE_DEVICES='')
        env.pop('DETR_SPLIT_MANIFEST', None)
        subprocess.run([sys.executable, '-Bu', __file__, *sys.argv[1:]], env=env, check=True)
        return
    check(common.DATASET == dataset and 'DETR_SPLIT_MANIFEST' not in os.environ, 'Unexpected dataset')
    try:
        process(args.phase, args.action, args.seal)
    except Exception:
        print('FAILED', args.phase, 'CEIL', flush=True)
        raise


if __name__ == '__main__':
    main()
