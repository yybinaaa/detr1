"""P10-3..5. Separate retained candidate coverage from the effect of a class constraint."""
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
from quant import gray_band_ceiling as ceiling
from quant.gray_report import check, read

ap, band, bap = ceiling.ap, ceiling.band, ceiling.bap
PLANS = {'p103': 'p96', 'p104': 'p97', 'p105': 'p98'}
IOUS = ceiling.IOUS
METRICS = ['same', 'any', 'class_cost', 'no_overlap', 'wrong_only', 'same_competition', 'any_competition']
STATES = ['none', 'other_only', 'same']


def register(phase):
    prior = PLANS[phase]
    info, tasks, ids, cats, gt, _, _, weights, positives = ceiling.register(prior)
    root = common.ROOT / 'ceiling'
    frozen = root / f'{prior}_inputs.json'
    bap.FREEZE(frozen, info, 'report')
    path = root / f'CEIL_{prior}.json'
    old = read(path)
    refs = {(r['role'], r['seed'], r['precision'], r['view']): r for r in old['runs']}
    check(all(old[k] == v for k, v in info.items()) and old['inputs_sha256'] == common.sha256(frozen)
          and len(refs) == len(old['runs']) == 24, 'Changed ceiling reference')
    check(len({g['id'] for rows in gt.values() for g in rows}) == info['gt'], 'Duplicate GT identifiers')
    reg = {k: v for k, v in info.items() if k not in ('phase', 'primary', 'fields', 'metrics')}
    reg.update(phase=phase, ceiling=prior, ceiling_sha256=common.sha256(path), metrics=METRICS, states=STATES,
               primary='B shifted corrected IoU .75 INT8 minus FP16 class-agnostic maximum recall')
    return reg, tasks, ids, cats, gt, weights, positives, refs


def one_image(truth, detections):
    """States describe incident edges before assignment, never an arbitrarily chosen optimal match."""
    out = np.zeros((2, len(METRICS)), dtype=np.int64)
    states = np.zeros((len(truth), 2), dtype=np.int64)
    if not truth or not detections:
        out[:, 3] = len(truth)
        return out, states
    iou = np.array([[band.op.errors.iou(g['bbox'], d['bbox']) for d in detections] for g in truth])
    classes = np.equal.outer([g['category_id'] for g in truth], [d['category_id'] for d in detections])
    for u, overlap in enumerate(IOUS):
        any_edge = iou >= overlap
        same_edge = any_edge & classes
        covered = any_edge.any(1)
        correct = same_edge.any(1)
        states[:, u] = covered.astype(np.int64) + correct
        any_count = ceiling.verified_size(any_edge)
        same_count = ceiling.verified_size(same_edge)
        check(same_count <= any_count <= covered.sum() and same_count <= correct.sum(),
              'Inconsistent optimal matching')
        out[u] = [same_count, any_count, any_count - same_count, len(truth) - covered.sum(),
                  covered.sum() - correct.sum(), correct.sum() - same_count, covered.sum() - any_count]
    check(np.all(states[:, 1] <= states[:, 0]) and np.all(out[1, :2] <= out[0, :2]), 'Non-nested IoU')
    return out, states


def measure(rows, ids, cats, gt):
    by_image = defaultdict(list)
    for d in rows:
        if d['score'] >= band.op.errors.SCORE_THRESHOLD:
            by_image[d['image_id']].append(d)
    values = np.empty((len(ids), 2, len(METRICS)), dtype=np.int64)
    states = []
    for i, iid in enumerate(ids):
        truth = [g for c in sorted(cats) for g in gt[c, iid]]
        det = sorted(by_image[iid], key=lambda d: -d['score'])[:band.op.errors.MAX_DETECTIONS]
        values[i], labels = one_image(truth, det)
        states.append(labels)
    return values, np.concatenate(states)


def transition(left, right, labels, size):
    """Count paired FP16 -> INT8 incident-edge states per class and ground truth."""
    check(left.shape == right.shape == (len(labels), 2, 2)
          and np.all((left >= 0) & (left < 3)) and np.all((right >= 0) & (right < 3)),
          'Invalid coverage states')
    table = np.zeros((2, 2, size, 3, 3), dtype=np.int64)
    for k in range(2):
        for u in range(2):
            np.add.at(table[k, u], (labels, left[:, k, u], right[:, k, u]), 1)
    check(np.all(table.sum((3, 4)) == np.bincount(labels, minlength=size)), 'Missing GT transitions')
    return table


def evaluate(task, inputs, labels):
    reg, _, ids, cats, gt, _, _, refs = inputs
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
    before, after = [measure(rows, ids, cats, gt) for rows in (orig, updated)]
    values = np.stack((before[0], after[0]), axis=1)
    states = np.stack((before[1], after[1]), axis=1)
    prior = np.asarray(refs[key]['counts'])
    check(engine == refs[key]['engine_sha256'] and np.array_equal(values[..., 0].sum(0),
          prior[..., [0, 3, 4]].sum((2, 3))), 'Changed class-aware matching')
    check(np.array_equal(values[..., 5].sum(0), prior[..., 2].sum(2)), 'Changed competition')
    for i in range(len(cats)):
        check(np.array_equal((states[labels == i] < 2).sum(0), prior[:, :, i, 1]),
              'Changed class-aware coverage')
    return values, states


def truth_labels(inputs):
    _, _, ids, cats, gt = inputs[:5]
    return np.array([j for i in ids for j, c in enumerate(sorted(cats)) for _ in gt[c, i]], dtype=np.int64)


def rates(values, weights, positives):
    x = (weights @ values.reshape(len(values), -1)).reshape(len(weights), *values.shape[1:])
    check(np.all(x[..., 0] + x[..., 3:6].sum(-1) == positives[:, None, None])
          and np.all(x[..., 1] + x[..., 3] + x[..., 6] == positives[:, None, None])
          and np.array_equal(x[..., 2], x[..., 1] - x[..., 0]), 'Non-additive coverage')
    return 100 * x / positives[:, None, None, None]


def describe(x):
    check(x.shape == (ap.DRAWS + 1, len(METRICS)) and np.isfinite(x).all(), 'Incomplete contrasts')
    check(np.allclose(x[..., 1] - x[..., 0], x[..., 2], atol=1e-9, rtol=0)
          and np.allclose(x[..., 1] + x[..., 3] + x[..., 6], 0, atol=1e-9, rtol=0)
          and np.allclose(x[..., 0] + x[..., 3:6].sum(-1), 0, atol=1e-9, rtol=0), 'Invalid contrast')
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
    reg, tasks, _, cats, _, weights, positives, _ = inputs
    frozen = common.ROOT / f'{phase}_inputs.json'
    bap.FREEZE(frozen, reg, 'run' if seal else 'report')
    labels = truth_labels(inputs)
    check(len(labels) == reg['gt'] and ap.TAGS == ('fp16', 'int8'), 'Unexpected pairing')
    if action == 'check':
        print('CHECKED', phase, len(tasks), 'streams, matched GT order')
        return
    data, runs, states = {}, [], {}
    for task in tasks:
        key = task[0][0]
        values, states[key] = evaluate(task, inputs, labels)
        data[key] = rates(values, weights, positives)
        digest = hashlib.sha256(values.astype('<i8').tobytes() + states[key].astype('<i8').tobytes())
        runs.append(dict(role=key[0], seed=key[1], precision=key[2], view=key[3], engine_sha256=task[0][3],
                         counts_sha256=digest.hexdigest(), counts=values.sum(0).tolist()))
        print('VERIFIED', phase, *key, flush=True)
    paired = []
    for a in band.ROLES:
        for seed in ap.SEEDS:
            for view in ap.VIEWS:
                table = transition(states[a, seed, 'fp16', view], states[a, seed, 'int8', view], labels, len(cats))
                paired.append(dict(role=a, seed=seed, view=view, transitions=table.tolist()))
    check(len(data) == 24 and len(paired) == 12 and register(phase)[:2] == (reg, tasks), 'Changed inputs')
    bap.FREEZE(frozen, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), runs=runs, paired=paired, results=summarize(data))
    if action == 'run':
        check(shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 2**20, 'Low disk space')
    bap.FREEZE(common.ROOT / f'COV_{phase}.json', summary, action)
    print('AUDITED', phase, '24 streams, 12 transitions, 2000 paired draws, 280 intervals', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('COV' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(ap.PLANS[bap.PLANS[ceiling.PLANS[PLANS[args.phase]]][1]])[0]
    if args.action == 'plan':
        print('COV', dataset)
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
        print('FAILED', args.phase, 'COV', flush=True)
        raise


if __name__ == '__main__':
    main()
