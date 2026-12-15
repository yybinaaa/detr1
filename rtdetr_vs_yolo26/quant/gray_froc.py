"""P7-0..2. Descriptive validation FROC at common per-image false-positive caps."""
import argparse
import hashlib
from itertools import groupby
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_refit_bootstrap as refit
from quant.gray_report import check, read

ap, op, cut = refit.ap, refit.op, refit.cut
PLANS = {'p70': 'p66', 'p71': 'p67', 'p72': 'p68'}
BUDGETS = (0.25, 0.5, 1., 2.)
PRIMARY = 1.
FREEZE = ap.shift.gs.tf.freeze


def register(phase):
    parent = PLANS[phase]
    info, jobs, truth, labels, original, previous = refit.register(parent)
    root = common.ROOT / 'refit'
    inputs = root / f'{parent}_inputs.json'
    FREEZE(inputs, info, 'report')
    path = root / f'REFIT_{parent}.json'
    report = read(path)
    check(all(report[k] == v for k, v in info.items()) and report['inputs_sha256'] == common.sha256(inputs)
          and len(report['cache_sha256']) == 30, 'Unexpected refit parent')
    pairs = {}
    for i, source in enumerate(original):
        key = source['role'], source['seed'], source['precision']
        pair = jobs[2 * i:2 * i + 2]
        check([job[0] for job in pair] == [(*key, view) for view in ap.VIEWS]
              and [job[2] for job in pair] == source['predictions_sha256']
              and all(job[3] == source['engine_sha256'] for job in pair), 'Changed prediction pair')
        pairs[key] = pair
    check(len(pairs) == 30 and len(jobs) == 60, 'Incomplete prediction pairs')
    reg = {k: info[k] for k in ('dataset', 'target', 'images', 'models', 'seeds', 'split', 'generator',
                               'seed', 'draws', 'draws_sha256', 'audit_indices', 'iou')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), source_reports=previous['source_reports'],
               budgets=list(BUDGETS), primary=PRIMARY, max_detections=op.errors.MAX_DETECTIONS,
               minimum_score=op.errors.SCORE_THRESHOLD, evaluation='empirical_validation_froc')
    return reg, pairs, truth, refit.weights_for(info['images'], labels), previous['gt']


def curve(stream, weights, caps):
    """Return weighted TP and FP counts for each whole-score prefix within each cap."""
    results = np.zeros((len(weights), len(caps), 2), dtype=np.int64)
    size = len(stream.index)
    if not size:
        return results
    # Grow only until the maximum cap is exceeded. Roll back the entire
    # violating tie, even when the prefix ends in the middle of that tie.
    start_size = min(size, max(32, 2 * (int(caps[-1]) + 1)))
    for i, freq in enumerate(weights):
        end = start_size
        while True:
            mass = freq[stream.index[:end]]
            fp = np.cumsum(mass * stream.fp[:end], dtype=np.int64)
            if end == size or fp[-1] > caps[-1]:
                break
            end = min(size, end * 2)
        first = fp.searchsorted(caps, side='right')
        stop = first.copy()
        bad = first < end
        stop[bad] = stream.negative.searchsorted(stream.negative[first[bad]], side='left')
        prefix = np.cumsum(mass, dtype=np.int64)
        actual = np.where(stop, fp[stop - 1], 0)
        results[i, :, 0] = np.where(stop, prefix[stop - 1], 0) - actual
        results[i, :, 1] = actual
    return results


def replay(rows, weights, caps):
    """Independent scalar check. Accumulate by tied score before accepting any events."""
    ids = sorted(rows)
    events = sorted(((s, i, k) for i, iid in enumerate(ids) for s, k, _ in rows[iid][0]), reverse=True)
    out = np.zeros((len(weights), len(caps), 2), dtype=np.int64)
    for i, freq in enumerate(weights.tolist()):
        tp = fp = j = 0
        for _, tie in groupby(events, key=lambda e: e[0]):
            pos = neg = 0
            for _, idx, status in tie:
                if status == 'tp':
                    pos += freq[idx]
                else:
                    neg += freq[idx]
            while j < len(caps) and fp + neg > caps[j]:
                out[i, j] = tp, fp
                j += 1
            if j == len(caps):
                break
            tp += pos
            fp += neg
        out[i, j:] = tp, fp
    return out


def evaluate(rows, weights, positives, caps):
    counts = curve(cut.Ranked(rows), weights, caps)
    audit = [0, *(1 + i for i in ap.AUDIT)]
    check(np.array_equal(replay(rows, weights[audit], caps), counts[audit]), 'Tied-score replay failed')
    check(np.all(counts >= 0) and np.all(counts[:, :, 1] <= caps)
          and np.all(counts[:, :, 0] <= positives[:, None]) and np.all(np.diff(counts, axis=1) >= 0),
          'Invalid FROC counts')
    return counts


def contrasts(data, denominators):
    results = {}
    for tag in ap.TAGS:
        means = {a: np.stack([data[a, s, tag] for s in ap.SEEDS]).mean(0)
                 / denominators[:, None, None, :] for a in ap.ROLES}
        results[tag] = {}
        for a, b in ap.CONTRASTS:
            diff = means[a] - means[b]
            views = {name: diff[:, v] for v, name in enumerate(ap.VIEWS)}
            views['change'] = views['shifted'] - views['native']
            results[tag][a + b] = {w: [refit.interval(arr[:, j]) for j in range(len(BUDGETS))]
                                    for w, arr in views.items()}
    return results


def process(phase, action, seal):
    reg, pairs, truth, weights, gt = register(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    FREEZE(frozen, reg, 'run' if seal else 'report')
    images, cats, ann = truth
    targets = [sum(not (g.get('ignore') or g.get('iscrowd')) for c in cats for g in ann[c, i])
               for i in sorted(images)]
    positives = weights @ np.array(targets, dtype=np.int64)
    n = len(images)
    check(positives[0] == gt and np.all(positives > 0) and np.all(weights.sum(1) == n), 'Wrong denominators')
    caps = np.floor(np.array(BUDGETS) * n).astype(np.int64)
    if action == 'check':
        print('CHECKED', phase, len(pairs), 'pairs, caps', caps.tolist())
        return
    data, runs = {}, []
    for key, pair in pairs.items():
        counts = np.stack([evaluate(op.events(job, truth, reg['target']), weights, positives, caps)
                           for job in pair], axis=1)
        data[key] = counts
        runs.append(dict(role=key[0], seed=key[1], precision=key[2], engine_sha256=pair[0][3],
                         predictions_sha256=[job[2] for job in pair],
                         counts_sha256=hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest(),
                         counts={name: counts[0, v].tolist() for v, name in enumerate(ap.VIEWS)}))
        print('VERIFIED', phase, *key, flush=True)
    check(register(phase)[0] == reg, 'Inputs changed during evaluation')
    FREEZE(frozen, reg, 'report')
    rates = np.stack((positives / 100., weights.sum(1)), axis=1)
    summary = dict(reg, inputs_sha256=common.sha256(frozen), gt=gt, caps=caps.tolist(), runs=runs,
                   contrasts=contrasts(data, rates))
    if action == 'run':
        check(shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 2**20, 'Low disk space')
    FREEZE(common.ROOT / f'FROC_{phase}.json', summary, action)
    print('AUDITED', phase, '30 engines, 60 streams, 2000 paired draws, 4 caps', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('FROC' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = op.ap.shift.plan(op.ap.PLANS[op.PLANS[cut.PLANS[refit.PLANS[PLANS[args.phase]]]]])[0]
    if args.action == 'plan':
        print('FROC', dataset)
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
        print('FAILED', args.phase, 'FROC', flush=True)
        raise


if __name__ == '__main__':
    main()
