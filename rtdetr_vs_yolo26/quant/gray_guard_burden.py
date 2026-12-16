"""P18-0..2. Separate repeated false positives from the first false positive per image."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_single as single
from quant.gray_report import check

triad, transition, reserve = single.triad, single.transition, single.reserve
gr, guard, ap, br = triad.gr, triad.guard, triad.ap, triad.br
PLANS = {'p180': 'p176', 'p181': 'p177', 'p182': 'p178'}
IMAGE = ['any_fp', 'multiple_fp', 'extra_fp']
REMOVED = ['fp_multi', 'fp_single', 'fp_balance', 'tp_multi', 'tp_other']


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, previous = single.register(parent)
    ref, sha = triad.upstream('guard_single', parent, 'SINGLE')
    guard.FREEZE(common.ROOT / 'guard_single' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == v for k, v in info.items()) and info['fit_iou'] == .75 and not info['fit_per_iou']
          and len(runs) == len(ref['runs']) == 6 and set(prior[1]) == set(runs), 'Wrong shared policy')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, image_metrics=IMAGE,
               removal_metrics=REMOVED, primary='B shifted mixed IoU .75 removed FP multi minus single per image')
    fields = {k: ref[k] for k in ('results', 'costs', 'limits', 'joint', 'transfer')}
    return reg, tasks, inputs, domain, old, (prior, runs), (previous, fields)


def summarize_images(counts, weights):
    """Assign each image to a stratum before tightening the score threshold."""
    check(counts.shape == (*weights.shape, 2, 2) and counts.dtype.kind in 'iu'
          and weights.dtype.kind in 'iu' and (weights >= 0).all() and (counts >= 0).all()
          and (counts[:, :, 1] <= counts[:, :, 0]).all(), 'Invalid per-image counts')
    fp = counts[..., 1].astype(np.int64)
    rates = np.stack((fp > 0, fp > 1, np.maximum(fp - 1, 0)), axis=-1)
    totals = (rates * weights[:, :, None, None]).sum(1, dtype=np.int64)
    removed = counts[:, :, 0].astype(np.int64) - counts[:, :, 1]
    multi = fp[..., 0] > 1
    high = (removed * (weights * multi)[..., None]).sum(1)
    low = (removed * (weights * ~multi)[..., None]).sum(1)
    groups = np.column_stack((high[:, 1], low[:, 1], high[:, 1] - low[:, 1], high[:, 0], low[:, 0]))
    return totals, groups


def literal(rows, labels, cuts, copies):
    """Independently enumerate whole copies and split removed TP/FP by original FP count."""
    levels = np.zeros((2, 3), dtype=np.int64)
    lost = np.zeros(5, dtype=np.int64)
    for i, fold, n in zip(sorted(rows), labels, copies):
        for _ in range(n):
            tp, fp = [], []
            for b, cutoff in enumerate(cuts[fold]):
                kept = [kind for score, kind, _ in rows[i][0] if score >= cutoff]
                fp.append(kept.count('fp'))
                tp.append(len(kept) - fp[-1])
                levels[b] += (int(fp[-1] > 0), int(fp[-1] > 1), max(fp[-1] - 1, 0))
            group = int(fp[0] < 2)
            lost[group] += fp[0] - fp[1]
            lost[3 + group] += tp[0] - tp[1]
    lost[2] = lost[0] - lost[1]
    return levels, lost


def analyze(streams, weights, labels, cutoffs, totals, audit, *, inspect_counts=None):
    check(weights.shape == (len(cutoffs), len(labels)) and cutoffs.shape[1:] == (br.op.N_FOLDS, 2)
          and (cutoffs[..., 1] >= cutoffs[..., 0]).all(), 'Invalid shared cutoffs')
    levels = np.empty((len(weights), 2, 2, 2, 3), dtype=np.int64)
    losses = np.empty((len(weights), 2, 2, 5), dtype=np.int64)
    check(set(streams) == {(v, u) for v in range(2) for u in range(2)}, 'Missing stream')
    ids = sorted(streams[0, 0])
    check(len(ids) == len(labels) and ((0 <= labels) & (labels < br.op.N_FOLDS)).all()
          and all(sorted(x) == ids for x in streams.values()), 'Unpaired images')
    for (v, u), rows in streams.items():
        counts = np.empty((*weights.shape, 2, 2), dtype=np.int32)
        for h, i in enumerate(ids):
            for k, kind in enumerate(('tp', 'fp')):
                scores = np.sort([-s for s, t, _ in rows[i][0] if t == kind])
                counts[:, h, :, k] = scores.searchsorted(-cutoffs[:, labels[h]], side='right')
        reference = totals[:, v, u]
        check(np.array_equal((counts * weights[:, :, None, None]).sum(1), reference),
              'Per-image replay changed shared endpoints')
        rate, lost = summarize_images(counts, weights)
        check(np.array_equal(rate[..., 0] + rate[..., 2], reference[..., 1])
              and np.array_equal(lost[:, 0] + lost[:, 1], reference[:, 0, 1] - reference[:, 1, 1])
              and np.array_equal(lost[:, 3] + lost[:, 4], reference[:, 0, 0] - reference[:, 1, 0]),
              'Broken per-image accounting')
        for j in audit:
            r, m = literal(rows, labels, cutoffs[j], weights[j])
            check(np.array_equal(r, rate[j]) and np.array_equal(m, lost[j]), 'Literal grouping changed')
        levels[:, v, u], losses[:, v, u] = rate, lost
        if inspect_counts is not None:
            inspect_counts(v, u, counts)
    return levels, losses


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_counts=None, inspect_grid=None):
    a, s, _ = pair[0][0]
    ref = prior[1][a, s]
    weights = inputs[5][br.AUDIT] if smoke else inputs[5]
    audit = range(len(weights)) if smoke else br.AUDIT
    details = {}

    def inspect(key, streams, cutoffs, totals):
        callback = None if inspect_counts is None else lambda v, u, x: inspect_counts(key, v, u, x)
        details[key] = analyze(streams, weights, np.asarray(inputs[9]), cutoffs, totals, audit,
                               inspect_counts=callback)
        if inspect_grid is not None:
            inspect_grid(key, cutoffs)

    data, base, row = single.evaluate(pair, inputs, domain, old, prior[0], smoke, inspect_cutoffs=inspect)
    check(all(row[k] == ref[k] for k in row if not smoke or k != 'counts_sha256')
          and set(details) == set(data), 'Shared cutoff controls changed')
    for j, name in enumerate(('images', 'removed')):
        values = np.stack([details[a, s, t][j] for t in triad.TAGS], axis=3)
        row[name] = values[0].tolist()
        row[name + '_sha256'] = br.bf.digest(values)
    return data, base, details, row


def interval(x):
    check(len(x) == ap.DRAWS + 1 and np.isfinite(x).all(), 'Invalid samples')
    return dict(point=x[0].tolist(), percentile_95=np.quantile(x[1:], [.025, .975], axis=0).tolist())


def summarize(data, positives, n):
    # Rate columns: percentage of images, percentage of images, count per image.
    scale = np.array([100., 100., 1.]) / (n * len(ap.SEEDS))
    denom = np.column_stack([np.full(len(positives), n)] * 3 + [positives / 100.] * 2)
    rates, loss = {}, {}
    for a in ('B', 'F'):
        rates[a], loss[a] = {}, {}
        for t in triad.TAGS:
            x = sum(data[a, s, t][0] for s in ap.SEEDS) * scale
            rates[a][t] = np.concatenate([x, x[..., 1:2, :] - x[..., :1, :]], axis=3)
            y = sum(data[a, s, t][1] for s in ap.SEEDS)
            loss[a][t] = y / (len(ap.SEEDS) * denom[:, None, None, :])
        rates[a]['mixed_int8'] = rates[a]['mixed'] - rates[a]['int8']
    for panel in (rates, loss):
        panel['B-F'] = {k: panel['B'][k] - panel['F'][k] for k in panel['B']}
    image = {a: {k: {v: [[interval(x[:, j, u, b]) for b in range(3)] for u in range(2)]
                     for j, v in enumerate(ap.VIEWS)} for k, x in row.items()} for a, row in rates.items()}
    removal = {a: {k: {v: [interval(x[:, j, u]) for u in range(2)]
                       for j, v in enumerate(ap.VIEWS)} for k, x in row.items()} for a, row in loss.items()}
    return dict(image=image, removal=removal)


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'per-image FP counts, frozen shared cutoff protocol')
        return
    data, baseline, burden, runs = {}, {}, {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        samples, controls, details, row = evaluate(pair, inputs, domain, old, prior)
        check((row['role'], row['seed']) == (a, s), 'Mismatched model or seed')
        burden.update(details)
        baseline.update(controls)
        data.update(samples)
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == len(burden) == 18 and len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    controls = single.summarize(data, baseline, inputs[6], len(inputs[2]), previous[0])
    check(controls == previous[1], 'Shared threshold intervals changed')
    fields = summarize(burden, inputs[6], len(inputs[2]))
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, **fields)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'BURDEN_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 252 controls, 144 image panels, 36 removal panels', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('BURDEN' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    refit_phase = triad.PLANS[transition.PLANS[reserve.PLANS[single.PLANS[PLANS[args.phase]]]]][2]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('BURDEN', dataset)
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
        print('FAILED', args.phase, 'BURDEN', flush=True)
        raise


if __name__ == '__main__':
    main()
