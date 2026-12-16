"""P18-3..5. Compare repeated false positives on paired images under fixed shared cutoffs."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_burden as burden
from quant.gray_report import check

single, triad, transition, reserve = burden.single, burden.triad, burden.transition, burden.reserve
gr, guard, ap, br = triad.gr, triad.guard, triad.ap, triad.br
PLANS = {'p183': 'p180', 'p184': 'p181', 'p185': 'p182'}
CELLS = ['neither', 'int8_only', 'mixed_only', 'both']
METRICS = [name + '_' + cell for name in ('images', 'tp_delta', 'fp_delta', 'extra_delta')
           for cell in CELLS] + ['expected_both', 'excess_both', 'informative']


def strata(inputs):
    ids, cats, gt, weights, positives = inputs[2:7]
    counts = np.array([sum(br.bf.band.hit.eligible(g) for c in cats for g in gt[c, i]) for i in ids])
    check(ids == sorted(ids) and len(ids) == len(set(ids)) and np.array_equal(weights @ counts, positives),
          'Different image ordering or GT totals')
    return np.column_stack((inputs[9], counts)).astype(np.int64)


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, previous = burden.register(parent)
    ref, sha = triad.upstream('guard_burden', parent, 'BURDEN')
    guard.FREEZE(common.ROOT / 'guard_burden' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == v for k, v in info.items()) and set(prior[1]) == set(runs)
          and len(runs) == len(ref['runs']) == 6 and info['image_metrics'] == burden.IMAGE,
          'Wrong per-image control')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, overlap_metrics=METRICS,
               condition=['fold', 'eligible_gt_count'], strata_sha256=br.bf.digest(strata(inputs)),
               primary='B shifted IoU .75 reserve: excess both I and M with at least two FP per image')
    return reg, tasks, inputs, domain, old, (prior, runs), (previous, {k: ref[k] for k in ('image', 'removal')})


def expected(i, m, weights, groups):
    """Randomly pair the two flags within each fold and GT count, preserving both margins."""
    _, index = np.unique(groups, axis=0, return_inverse=True)
    index = index.ravel()
    order = index.argsort(kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(index[order])) + 1]

    def grouped(x):
        return np.add.reduceat(x[:, order], starts, axis=1, dtype=np.int64)

    total, left, right = grouped(weights), grouped(weights * i), grouped(weights * m)
    support = (left > 0) & (left < total) & (right > 0) & (right < total)
    return (left * right / np.maximum(total, 1)).sum(1), (total * support).sum(1)


def literal(i, m, copies, groups):
    """Check the four cells and the expectation by cycling complete image copies."""
    blocks, out = {}, np.zeros(len(METRICS))
    for (ti, fi), (tm, fm), n, group in zip(i.tolist(), m.tolist(), copies, groups):
        for _ in range(n):
            left, right = fi >= 2, fm >= 2
            k = int(left) + 2 * int(right)
            out[k] += 1
            out[k + 4] += tm - ti
            out[k + 8] += fm - fi
            out[k + 12] += max(0, fm - 1) - max(0, fi - 1)
            blocks.setdefault(tuple(group), []).append((left, right))
    for block in blocks.values():
        a, b = zip(*block)
        size = len(block)
        out[16] += sum(a[j] and b[(j + shift) % size] for j in range(size)
                       for shift in range(size)) / size
        if len(set(a)) == len(set(b)) == 2:
            out[18] += size
    out[17] = out[3] - out[16]
    return out


def table(i, m, weights, groups, audit):
    check(i.shape == m.shape == (*weights.shape, 2) and weights.ndim == 2 and weights.shape[1] > 0
          and groups.shape == (weights.shape[1], 2) and np.all(groups[:, 0] < br.op.N_FOLDS)
          and all(x.dtype.kind in 'iu' and (x >= 0).all() for x in (i, m, weights, groups))
          and (weights.sum(1) > 0).all(), 'Invalid paired image counts')
    i, m = i.astype(np.int64, copy=False), m.astype(np.int64, copy=False)
    left, right = i[..., 1] >= 2, m[..., 1] >= 2
    null, support = expected(left, right, weights, groups)
    delta = m - i
    extra = np.maximum(0, m[..., 1] - 1) - np.maximum(0, i[..., 1] - 1)
    cell = left + 2 * right
    out = np.empty((len(weights), len(METRICS)))
    for k in range(4):
        freq = weights * (cell == k)
        out[:, k] = freq.sum(1)
        out[:, 4 + k] = (freq * delta[..., 0]).sum(1)
        out[:, 8 + k] = (freq * delta[..., 1]).sum(1)
        out[:, 12 + k] = (freq * extra).sum(1)
    out[:, 16:] = np.column_stack((null, out[:, 3] - null, support))
    check((np.abs(out[:, 17]) <= support + 1e-8).all() and (out[:, 12] == 0).all()
          and np.array_equal(out[:, :4].sum(1), weights.sum(1)), 'Broken cell totals or support')
    for j in audit:
        check(np.allclose(out[j], literal(i[j], m[j], weights[j], groups), atol=1e-8, rtol=0),
              'Literal paired replay changed')
    return out


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_grid=None):
    a, s, _ = pair[0][0]
    weights = inputs[5][br.AUDIT] if smoke else inputs[5]
    audit = range(len(weights)) if smoke else br.AUDIT
    groups = strata(inputs)
    images = {}

    def collect(key, v, u, x):
        if key[2] in ('int8', 'mixed'):
            check(key[:2] == (a, s) and (key[2], v, u) not in images, 'Duplicate stream')
            images[key[2], v, u] = x

    data, base, details, row = burden.evaluate(pair, inputs, domain, old, prior[0], smoke,
                                               inspect_counts=collect, inspect_grid=inspect_grid)
    ref = prior[1][a, s]
    check(len(images) == 8 and all(row[k] == ref[k] for k in row if not smoke or not k.endswith('_sha256')),
          'Per-image control changed')
    stats = np.empty((len(weights), 2, 2, 2, len(METRICS)))
    for v in range(2):
        for u in range(2):
            i, m = (images.pop((t, v, u)) for t in ('int8', 'mixed'))
            for b in range(2):
                stats[:, v, u, b] = table(i[:, :, b], m[:, :, b], weights, groups, audit)
    ki, km = (a, s, 'int8'), (a, s, 'mixed')
    i, m = details[ki][0], details[km][0]
    check(np.array_equal(stats[..., 1] + stats[..., 3], i[..., 1])
          and np.array_equal(stats[..., 2] + stats[..., 3], m[..., 1])
          and np.array_equal(stats[..., 12:16].sum(-1), m[..., 2] - i[..., 2])
          and np.array_equal(stats[..., 4:12].reshape(*stats.shape[:-1], 2, 4).sum(-1),
                             data[km] - data[ki]), 'Changed marginal totals')
    row.update(overlap=stats[0].tolist(), overlap_sha256=hashlib.sha256(stats.astype('<f8').tobytes()).hexdigest())
    return data, base, details, stats, row


def summarize(pairs, positives, n):
    check(set(pairs) == {(a, s) for a in 'BF' for s in ap.SEEDS} and (positives > 0).all()
          and n > 0 and len(positives) == ap.DRAWS + 1, 'Incomplete paired sample')
    denom = np.full((len(positives), len(METRICS)), float(n))
    denom[:, :4] /= 100
    denom[:, 4:8] = positives[:, None] / 100.
    denom[:, 16:] /= 100
    values = {}
    for a in 'BF':
        x = sum(pairs[a, s] for s in ap.SEEDS) / (len(ap.SEEDS) * denom[:, None, None, None, :])
        values[a] = np.concatenate((x, x[..., 1:2, :] - x[..., :1, :]), axis=3)
    values['B-F'] = values['B'] - values['F']
    return {a: {v: [[burden.interval(x[:, j, u, b]) for b in range(3)] for u in range(2)]
                for j, v in enumerate(ap.VIEWS)} for a, x in values.items()}


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'paired multiple FP on frozen image folds')
        return
    data, baseline, details, pairs, runs = {}, {}, {}, {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        sample, base, rates, values, row = evaluate(pair, inputs, domain, old, prior)
        check((row['role'], row['seed']) == (a, s), 'Model or seed changed')
        data.update(sample)
        baseline.update(base)
        details.update(rates)
        pairs[a, s] = values
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == len(details) == 18 and len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    positives, n = inputs[6], len(inputs[2])
    check(single.summarize(data, baseline, positives, n, previous[0][0]) == previous[0][1]
          and burden.summarize(details, positives, n) == previous[1], 'Changed control intervals')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, overlap=summarize(pairs, positives, n))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'OVERLAP_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 252 shared and 180 burden controls, 36 overlap panels', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('OVERLAP' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    refit_phase = triad.PLANS[transition.PLANS[reserve.PLANS[single.PLANS[burden.PLANS[PLANS[args.phase]]]]]][2]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('OVERLAP', dataset)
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
        print('FAILED', args.phase, 'OVERLAP', flush=True)
        raise


if __name__ == '__main__':
    main()
