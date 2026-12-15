"""P7-3..5. Share a fixed FP budget across class thresholds fitted on native folds."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_froc as froc
from quant.gray_report import check, read

ap, op, refit, cut = froc.ap, froc.op, froc.refit, froc.cut
PLANS = {'p73': 'p70', 'p74': 'p71', 'p75': 'p72'}
AUDIT = [0, *(i + 1 for i in ap.AUDIT)]


def register(phase):
    parent = PLANS[phase]
    info, pairs, truth, weights, gt = froc.register(parent)
    root = common.ROOT / 'froc'
    inputs = root / f'{parent}_inputs.json'
    froc.FREEZE(inputs, info, 'report')
    path = root / f'FROC_{parent}.json'
    report = read(path)
    check(all(report[k] == v for k, v in info.items()) and report['inputs_sha256'] == common.sha256(inputs)
          and report['gt'] == gt and len(report['runs']) == len(pairs), 'Wrong FROC parent')
    base = info['parent']
    source = common.ROOT / 'refit'
    previous = read(source / f'REFIT_{base}.json')
    manifest = read(source / f'{base}_inputs.json')
    images, cats, ann = truth
    folds = op.partitions(sorted(images))
    labels = cut.assignments(sorted(images))[0]
    check(ap.digest(folds) == manifest['folds_sha256']
          and all(np.array(sorted(images))[labels == j].tolist() == row for j, row in enumerate(folds)),
          'Different reference folds')
    cid = sorted(cats)
    counts = np.array([[sum(not (x.get('ignore') or x.get('iscrowd')) for x in ann[c, i])
                        for c in cid] for i in sorted(images)], dtype=np.int64)
    positives = weights.astype(np.int64) @ counts
    check(positives[0].sum() == gt and np.all(positives > 0), 'Missing class or changed targets')
    reg = {k: info[k] for k in ('dataset', 'target', 'images', 'models', 'seeds', 'split', 'generator',
                               'seed', 'draws', 'draws_sha256', 'audit_indices', 'iou', 'source_reports')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), refit=base,
               refit_sha256=info['parent_sha256'], folds_sha256=manifest['folds_sha256'],
               fp_per_image=op.FP_PER_IMAGE, classes=[cats[c]['name'] for c in cid], ids=cid,
               class_gt=positives[0].tolist(), objective='max_tp_min_fp_native', order='ascending_category')
    check(len(previous['cache_sha256']) == len(pairs), 'Incomplete baseline')
    return reg, pairs, truth, weights, positives, labels, manifest, previous['cache_sha256']


def by_class(rows, classes):
    return [cut.Ranked({i: ([x for x in ev if x[2] == c], {}) for i, (ev, _) in rows.items()})
            for c in classes]


def frontier(stream, train, cap):
    """Retain nondominated (FP, TP, cutoff) options. Absent events cannot set a cutoff."""
    idx = stream.index
    end = min(len(idx), max(32, 2 * (cap + 1)))
    while True:
        mass = train[idx[:end]]
        neg = np.cumsum(mass * stream.fp[:end], dtype=np.int64)
        if not end or end == len(idx) or neg[-1] > cap:
            break
        end = min(len(idx), 2 * end)
    # Exclude the violating group even if the sampled prefix ended inside it.
    j = neg.searchsorted(cap, side='right')
    if j < end:
        end = int(stream.negative.searchsorted(stream.negative[j]))
    take = np.flatnonzero(mass[:end])
    if not len(take):
        return np.array([0]), np.array([0]), [None]
    scores = stream.scores[take]
    last = take[np.r_[scores[:-1] != scores[1:], True]]
    cost = np.r_[0, neg[last]]
    reward = np.r_[0, np.cumsum(mass[:end], dtype=np.int64)[last] - neg[last]]
    # Within the same FP count the last complete group has the most TP.
    keep = np.flatnonzero(np.r_[cost[:-1] != cost[1:], True])
    best = reward[keep]
    keep = keep[np.r_[True, best[1:] > best[:-1]]]
    return cost[keep], reward[keep], [float(stream.scores[last[i - 1]]) if i else None for i in keep]


def allocate(streams, train, minimum=None):
    """Multiple-choice knapsack. A single extra TP outweighs the entire FP allowance."""
    cap = int(train.sum()) * op.FP_PER_IMAGE
    if minimum is None:
        minimum = [0] * len(streams)
    check(len(minimum) == len(streams) and all(x >= 0 for x in minimum), 'Invalid class floors')
    choices = []
    available = cap
    for stream, required in zip(streams, minimum):
        costs, hits, thresholds = frontier(stream, train, cap)
        # Each frontier is strictly increasing in both FP and TP. Reserve the
        # cheapest feasible prefix per class before solving for extra FP.
        first = int(hits.searchsorted(required)) if required else 0
        check(first < len(hits), 'Unreachable class floor')
        available -= int(costs[first])
        choices.append((costs[first:] - costs[first], hits[first:], thresholds[first:]))
    check(available >= 0, 'Class floors exceed joint FP budget')
    budgets = np.arange(available + 1)
    values = np.zeros(available + 1, dtype=np.int64)
    history = []
    for costs, hits, thresholds in choices:
        remainder = budgets[None, :] - costs[:, None]
        scores = values[remainder.clip(min=0)] + (hits * (cap + 1) - costs)[:, None]
        scores[remainder < 0] = -1
        chosen = scores.argmax(axis=0)
        values = scores[chosen, budgets]
        history.append((costs, thresholds, chosen))
    remaining = available
    picks = []
    for costs, thresholds, chosen in reversed(history):
        j = chosen[remaining]
        remaining -= int(costs[j])
        picks.append(thresholds[j])
    return list(reversed(picks))


def compute(streams, labels, weights, reference=None):
    masks = [labels == i for i in range(op.N_FOLDS)]
    results = np.zeros((len(weights), 2, len(streams[0]), 2), dtype=np.int64)
    original = []
    for i, freq in enumerate(weights):
        for mask in masks:
            held = freq * mask
            train = freq - held
            minimum = None
            if reference is not None:
                cutoff = refit.refit(reference, train)
                minimum = [refit.measure(s, train, cutoff)[0] for s in streams[0]]
            rules = allocate(streams[0], train, minimum)
            if minimum is not None:
                fitted = [refit.measure(s, train, rule) for s, rule in zip(streams[0], rules)]
                check(all(tp >= floor for (tp, _), floor in zip(fitted, minimum))
                      and sum(fp for _, fp in fitted) <= train.sum() * op.FP_PER_IMAGE,
                      'Violated native class floor or joint FP budget')
            if i == 0:
                original.append(rules)
            for v, side in enumerate(streams):
                for c, (stream, rule) in enumerate(zip(side, rules)):
                    results[i, v, c] += refit.measure(stream, held, rule)
    return results, original


def validate_original(streams, native, labels, weights, rules, baseline):
    """Also verify per-class baseline counts and the native fit advantage on each fold."""
    result = np.zeros((2, len(streams[0]), 2), dtype=np.int64)
    for fold, thresholds in enumerate(rules):
        held = weights * (labels == fold)
        train = weights - held
        locked = refit.refit(native, train)
        global_tp, global_fp = refit.measure(native, train, locked)
        tp, fp = np.sum([refit.measure(s, train, rule) for s, rule in zip(streams[0], thresholds)], axis=0)
        check(fp <= train.sum() * op.FP_PER_IMAGE and (tp > global_tp or tp == global_tp and fp <= global_fp),
              'Native optimum is worse than the feasible global threshold')
        for v, side in enumerate(streams):
            result[v] += [refit.measure(s, held, locked) for s in side]
    check(np.array_equal(result.sum(axis=1), baseline), 'Changed baseline by class')
    return result


def digest(values):
    return hashlib.sha256(values.astype('<i8').tobytes()).hexdigest()


def cached(path, streams, labels, weights, positives, binding, action, reference=None):
    check(not path.is_symlink() and not path.parent.is_symlink(), 'Linked allocation cache')
    if not path.exists() and action == 'run':
        check(shutil.disk_usage(path.parent).free >= 16 * 2**30 + 2**20, 'Low disk space')
        counts, _ = compute(streams, labels, weights, reference)
        with path.open('xb') as f:
            np.savez_compressed(f, counts=counts, binding=binding, sha256=digest(counts))
    with np.load(path, allow_pickle=False) as saved:
        counts = saved['counts']
        check(saved['binding'].item() == binding and counts.shape == (len(weights), 2, positives.shape[1], 2)
              and counts.dtype == np.int64 and np.all(counts >= 0) and np.all(counts[:, :, :, 0] <= positives[:, None])
              and saved['sha256'].item() == digest(counts), 'Invalid allocation cache')
    audit, rules = compute(streams, labels, weights[AUDIT], reference)
    check(np.array_equal(counts[AUDIT], audit), 'Failed allocation replay')
    return counts, rules


def summarize(data, denom):
    summaries = {}
    for tag in ap.TAGS:
        means = {a: np.stack([data[a, s, tag] for s in ap.SEEDS]).mean(0) / denom[:, None, None, :]
                 for a in ap.ROLES}
        summaries[tag] = {}
        for a, values in means.items():
            summaries[tag][a] = {}
            for v, view in enumerate(ap.VIEWS):
                locked, allocated = values[:, 0, v], values[:, 1, v]
                summaries[tag][a][view] = dict(locked=refit.interval(locked), allocated=refit.interval(allocated),
                                               delta=refit.interval(allocated - locked))
        summaries[tag]['BF'] = {view: refit.interval(means['B'][:, 1, v] - means['F'][:, 1, v])
                                for v, view in enumerate(ap.VIEWS)}
    return summaries


def process(phase, action, seal):
    reg, pairs, truth, weights, positives, labels, old, hashes = register(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    froc.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(pairs), 'pairs, classes', len(reg['ids']))
        return
    data, runs = {}, []
    for key, pair in pairs.items():
        role, seed, tag = key
        a, b = pair
        rows = [op.events(job, truth, reg['target']) for job in pair]
        original = [cut.Ranked(row) for row in rows]
        streams = [by_class(row, reg['ids']) for row in rows]
        source = common.ROOT / 'refit/runs' / f'{reg["refit"]}_{role}_{seed}_{tag}.npz'
        check(common.sha256(source) == hashes[source.name], 'Baseline cache changed')
        binding = ap.digest([old, key, a[2], b[2], a[3]])
        locked = refit.cached(source, original, labels, weights, binding, 'report')[:, 0]
        path = common.ROOT / 'runs' / f'{phase}_{role}_{seed}_{tag}.npz'
        counts, rules = cached(path, streams, labels, weights, positives, ap.digest([reg, binding]), action)
        base_counts = validate_original(streams, original[0], labels, weights[0], rules, locked[0])
        data[key] = np.stack((locked, counts.sum(axis=2)), axis=1)
        runs.append(dict(role=role, seed=seed, precision=tag, engine_sha256=a[3],
                         predictions_sha256=[a[2], b[2]], cache_sha256=common.sha256(path),
                         cutoffs_sha256=ap.digest(rules), locked=base_counts.tolist(), allocated=counts[0].tolist()))
        print('VERIFIED', phase, *key, flush=True)
    check(len(data) == 30 and register(phase)[0] == reg, 'Incomplete or changed allocation inputs')
    froc.FREEZE(frozen, reg, 'report')
    denom = np.stack((positives.sum(axis=1) / 100., weights.sum(axis=1)), axis=1)
    summary = dict(reg, inputs_sha256=common.sha256(frozen), runs=runs, results=summarize(data, denom))
    froc.FREEZE(common.ROOT / f'ALLOC_{phase}.json', summary, action)
    print('AUDITED', phase, '30 engines, 2000 paired allocations, 5 folds', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('ALLOC' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = op.ap.shift.plan(op.ap.PLANS[op.PLANS[cut.PLANS[refit.PLANS[froc.PLANS[PLANS[args.phase]]]]]])[0]
    if args.action == 'plan':
        print('ALLOC', dataset)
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
        print('FAILED', args.phase, 'ALLOC', flush=True)
        raise


if __name__ == '__main__':
    main()
