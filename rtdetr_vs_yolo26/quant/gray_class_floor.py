"""P7-6..8. Fit per-class thresholds with a native training TP floor for every class."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_class_budget as allocation
from quant.gray_report import check, read

ap, op, refit, cut = allocation.ap, allocation.op, allocation.refit, allocation.cut
froc = allocation.froc
PLANS = {'p76': 'p73', 'p77': 'p74', 'p78': 'p75'}


def register(phase):
    parent = PLANS[phase]
    prev, pairs, truth, weights, positives, labels, old, hashes = allocation.register(parent)
    root = common.ROOT / 'allocation'
    inputs = root / f'{parent}_inputs.json'
    froc.FREEZE(inputs, prev, 'report')
    path = root / f'ALLOC_{parent}.json'
    source = read(path)
    check(all(source[k] == v for k, v in prev.items()) and source['inputs_sha256'] == common.sha256(inputs),
          'Wrong allocation parent')
    entries = {(e['role'], e['seed'], e['precision']): e for e in source['runs']}
    check(len(source['runs']) == 30 and set(entries) == set(pairs), 'Incomplete allocation parent')
    for key, (a, b) in pairs.items():
        entry = entries[key]
        check(entry['engine_sha256'] == a[3] == b[3] and entry['predictions_sha256'] == [a[2], b[2]],
              'Unbound prediction pair')
    reg = dict(prev, phase=phase, parent=parent, parent_sha256=common.sha256(path),
               floor='native_locked_tp_by_class', froc=prev['parent'], froc_sha256=prev['parent_sha256'])
    return reg, pairs, truth, weights, positives, labels, old, hashes, prev, entries


def summarize(data, denom):
    """Each draw has policy, view and (recall, FP/image) axes."""
    results = {}
    for tag in ap.TAGS:
        means = {a: np.stack([data[a, s, tag] for s in ap.SEEDS]).mean(0) / denom[:, None, None, :]
                 for a in ap.ROLES}
        summaries = {}
        for a, values in means.items():
            summaries[a] = {}
            for v, view in enumerate(ap.VIEWS):
                locked, allocated, floor = (values[:, j, v] for j in range(3))
                summaries[a][view] = dict(floor=refit.interval(floor),
                                          vs_locked=refit.interval(floor - locked),
                                          vs_allocated=refit.interval(floor - allocated))
        summaries['BF'] = {view: refit.interval(means['B'][:, 2, v] - means['F'][:, 2, v])
                           for v, view in enumerate(ap.VIEWS)}
        results[tag] = summaries
    return results


def class_intervals(deltas, positives, images):
    """B INT8 shifted, restricted minus unrestricted. Recall uses each draw's class size."""
    mean = np.stack(deltas).mean(0)
    return [refit.interval(mean[:, j] / np.stack((positives[:, j] / 100., np.full(len(positives), images)), axis=1))
            for j in range(positives.shape[1])]


def process(phase, action, seal):
    reg, pairs, truth, weights, positives, labels, old, hashes, prev, entries = register(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    froc.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(pairs), 'pairs, classes', len(reg['ids']))
        return
    data, runs, primary = {}, [], []
    for key, (a, b) in pairs.items():
        role, seed, tag = key
        rows = [op.events(job, truth, reg['target']) for job in (a, b)]
        original = [cut.Ranked(row) for row in rows]
        streams = [allocation.by_class(row, reg['ids']) for row in rows]
        suffix = f'{role}_{seed}_{tag}.npz'
        source = common.ROOT / 'refit/runs' / f'{reg["refit"]}_{suffix}'
        check(common.sha256(source) == hashes[source.name], 'Baseline cache changed')
        binding = ap.digest([old, key, a[2], b[2], a[3]])
        locked = refit.cached(source, original, labels, weights, binding, 'report')[:, 0]
        prior = common.ROOT / 'allocation/runs' / f'{reg["parent"]}_{suffix}'
        entry = entries[key]
        check(common.sha256(prior) == entry['cache_sha256'], 'Allocation cache changed')
        allocated, rules = allocation.cached(prior, streams, labels, weights, positives,
                                             ap.digest([prev, binding]), 'report')
        check(allocated[0].tolist() == entry['allocated'] and ap.digest(rules) == entry['cutoffs_sha256'],
              'Allocation replay differs from published counts')
        path = common.ROOT / 'runs' / f'{phase}_{suffix}'
        floor, rules = allocation.cached(path, streams, labels, weights, positives, ap.digest([reg, binding]),
                                         action, reference=original[0])
        base = allocation.validate_original(streams, original[0], labels, weights[0], rules, locked[0])
        check(base.tolist() == entry['locked'], 'Locked class counts changed')
        data[key] = np.stack((locked, allocated.sum(axis=2), floor.sum(axis=2)), axis=1)
        if role == 'B' and tag == 'int8':
            v = ap.VIEWS.index('shifted')
            primary.append(floor[:, v] - allocated[:, v])
        runs.append(dict(role=role, seed=seed, precision=tag, engine_sha256=a[3],
                         predictions_sha256=[a[2], b[2]], cache_sha256=common.sha256(path),
                         cutoffs_sha256=ap.digest(rules), floor=floor[0].tolist()))
        print('VERIFIED', phase, *key, flush=True)
    check(len(data) == 30 and len(primary) == 3 and register(phase)[0] == reg, 'Incomplete or changed inputs')
    froc.FREEZE(frozen, reg, 'report')
    denom = np.stack((positives.sum(axis=1) / 100., weights.sum(axis=1)), axis=1)
    summary = dict(reg, inputs_sha256=common.sha256(frozen), runs=runs, results=summarize(data, denom),
                   shifted_b_int8_by_class=class_intervals(primary, positives, reg['images']))
    froc.FREEZE(common.ROOT / f'FLOOR_{phase}.json', summary, action)
    print('AUDITED', phase, '30 engines, 2000 paired refits, 3 policies', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('FLOOR' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    parent = allocation.PLANS[PLANS[args.phase]]
    point = cut.PLANS[refit.PLANS[froc.PLANS[parent]]]
    dataset = ap.shift.plan(ap.PLANS[op.PLANS[point]])[0]
    if args.action == 'plan':
        print('FLOOR', dataset)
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
        print('FAILED', args.phase, 'FLOOR', flush=True)
        raise


if __name__ == '__main__':
    main()
