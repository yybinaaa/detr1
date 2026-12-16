"""P13-3..5. Do two training seeds recover the same annotated defect?"""
import argparse
from collections import defaultdict
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_strata as strata
from quant.gray_report import check, read

seed, gr, guard, ap, br = strata.seed, strata.gr, strata.guard, strata.ap, strata.br
errors = br.op.errors
PLANS = {'p133': 'p130', 'p134': 'p131', 'p135': 'p132'}
PAIRS = list(combinations(ap.SEEDS, 2))
METRICS = ('both_gained', 'both_lost', 'opposite')


def layout(ids, cats, gt):
    """Keep each nonempty (image, category) block contiguous without assuming dense IDs."""
    keys, owners, sizes = [], [], []
    for i, iid in enumerate(ids):
        for cid in cats:
            rows = [row for row in gt[cid, iid] if not (row.get('ignore') or row.get('iscrowd'))]
            if rows:
                sizes.append(len(rows))
                for row in rows:
                    check(row['image_id'] == iid and row['category_id'] == cid, 'Wrong target owner')
                    keys.append((iid, cid, row['id']))
                    owners.append(i)
    check(keys and len({k[2] for k in keys}) == len(keys), 'Invalid annotation IDs')
    return keys, np.array(owners), np.array(sizes)


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = strata.register(parent)[:5]
    root = common.ROOT / 'guard_strata'
    path = root / f'STRATA_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    prior = {(r['role'], r['seed']): r for r in ref['runs']}
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(prior) == len(ref['runs']) == 6, 'Wrong strata report')
    keys, owners, sizes = layout(*inputs[2:5])
    check(len(keys) == info['gt'] and np.array_equal(inputs[5] @ np.bincount(owners, minlength=len(inputs[2])),
                                                      inputs[6]), 'Wrong target denominator')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), target_sha256=ap.digest(keys),
               groups=len(sizes), multi_groups=int((sizes > 1).sum()), multi_gt=int(sizes[sizes > 1].sum()),
               states=['lost', 'unchanged', 'gained'], metrics=list(METRICS), engines=['int8', 'mixed'],
               primary='B shifted IoU .75 both gained minus within-image class permutation per 100 GT')
    return reg, tasks, inputs, domain, old, prior, (keys, owners, sizes)


def detections(rows):
    images, groups = defaultdict(list), defaultdict(list)
    for d in rows:
        if d['score'] >= errors.SCORE_THRESHOLD:
            images[d['image_id']].append(d)
    for iid, records in images.items():
        for d in sorted(records, key=lambda x: -x['score'])[:errors.MAX_DETECTIONS]:
            groups[d['category_id'], iid].append(d)
    return groups


def matches(ids, cats, gt, groups, overlap, cutoffs=None):
    events, scores = {}, {}
    for i, iid in enumerate(ids):
        log = []
        for cid in cats:
            rows = groups[cid, iid]
            if cutoffs is not None:
                rows = [d for d in rows if errors.active(d['score'], cutoffs[i])]
            observed, hits = errors.classify(gt[cid, iid], rows, overlap)
            log.extend((score, kind, cid) for score, kind in observed if kind != 'ignored')
            scores.update({(iid, cid, gid): item['score'] for gid, item in hits.items()})
        events[iid] = log, {}
    check(sum(k == 'tp' for ev, _ in events.values() for _, k, _ in ev) == len(scores), 'Hit collision')
    return events, scores


def assigned(rows, inputs, index, weights, totals, folds):
    """Refit the native streams; look up each GT's matching score in its own held fold."""
    ids, cats, gt = inputs[2:5]
    labels = np.asarray(inputs[9])
    keys, owners, _ = index
    groups = [detections(r) for r in rows]
    n = len(weights)
    out = np.zeros((n, 2, 2, len(keys)), dtype=np.int8)
    audit = br.AUDIT if n == ap.DRAWS + 1 else range(n)
    for u, overlap in enumerate(br.IOUS):
        for v, group in enumerate(groups):
            events, hits = matches(ids, cats, gt, group, overlap)
            if not v:
                native = br.cut.Ranked(events)
                thresholds = np.full((n, br.op.N_FOLDS), np.inf)
                for f in range(br.op.N_FOLDS):
                    train = labels != f
                    for j, freq in enumerate(weights):
                        cut = br.refit.refit(native, freq * train)
                        if not j:
                            check(cut == folds[f][u], 'Point threshold changed')
                        if cut is not None:
                            thresholds[j, f] = cut
            scores = np.array([hits.get(key, -np.inf) for key in keys])
            check(int(np.isfinite(scores).sum()) == len(hits), 'Unknown target')
            out[:, v, u] = scores[None] >= thresholds[:, labels[owners]]
            check(np.array_equal((out[:, v, u] * weights[:, owners]).sum(1, dtype=np.int64),
                                 totals[:, v, u, 0]), 'Target hits disagree with refit')
            for j in audit:
                _, direct = matches(ids, cats, gt, group, overlap, thresholds[j, labels])
                check(set(direct) == {keys[k] for k in np.flatnonzero(out[j, v, u])},
                      'Score prefix changed matched IDs')
    return out


def joint(left, right, copies, sizes):
    """3x3 tables for exact IDs and for uniformly permuted IDs within each block."""
    check(left.shape == right.shape == copies.shape and left.ndim == 2 and (copies >= 0).all()
          and left.dtype.kind == right.dtype.kind == 'i' and np.abs(left).max() <= 1
          and np.abs(right).max() <= 1 and (sizes > 0).all() and sizes.sum() == left.shape[1],
          'Invalid state panel')
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    check(np.array_equal(copies, np.repeat(copies[:, starts], sizes, axis=1)), 'Split image copy')
    rates = copies[:, starts] / sizes
    out = np.zeros((len(left), 2, 3, 3))
    # Keep state counts in int64, including for blocks with many annotations.
    states = (-1, 0, 1)
    marginals = [[np.add.reduceat(x == k, starts, axis=1, dtype=np.int64) for k in states]
                 for x in (left, right)]
    for i, l in enumerate(states):
        for j, r in enumerate(states):
            out[:, 0, i, j] = np.sum(copies * ((left == l) & (right == r)), axis=1, dtype=np.int64)
            out[:, 1, i, j] = (rates * marginals[0][i] * marginals[1][j]).sum(1)
    for axis in (1, 2):
        check(np.allclose(out[:, 0].sum(axis), out[:, 1].sum(axis), rtol=0, atol=1e-8),
              'Permutation changed margins')
    return out


def rotations(left, right, copies, sizes):
    """Average over cyclic shifts. Each element meets every counterpart exactly once."""
    table = np.zeros((2, 3, 3))
    k = 0
    for size in sizes:
        if copies[k]:
            x, y = left[k:k + size] + 1, right[k:k + size] + 1
            for step in range(size):
                cells = np.bincount(3 * x + np.roll(y, step), minlength=9).reshape(3, 3)
                if not step:
                    table[0] += cells * copies[k]
                table[1] += cells * copies[k] / size
        k += size
    return table


def compare(left, right, weights, index):
    _, owners, sizes = index
    n = len(weights)
    tables = np.empty((n, 2, 2, 2, 3, 3))
    for v in range(2):
        for u in range(2):
            x, y = left[:, v, u], right[:, v, u]
            for start in range(0, n, 64):
                b = slice(start, start + 64)
                tables[b, v, u] = joint(x[b], y[b], weights[b][:, owners], sizes)
            for j in br.AUDIT if n == ap.DRAWS + 1 else range(n):
                literal = rotations(x[j], y[j], weights[j, owners], sizes)
                check(np.allclose(tables[j, v, u], literal, rtol=0, atol=1e-8), 'Rotation replay changed')
    return tables


def evaluate(role, tasks, inputs, domain, old, prior, index, smoke=False):
    weights, positives = inputs[5:7]
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    owners = index[1]
    images, starts = np.unique(owners, return_index=True)
    state, runs, pairs, data = {}, [], [], {}
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        if a != role:
            continue
        totals, delta, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
        counts = np.stack([totals['int8'], totals['mixed']], axis=3)
        check(engines == prior[a, s]['engines']
              and np.array_equal(counts[0], np.asarray(prior[a, s]['counts'])[:, :, :2]),
              'Parent controls changed')
        hits = {t: assigned(cache[t], inputs, index, weights, totals[t], old[a, s, t]['folds'])
                for t in ('int8', 'mixed')}
        state[s] = hits['mixed'] - hits['int8']
        check(np.array_equal(np.add.reduceat(state[s], starts, axis=-1, dtype=np.int64),
                             delta[..., images, 0]), 'Image gain mismatch')
        runs.append(dict(role=a, seed=s, engines=engines, counts=counts[0].tolist()))
        del cache, hits, delta
    for s, t in PAIRS:
        tables = compare(state[s], state[t], weights, index)
        check(np.allclose(tables.sum((-1, -2)), positives[:, None, None, None], rtol=0, atol=1e-8),
              'Target denominator changed')
        pairs.append(dict(role=role, seeds=[s, t], tables=tables[0].tolist()))
        data[role, s, t] = tables
    return data, runs, pairs


def effects(tables):
    diff = tables[..., 0, :, :] - tables[..., 1, :, :]
    return np.stack([diff[..., 2, 2], diff[..., 0, 0], diff[..., 0, 2] + diff[..., 2, 0]], axis=-1)


def summarize(data, positives):
    check(len(positives) == ap.DRAWS + 1 and (positives > 0).all(), 'Invalid resampling')
    scores = {a: sum(effects(data[a, s, t]) for s, t in PAIRS) * 100 / (len(PAIRS) * positives[:, None, None, None])
              for a in ('B', 'F')}
    scores['B-F'] = scores['B'] - scores['F']
    results = {}
    for a, values in scores.items():
        check(np.isfinite(values).all(), 'Nonfinite result')
        results[a] = {}
        for m, name in enumerate(METRICS):
            result = {}
            for v, view in enumerate(ap.VIEWS):
                series = values[:, v, :, m]
                result[view] = [dict(point=float(series[0, u]),
                                     percentile_95=np.quantile(series[1:, u], [.025, .975]).tolist())
                                for u in range(2)]
            results[a][name] = result
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, index = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'matched IDs, two views, three seed pairs')
        return
    data, runs, pairs = {}, [], []
    for role in ('B', 'F'):
        panel, controls, joint_tables = evaluate(role, tasks, inputs, domain, old, prior, index)
        data.update(panel)
        runs.extend(controls)
        pairs.extend(joint_tables)
        for s in ap.SEEDS:
            for v in ap.VIEWS:
                print('VERIFIED', phase, role, s, v, flush=True)
    check(len(data) == len(runs) == len(pairs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, pairs=pairs,
                   results=summarize(data, inputs[6]))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'IDENTITY_{phase}.json', summary, action)
    print('AUDITED', phase, '24 streams, 2000 refits, 6 pair tables, 36 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('IDENTITY' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    seed_phase = strata.PLANS[PLANS[args.phase]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('IDENTITY', dataset)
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
        print('FAILED', args.phase, 'IDENTITY', flush=True)
        raise


if __name__ == '__main__':
    main()
