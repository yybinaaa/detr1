"""P13-0..2. Conditional random allocation at matched annotation counts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_seed as seed
from quant.gray_report import check, read

rank, gr, guard, ap, br = seed.rank, seed.gr, seed.guard, seed.ap, seed.br
PLANS = {'p130': 'p126', 'p131': 'p127', 'p132': 'p128'}
POLICIES = [*seed.POLICIES, 'total', 'profile']
PAIRS = [(5, 8), (8, 7), (7, 4), (5, 7), (8, 4), (5, 4)]


def strata(ids, cats, gt, weights, positives):
    counts = np.asarray([[sum(not (g.get('ignore') or g.get('iscrowd')) for g in gt[c, i])
                          for c in cats] for i in ids], dtype=np.int64)
    check(len(set(cats)) == len(cats) and len(set(ids)) == len(ids)
          and np.array_equal(weights @ counts.sum(1), positives), 'Annotation denominator changed')
    keys = {}
    meta = dict(counts_sha256=ap.digest(counts.tolist()), categories=list(cats))
    for name, values in [('total', counts.sum(1)), ('profile', counts)]:
        _, labels, sizes = np.unique(values, axis=0, return_inverse=True, return_counts=True)
        keys[name] = labels.ravel()
        meta[name] = dict(groups=len(sizes), singletons=int((sizes == 1).sum()), largest=int(sizes.max()),
                          group_sha256=ap.digest(keys[name].tolist()))
    return meta, keys


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, choices, _ = seed.register(parent)
    root = common.ROOT / 'guard_seed'
    path = root / f'SEED_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(ref['runs']) == len({(r['role'], r['seed']) for r in ref['runs']}) == 6,
          'Wrong seed panel')
    groups, keys = strata(*inputs[2:7])
    reg = dict(info, phase=phase, parent=parent, parent_sha256=common.sha256(path), policies=POLICIES,
               strata=groups, primary='B shifted IoU .75 others minus profile, same-image diagnostic')
    return reg, tasks, inputs, domain, old, choices, ref, keys


def groupsum(x, order, starts):
    return np.add.reduceat(x[..., order], starts, axis=-1)


def conditional(weights, lottery, labels):
    """Permute complete copies within strata, averaging over ties and permutations."""
    numerator, denominator = lottery
    draws, n = weights.shape
    check(labels.shape == (n,) and numerator.shape == (draws, 2, n)
          and denominator.shape == (draws, 2) and (denominator > 0).all()
          and (weights >= 0).all() and (weights.sum(1) == n).all(), 'Unpaired strata')
    freq = weights.astype(np.int64)
    check((numerator >= 0).all() and (numerator <= freq[:, None] * denominator[..., None]).all()
          and np.array_equal(numerator.sum(2) * 2, n * denominator), 'Invalid quota')
    _, inverse = np.unique(labels, return_inverse=True)
    order = np.argsort(inverse)
    starts = np.r_[0, np.flatnonzero(np.diff(inverse[order])) + 1]
    size = groupsum(freq, order, starts)[:, None]
    selected = groupsum(numerator, order, starts) / denominator[..., None]
    prob = np.divide(selected, size, out=np.zeros_like(selected), where=size != 0)
    mass = prob[..., inverse] * freq[:, None]
    check(np.allclose(groupsum(mass, order, starts), selected, atol=1e-9, rtol=0)
          and np.allclose(mass.sum(2), n / 2, atol=1e-9, rtol=0), 'Stratum quota changed')
    check((freq[0] == 1).all(), 'Expected unresampled point')
    hi = np.maximum.reduceat(numerator[0][:, order], starts, axis=-1)
    lo = np.minimum.reduceat(numerator[0][:, order], starts, axis=-1)
    informative = ((hi > lo)[:, inverse]).sum(1)
    return mass, informative.tolist()


def replay(diff, weights, lottery, labels, values):
    """Check four draws without dense group reductions or the vectorized aggregation."""
    num, den = lottery
    for d in br.AUDIT if len(weights) == ap.DRAWS + 1 else range(len(weights)):
        members = {}
        for i, count in enumerate(weights[d]):
            if count:
                members.setdefault(labels[i], []).extend([i] * int(count))
        for v in range(2):
            out = np.zeros((2, 2))
            for copies in members.values():
                slots = sum(int(num[d, v, i]) for i in set(copies)) / int(den[d, v])
                gains = diff[d, v][:, copies, :].sum(1)
                out += slots * gains / len(copies)
            check(np.allclose(values[d, v], out, rtol=0, atol=1e-9), 'Expanded permutation mismatch')


def evaluate(role, tasks, inputs, domain, old, choices, ref, keys, smoke=False):
    _, _, ids, cats, gt, weights, positives, _, cuts, labels, _ = inputs
    if smoke:
        weights, choices, positives = weights[br.AUDIT], choices[br.AUDIT], positives[br.AUDIT]
    panels = {}
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        if a == role:
            check(s not in panels, 'Duplicate training seed')
            panels[s] = seed.collect(pair, inputs, domain, old, weights, smoke)
    gains = {s: panel[1] for s, panel in panels.items()}
    by_id = {iid: k for k, iid in enumerate(ids)}
    data, runs = {}, []
    for s in ap.SEEDS:
        totals, diff, cache, engines = panels[s]
        held, own, masks, details = seed.allocate(gains, s, weights, ids)
        plain, mixed = totals['int8'], totals['mixed']
        sigma, rms = (plain + seed.aggregate(diff, choices[:, :, k]) for k in range(2))
        cross = plain + seed.expected_gain(diff, held)
        bound = plain + seed.expected_gain(diff, own)
        matched, informative = [], {}
        for name in ('total', 'profile'):
            mass, informative[name] = conditional(weights, held, keys[name])
            gain = seed.aggregate(diff, mass)
            replay(diff, weights, held, keys[name], gain)
            matched.append(plain + gain)
        total, profile = matched
        random = (plain + mixed) / 2
        pieces = (cross - profile) + (profile - total) + (total - random)
        check(np.allclose(pieces, cross - random, rtol=0, atol=1e-9), 'Decomposition failed')
        out = np.stack([plain, mixed, sigma, rms, random, cross, bound, total, profile], axis=3)
        check((out[..., 0] <= positives[:, None, None, None] + 1e-9).all()
              and (out >= -1e-9).all(), 'Invalid routed counts')
        check((out[:, :, 1, 2:, 0] <= bound[:, :, 1, None, 0] + 1e-9).all(), 'Half-budget bound violated')
        prior = next(r for r in ref['runs'] if (r['role'], r['seed']) == (role, s))
        check(prior['engines'] == engines and prior['diagnostics'] == details
              and np.array_equal(out[0, :, :, :7], prior['counts']),
              'Parent policies changed')
        actual = plain[0] + seed.aggregate(diff[:1], masks[None])[0]
        check((actual[:, 1, 0] <= bound[0, :, 1, 0] + 1e-9).all(), 'Point bound violated')
        scores = []
        for v in range(2):
            rows = [row for tag in ('int8', 'mixed') for row in cache[tag][v]
                    if masks[v, by_id[row['image_id']]] == (tag == 'mixed')]
            scores.append(rank.routed_score(rows, masks[v], ids, cats, gt, labels, cuts[role, s], old,
                                            (role, s), actual[v]))
        check(np.array_equal(actual, prior['point_counts']) and scores == prior['routed_ap_pp'],
              'Deterministic assignment changed')
        data[role, s] = out
        runs.append(dict(role=role, seed=s, engines=engines, counts=out[0].tolist(),
                         informative=informative, point_counts=actual.tolist(), routed_ap_pp=scores))
    return data, runs


def summarize(data, positives, n):
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    results = {a: {} for a in ('B', 'F', 'B-F')}
    for left, right in PAIRS:
        delta = {}
        for a in ('B', 'F'):
            raw = sum(data[a, s][..., left, :] - data[a, s][..., right, :] for s in ap.SEEDS)
            delta[a] = raw / (len(ap.SEEDS) * denom[:, None, None, :])
        delta['B-F'] = delta['B'] - delta['F']
        for a, x in delta.items():
            key = POLICIES[left] + '_minus_' + POLICIES[right]
            results[a][key] = {v: [br.refit.interval(x[:, j, u]) for u in range(2)]
                               for j, v in enumerate(ap.VIEWS)}
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, choices, ref, keys = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'two matched partitions, two views, 18 upstream engines')
        return
    data, runs = {}, []
    for role in ('B', 'F'):
        panel, rows = evaluate(role, tasks, inputs, domain, old, choices, ref, keys)
        data.update(panel)
        runs.extend(rows)
        for s in ap.SEEDS:
            for v in ap.VIEWS:
                print('VERIFIED', phase, role, s, v, flush=True)
    check(len(data) == len(runs) == 6 and register(phase)[0] == reg, 'Changed ranking or inputs')
    check(seed.summarize(data, inputs[6], len(inputs[2])) == ref['results'], 'Parent intervals changed')
    guard.FREEZE(path, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs,
                   results=summarize(data, inputs[6], len(inputs[2])))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'STRATA_{phase}.json', summary, action)
    print('AUDITED', phase, '24 streams, 2000 refits, 84 prior and 72 new contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('STRATA' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    route_phase = rank.PLANS[seed.PLANS[PLANS[args.phase]]]
    refit_phase = rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('STRATA', dataset)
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
        print('FAILED', args.phase, 'STRATA', flush=True)
        raise


if __name__ == '__main__':
    main()
