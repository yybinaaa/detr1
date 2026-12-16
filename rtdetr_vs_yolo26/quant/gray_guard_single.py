"""P17-6..8. Score both IoUs at the same native IoU .75 cutoff per engine and fold."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_reserve as reserve
from quant.gray_report import check, read

triad, transition = reserve.triad, reserve.transition
gr, guard, ap, br = triad.gr, triad.guard, triad.ap, triad.br
PLANS = {'p176': 'p173', 'p177': 'p174', 'p178': 'p175'}


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, _ = reserve.register(parent)
    ref, sha = triad.upstream('guard_reserve', parent, 'RESERVE')
    guard.FREEZE(common.ROOT / 'guard_reserve' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == v for k, v in info.items()) and len(runs) == len(ref['runs']) == 6
          and set(prior) == set(runs) and info['fit_per_iou'] and info['fit_view'] == 'native'
          and info['ious'] == [.5, .75] and info['multiplier'] == 2, 'Wrong reserve protocol')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, fit_per_iou=False, fit_iou=.75,
               primary='B reserve: maximum M FP/image <= 1 and minimum shifted M-I recall > 0 over both IoUs')
    previous = tuple(ref[k] for k in ('results', 'costs', 'limits'))
    return reg, tasks, inputs, domain, old, (prior, runs), previous


def replay_with_cutoffs(streams, labels, weights, audit):
    """A single cutoff selects the score prefix before either IoU is evaluated."""
    ids = sorted(streams[0, 1])
    check(len(ids) == len(labels) and all(sorted(x) == ids for x in streams.values())
          and weights.shape[1] == len(ids) and weights.dtype.kind in 'iu' and (weights >= 0).all(),
          'Invalid image pairing')
    ordered = {k: br.cut.Ranked(rows) for k, rows in streams.items()}
    strict = ordered[0, 1]
    reserved = reserve.Reserve(strict)
    out = np.zeros((len(weights), 2, 2, 2, 2), dtype=np.int64)
    cutoffs = np.full((len(weights), br.op.N_FOLDS, 2), np.inf)
    folds = []
    for fold in range(br.op.N_FOLDS):
        mask = labels == fold
        for j, freq in enumerate(weights):
            held = freq * mask
            train = freq - held
            check(held.any() and train.any(), 'Empty fold')
            cuts = [br.refit.refit(strict, train), reserved.cutoff(train)]
            if not j:
                folds.append(cuts)
            if j in audit:
                copies = [streams[0, 1][i][0] for i, n in zip(ids, train) for _ in range(n)]
                scores = [(score, kind) for row in copies for score, kind, _ in row]
                check(cuts == [br.op.errors.budget_threshold(scores, len(copies)), reserve.literal(copies)],
                      'Literal strict thresholds changed')
            for b, cutoff in enumerate(cuts):
                if cutoff is not None:
                    cutoffs[j, fold, b] = cutoff
                for (v, u), ranked in ordered.items():
                    counts = br.refit.measure(ranked, held, cutoff)
                    if j in audit:
                        direct = [0, 0]
                        for i, n in zip(ids, held):
                            for _ in range(n):
                                for score, kind, _ in streams[v, u][i][0]:
                                    if br.op.errors.active(score, cutoff):
                                        direct[int(kind == 'fp')] += 1
                        check(tuple(direct) == counts, 'Shared cutoff replay changed')
                    out[j, v, u, b] += counts
    check((out[..., 1, :] <= out[..., 0, :]).all(), 'Reserve retained extra detections')
    return out, folds, cutoffs


def replay(streams, labels, weights, audit):
    out, folds, _ = replay_with_cutoffs(streams, labels, weights, audit)
    return out, folds


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_cutoffs=None):
    a, s, _ = pair[0][0]
    ref = prior[1][a, s]
    weights = inputs[5][br.AUDIT] if smoke else inputs[5]
    audit = set(range(len(weights))) if smoke else set(br.AUDIT)
    data, thresholds = {}, {}

    def inspect(key, streams):
        tag = key[2]
        data[key], cuts, grid = replay_with_cutoffs(streams, np.asarray(inputs[9]), weights, audit)
        expected = [[p[1], q[1]] for p, q in zip(old[key]['folds'], ref['reserve_folds'][tag])]
        check(cuts == expected, 'Changed IoU .75 fold cutoffs')
        thresholds[tag] = cuts
        if inspect_cutoffs is not None:
            inspect_cutoffs(key, streams, grid, data[key])

    base, control = reserve.evaluate(pair, inputs, domain, old, prior[0], smoke, inspect_streams=inspect)
    check(all(control[k] == ref[k] for k in control if not smoke or k != 'counts_sha256')
          and set(data) == set(base) and len(data) == 3, 'Reserve control changed')
    for key in data:
        check(np.array_equal(data[key][:, :, 1], base[key][:, :, 1]), 'IoU .75 endpoints changed')
    panel = np.stack([data[a, s, t] for t in triad.TAGS], axis=3)
    out = {k: ref[k] for k in ('role', 'seed', 'engines', 'ap_pp')}
    out.update(counts=panel[0].tolist(), counts_sha256=br.bf.digest(panel), shared_folds=thresholds)
    return data, base, out


def pooled(panel, positives, n):
    """Within each draw, require the same policy to work at both IoUs."""
    extremes = reserve.extremes(panel, positives, n)
    return {k: (x.max(1) if k.endswith('_max_fp') else x.min(1)) for k, x in extremes.items()}


def summarize(data, base, positives, n, previous):
    check(reserve.summarize(base, positives, n) == previous, 'Independent threshold intervals changed')
    results, costs, limits = reserve.summarize(data, positives, n)
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    delta, joint, transfer = {}, {}, {}
    for a in ('B', 'F'):
        panel = np.stack([np.stack([data[a, s, t] for t in triad.TAGS], axis=3) for s in ap.SEEDS], axis=1)
        joint[a] = {k: [triad.interval(x[:, b]) for b in range(2)]
                    for k, x in pooled(panel, positives, n).items()}
        delta[a] = {}
        for t in triad.TAGS:
            change = sum(data[a, s, t][:, :, 0] - base[a, s, t][:, :, 0] for s in ap.SEEDS)
            delta[a][t] = change / (len(ap.SEEDS) * denom[:, None, None, :])
        delta[a]['mixed_int8'] = delta[a]['mixed'] - delta[a]['int8']
    delta['B-F'] = {k: delta['B'][k] - delta['F'][k] for k in delta['B']}
    for a, changes in delta.items():
        transfer[a] = {k: {v: [br.refit.interval(x[:, j, b]) for b in range(2)]
                           for j, v in enumerate(ap.VIEWS)} for k, x in changes.items()}
    return dict(results=results, costs=costs, limits=limits, joint=joint, transfer=transfer)


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'IoU .75 native cutoffs, both IoUs and views')
        return
    data, baseline, runs = {}, {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        samples, controls, row = evaluate(pair, inputs, domain, old, prior)
        check((row['role'], row['seed']) == (a, s), 'Mismatched model or seed')
        baseline.update(controls)
        data.update(samples)
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == 18 and len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    fields = summarize(data, baseline, inputs[6], len(inputs[2]), previous)
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, **fields)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'SINGLE_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 184 controls, 92 shared IoU .50, 48 transfers, 20 joint limits', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('SINGLE' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    refit_phase = triad.PLANS[transition.PLANS[reserve.PLANS[PLANS[args.phase]]]][2]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('SINGLE', dataset)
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
        print('FAILED', args.phase, 'SINGLE', flush=True)
        raise


if __name__ == '__main__':
    main()
