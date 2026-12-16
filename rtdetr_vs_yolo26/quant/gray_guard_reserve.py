"""P17-3..5. Can a native-only false-positive reserve protect both views?"""
import argparse
from itertools import groupby
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_transition as transition
from quant.gray_report import check, read

triad = transition.triad
gr, guard, ap, br = triad.gr, triad.guard, triad.ap, triad.br
PLANS = {'p173': 'p170', 'p174': 'p171', 'p175': 'p172'}
POLICIES = ['original', 'reserve']
MULTIPLIER = 2


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, _, _, previous = transition.register(parent)
    ref, sha = triad.upstream('guard_transition', parent, 'TRANSITION')
    guard.FREEZE(common.ROOT / 'guard_transition' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == v for k, v in info.items()) and len(runs) == len(ref['runs']) == 6
          and info['fp_budget_per_image'] == 1 and info['precisions'] == triad.TAGS
          and info['ious'] == [.5, .75] and info['split'] == 'val', 'Mismatched upstream controls')
    reg = {k: v for k, v in info.items() if k not in ('metrics', 'axes', 'cells', 'primary', 'phase',
                                                         'parent', 'parent_sha256')}
    reg.update(phase=phase, parent=parent, parent_sha256=sha, policies=POLICIES, multiplier=MULTIPLIER,
               fit_view='native', fit_per_precision=True, fit_per_iou=True,
               primary='B IoU .75 reserve: max M FP/image both views <= 1 and min shifted M-I recall > 0')
    return reg, tasks, inputs, domain, old, runs, previous


class Reserve:
    """A repeated image contributes repeated squares, never a squared multiplicity."""
    def __init__(self, ranked):
        self.ranked = ranked
        seen = np.zeros(int(ranked.index.max(initial=-1)) + 1, dtype=np.int64)
        self.increments = np.empty(len(ranked.false_images), dtype=np.int64)
        for k, image in enumerate(ranked.false_images):
            seen[image] += 1
            self.increments[k] = 2 * seen[image] - 1

    def cutoff(self, train):
        r = self.ranked
        n = int(train.sum())
        weights = train[r.false_images].astype(np.int64, copy=False)
        total = np.cumsum(weights)
        # Beyond the first ordinary budget violation no prefix can be feasible.
        stop = min(len(total), total.searchsorted(n, side='right') + 1)
        left = n - total[:stop]
        squares = np.cumsum(weights[:stop] * self.increments[:stop])
        failed = np.flatnonzero((left < 0) | (left * left < MULTIPLIER**2 * squares))
        end = (r.negative.searchsorted(-r.false_scores[failed[0]], side='left')
               if failed.size else len(r.index))
        while end and not train[r.index[end - 1]]:
            end -= 1
        return float(r.scores[end - 1]) if end else None


def literal(images):
    """Group tied scores on explicit image copies. Count FP directly per copy."""
    rows = ((score, k, kind) for k, events in enumerate(images) for score, kind, _ in events)
    counts = [0] * len(images)
    cutoff = None
    for score, group in groupby(sorted(rows, reverse=True), key=lambda x: x[0]):
        for _, k, kind in group:
            counts[k] += int(kind == 'fp')
        left = len(images) - sum(counts)
        if left < 0 or left**2 < MULTIPLIER**2 * sum(c*c for c in counts):
            break
        cutoff = score
    return cutoff


def fit(streams, labels, weights, audit):
    ids = sorted(streams[0, 0])
    check(len(ids) == len(labels) and all(sorted(rows) == ids for rows in streams.values())
          and weights.shape[1] == len(ids) and weights.dtype.kind in 'iu' and (weights >= 0).all(),
          'Unpaired or invalid inputs')
    ordered = {key: br.cut.Ranked(rows) for key, rows in streams.items()}
    rules = [Reserve(ordered[0, u]) for u in range(2)]
    values = np.zeros((len(weights), 2, 2, 2), dtype=np.int64)
    thresholds = []
    for fold in range(br.op.N_FOLDS):
        mask = labels == fold
        cuts = []
        for j, freq in enumerate(weights):
            held = freq * mask
            train = freq - held
            check(held.any() and train.any(), 'Empty fold')
            for u, rule in enumerate(rules):
                cutoff = rule.cutoff(train)
                if j == 0:
                    cuts.append(cutoff)
                if j in audit:
                    copies = [streams[0, u][i][0] for i, n in zip(ids, train) for _ in range(n)]
                    check(cutoff == literal(copies), 'Different native reserve cutoff')
                for v in range(2):
                    counts = br.refit.measure(ordered[v, u], held, cutoff)
                    if j in audit:
                        direct = [0, 0]
                        for i, n in zip(ids, held):
                            for _ in range(n):
                                for score, kind, _ in streams[v, u][i][0]:
                                    if br.op.errors.active(score, cutoff):
                                        direct[int(kind == 'fp')] += 1
                        check(tuple(direct) == counts, 'Different held counts')
                    values[j, v, u] += counts
        thresholds.append(cuts)
    return values, thresholds


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_streams=None):
    """Allow a paired audit to reuse validated events before the next precision loads."""
    a, s, _ = pair[0][0]
    ref = prior[a, s]
    weights, labels = inputs[5], np.asarray(inputs[9])
    if smoke:
        weights = weights[br.AUDIT]
    audit = list(range(len(weights))) if smoke else br.AUDIT
    data, thresholds = {}, {}
    for tag, streams, locked in gr.precision_streams(pair, inputs, domain):
        key = a, s, tag
        hist = old[key]
        engine = pair[0][4]['engine_sha256'] if tag == 'mixed' else pair[0][-1][tag]['engine_sha256']
        check(engine == hist['engine_sha256'] == ref['engines'][tag] and key not in data
              and all(pair[v][-1][tag]['ap_pp'] == ref['ap_pp'][v][triad.TAGS.index(tag)]
                      for v in range(2)), 'Engine or AP changed')
        base, cuts = gr.fit(streams, labels, weights)
        direct, folds = gr.replay(streams, labels, weights[audit])
        history = np.stack((locked[br.AUDIT] if smoke else locked, base), axis=3)
        check(cuts == folds == hist['folds'] and np.array_equal(base[audit], direct)
              and np.array_equal(history[0], hist['counts'])
              and (smoke or br.bf.digest(history) == hist['counts_sha256']), 'Original fit changed')
        trial, thresholds[tag] = fit(streams, labels, weights, set(audit))
        check((trial <= base).all() and (trial >= 0).all(), 'Reserve expanded a prediction prefix')
        data[key] = np.stack((base, trial), axis=3)
        if inspect_streams is not None:
            inspect_streams(key, streams)
    panel = np.stack([data[a, s, t] for t in triad.TAGS], axis=3)
    check(np.array_equal(panel[0, ..., 0, :], ref['counts'])
          and (smoke or br.bf.digest(panel[..., 0, :]) == ref['counts_sha256']), 'Transition counts changed')
    out = {k: ref[k] for k in ('role', 'seed', 'engines', 'ap_pp')}
    out.update(counts=panel[0].tolist(), counts_sha256=br.bf.digest(panel), reserve_folds=thresholds)
    return data, out


def extremes(panel, positives, n):
    """Take maxima and minima inside each draw before computing percentiles."""
    high = panel[..., 1].max(axis=(1, 2)) / n
    delta = panel[..., 2, :, 0] - panel[..., 1, :, 0]
    low = delta.min(axis=1) * 100. / positives[:, None, None, None]
    return {**{t + '_max_fp': high[:, :, k] for k, t in enumerate(triad.TAGS)},
            **{v + '_min_gain': low[:, j] for j, v in enumerate(ap.VIEWS)}}


def summarize(data, positives, n):
    results = gr.summarize(data, positives, n)
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    costs, limits, diffs = {}, {}, {}
    for a in ('B', 'F'):
        panel = np.stack([np.stack([data[a, s, t] for t in triad.TAGS], axis=3) for s in ap.SEEDS], axis=1)
        diffs[a] = (panel[..., 1, :] - panel[..., 0, :]).mean(1) / denom[:, None, None, None, :]
        limits[a] = {name: [[triad.interval(x[:, u, b]) for b in range(2)] for u in range(2)]
                     for name, x in extremes(panel, positives, n).items()}
    diffs['B-F'] = diffs['B'] - diffs['F']
    for a, x in diffs.items():
        costs[a] = {t: {v: [br.refit.interval(x[:, j, u, k]) for u in range(2)]
                        for j, v in enumerate(ap.VIEWS)} for k, t in enumerate(triad.TAGS)}
    return results, costs, limits


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'native FP reserve, paired seeds and views')
        return
    data, runs = {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        samples, row = evaluate(pair, inputs, domain, old, prior)
        data.update(samples)
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == 18 and len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    results, costs, limits = summarize(data, inputs[6], len(inputs[2]))
    for a in results:
        for k in triad.PAIRS:
            for v in ap.VIEWS:
                check([x[0] for x in results[a][k][v]] == previous[a][k][v], 'Control intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results, costs=costs, limits=limits)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'RESERVE_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 36 controls, 72 contrasts, 36 costs, 40 limits', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('RESERVE' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    refit_phase = triad.PLANS[transition.PLANS[PLANS[args.phase]]][2]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('RESERVE', dataset)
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
        print('FAILED', args.phase, 'RESERVE', flush=True)
        raise


if __name__ == '__main__':
    main()
