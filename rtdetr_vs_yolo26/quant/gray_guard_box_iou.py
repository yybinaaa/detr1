"""P18-6..8. Pair each detection across IoU thresholds, including ignored assignments."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_overlap as overlap
from quant.gray_report import check

burden, single, triad = overlap.burden, overlap.single, overlap.triad
transition, reserve = overlap.transition, overlap.reserve
gr, guard, ap, br = triad.gr, triad.guard, triad.ap, triad.br
errors = br.op.errors
PLANS = {'p186': 'p183', 'p187': 'p184', 'p188': 'p185'}
STATES = ('tp', 'fp', 'ignored')
METRICS = [a + '_to_' + b for a in STATES for b in STATES] + [
    'tp_to_tp_changed_gt', 'tp_to_fp_gt_still_hit', 'tp_to_fp_minus_other_fp']
SETS = ['all', 'both_multiple_at_75']


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, prior, previous = overlap.register(parent)
    ref, sha = triad.upstream('guard_overlap', parent, 'OVERLAP')
    guard.FREEZE(common.ROOT / 'guard_overlap' / f'{parent}_inputs.json', info, 'report')
    runs = {(r['role'], r['seed']): r for r in ref['runs']}
    check(all(ref[k] == v for k, v in info.items()) and set(prior[1]) == set(runs)
          and len(runs) == len(ref['runs']) == 6 and info['overlap_metrics'] == overlap.METRICS
          and info['ious'] == [.5, .75] and not info['fit_per_iou'], 'Wrong overlap control')
    reg = dict(info, phase=phase, parent=parent, parent_sha256=sha, box_metrics=METRICS, box_sets=SETS,
               primary='B shifted reserve M, both multiple at .75: TP to FP minus all other strict FP per image')
    return reg, tasks, inputs, domain, old, (prior, runs), (previous, ref['overlap'])


def classify_indexed(gts, dets, threshold):
    """Keep the source index through each pass of the original stable greedy matcher."""
    indexed = [dict(d, source_index=j) for j, d in enumerate(dets)]
    regular = [g for g in gts if not (g.get('ignore') or g.get('iscrowd'))]
    skipped = [g for g in gts if g.get('ignore') and not g.get('iscrowd')]
    crowd = [g for g in gts if g.get('iscrowd')]
    hits, rest, _ = errors.match(regular, indexed, threshold)
    ignored, rest, _ = errors.match(skipped, rest, threshold)
    states = {d['source_index']: (0, g['id']) for g, d, _ in hits}
    states.update({d['source_index']: (2, None) for _, d, _ in ignored})
    for d in rest:
        skip = any(errors.crowd_overlap(d, g) >= threshold for g in crowd)
        states[d['source_index']] = (2 if skip else 1, None)
    check(len(states) == len(dets), 'Lost detection identity')
    events, targets = errors.classify(gts, dets, threshold)
    check(Counter(events) == Counter((dets[k]['score'], STATES[c]) for k, (c, _) in states.items())
          and len(targets) == len(hits) and all(targets[g['id']]['bbox'] == d['bbox'] and
          targets[g['id']]['score'] == d['score'] for g, d, _ in hits), 'Historical classification changed')
    return [states[k] for k in range(len(dets))]


def switches(gts, dets):
    """One score per transition. A replacement requires both boxes to pass the cutoff."""
    loose, strict = (classify_indexed(gts, dets, t) for t in (.5, .75))
    scores = [d['score'] for d in dets]
    kept = {g: scores[k] for k, (c, g) in enumerate(strict) if c == 0}
    for k, (a, g) in enumerate(loose):
        b, h = strict[k]
        yield 3 * a + b, scores[k]
        if (a, b) == (0, 0) and g != h:
            yield 9, scores[k]
        if (a, b) == (0, 1) and g in kept:
            yield 10, min(scores[k], kept[g])


def image_counts(groups, gt, cats, iid, cuts, audit):
    """Count transitions for each fitted prefix and audit by matching only selected boxes."""
    buckets = [[] for _ in range(11)]
    for cid in cats:
        for k, score in switches(gt[cid, iid], groups[cid, iid]):
            buckets[k].append(-score)
    x = np.zeros((*cuts.shape, len(METRICS)), dtype=np.int32)
    for k, scores in enumerate(buckets):
        if scores:
            x[..., k] = np.sort(scores).searchsorted(-cuts, side='right')
    x[..., 11] = x[..., 1] - x[..., 4] - x[..., 7]
    for j in audit:
        for b, cutoff in enumerate(cuts[j]):
            direct = np.zeros(11, dtype=np.int64)
            for cid in cats:
                dets = [d for d in groups[cid, iid] if d['score'] >= cutoff]
                a, h = (classify_indexed(gt[cid, iid], dets, t) for t in (.5, .75))
                found = {gid for state, gid in h if state == 0}
                for k, (left, right) in enumerate(a):
                    c, gid = h[k]
                    direct[left * 3 + c] += 1
                    direct[9] += left == c == 0 and right != gid
                    direct[10] += left == 0 and c == 1 and right in found
            check(np.array_equal(direct, x[j, b, :11]), 'Selected detections changed transitions')
    return x


def endpoints(x):
    cells = x[..., :9].reshape(*x.shape[:-1], 3, 3)
    return np.stack((cells[..., :2, :].sum(-1), cells[..., :, :2].sum(-2)), axis=-2)


def measure(rows, inputs, cuts, weights, totals, details, audit):
    ids, cats, gt = inputs[2:5]
    labels = inputs[9]
    check(cuts.shape == (len(weights), br.op.N_FOLDS, 2) and (cuts[..., 0] <= cuts[..., 1]).all()
          and weights.shape == (len(cuts), len(ids)) and len(labels) == len(ids), 'Bad cutoff grid')
    groups = triad.identity.detections(rows)
    x = np.empty((*weights.shape, 2, len(METRICS)), dtype=np.int32)
    for k, iid in enumerate(ids):
        x[:, k] = image_counts(groups, gt, cats, iid, cuts[:, labels[k]], audit)
    check((x[:, :, 1, :11] <= x[:, :, 0, :11]).all() and (x[..., 9] <= x[..., 0]).all()
          and (x[..., 10] <= x[..., 1]).all(), 'Inconsistent replacement or prefix')
    margins = endpoints(x)
    for u in (0, 1):
        panel = margins[..., u, :]
        rates, lost = burden.summarize_images(panel, weights)
        check(np.array_equal((weights[:, :, None, None] * panel).sum(1), totals[:, u])
              and np.array_equal(rates, details[0][:, u]) and np.array_equal(lost, details[1][:, u]),
              'Per-image FP or TP control changed')
    return x


def pool(x, weights, both):
    result = np.empty((len(weights), 2, 2, x.shape[-1]), dtype=np.int64)
    for b in range(2):
        for k, freq in enumerate((weights, weights * both[:, :, b])):
            result[:, b, k] = np.einsum('di,dij->dj', freq, x[:, :, b], dtype=np.int64)
    return result


def evaluate(pair, inputs, domain, old, prior, smoke=False, *, inspect_view=None):
    a, s, _ = pair[0][0]
    weights = inputs[5][br.AUDIT] if smoke else inputs[5]
    audit = range(len(weights)) if smoke else br.AUDIT
    grids = {}

    def collect(key, cuts):
        check(key not in grids, 'Duplicate cutoff grid')
        grids[key] = cuts

    data, base, details, pairs, row = overlap.evaluate(pair, inputs, domain, old, prior[0], smoke,
                                                       inspect_grid=collect)
    ref = prior[1][a, s]
    check(set(grids) == set(data) and all(row[k] == ref[k] for k in row
          if not smoke or not k.endswith('_sha256')), 'Overlap controls changed')
    stats = np.empty((len(weights), 2, 3, 2, 2, len(METRICS)), dtype=np.int64)
    for v, task in enumerate(pair):
        items = {}
        for t, rows in gr.predictions(task, inputs, domain):
            key = a, s, t
            control = tuple(x[:, v] for x in details[key])
            items[t] = measure(rows, inputs, grids[key], weights, data[key][:, v], control, audit)
        check(set(items) == set(triad.TAGS), 'Missing precision')
        both = np.logical_and.reduce([items[t][..., 1] + items[t][..., 4] + items[t][..., 7] >= 2
                                      for t in ('int8', 'mixed')])
        check(np.array_equal((weights[..., None] * both).sum(1), pairs[:, v, 1, :, 3]),
              'Wrong common multiple-FP set')
        for k, t in enumerate(triad.TAGS):
            stats[:, v, k] = pool(items[t], weights, both)
        delta = endpoints(stats[:, v, 2, :, 1] - stats[:, v, 1, :, 1])
        check(np.array_equal(delta[..., 1, :], pairs[:, v, 1][:, :, [7, 11]]),
              'Common strict-criterion changes disagree')
        if inspect_view is not None:
            inspect_view(v, task, grids, items, both)
    row.update(boxes=stats[0].tolist(), boxes_sha256=br.bf.digest(stats))
    return data, base, details, pairs, stats, row


def summarize(samples, n):
    check(n > 0 and set(samples) == {(a, s) for a in 'BF' for s in ap.SEEDS}, 'Incomplete box pairs')
    x = {}
    for a in 'BF':
        values = sum(samples[a, s] for s in ap.SEEDS) / (len(ap.SEEDS) * n)
        x[a] = {}
        for k, tag in enumerate(triad.TAGS):
            y = values[:, :, k]
            x[a][tag] = np.concatenate([y, y[:, :, 1:2] - y[:, :, :1]], axis=2)
        x[a]['mixed_int8'] = x[a]['mixed'] - x[a]['int8']
    x['B-F'] = {t: x['B'][t] - x['F'][t] for t in x['B']}
    return {a: {t: {v: [[burden.interval(y[:, j, b, k]) for k in range(2)] for b in range(3)]
                    for j, v in enumerate(ap.VIEWS)} for t, y in d.items()} for a, d in x.items()}


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'paired detection scores and strict multiple-FP groups')
        return
    data, baseline, details, pairs, boxes, runs = {}, {}, {}, {}, {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        sample, base, rates, values, stats, row = evaluate(pair, inputs, domain, old, prior)
        check((row['role'], row['seed']) == (a, s), 'Model or seed changed')
        data.update(sample)
        baseline.update(base)
        details.update(rates)
        pairs[a, s], boxes[a, s] = values, stats
        runs.append(row)
        for view in ap.VIEWS:
            print('VERIFIED', phase, a, s, view, flush=True)
    check(len(data) == len(details) == 18 and len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    positives, n = inputs[6], len(inputs[2])
    controls, ref = previous
    check(single.summarize(data, baseline, positives, n, controls[0][0]) == controls[0][1]
          and burden.summarize(details, positives, n) == controls[1]
          and overlap.summarize(pairs, positives, n) == ref, 'Previous confidence intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, boxes=summarize(boxes, n))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'BOXIOU_{phase}.json', summary, action)
    print('AUDITED', phase, '36 predictions, 18 engines, 2000 refits, 36 overlap controls, 144 box panels', flush=True)


def dataset_for(phase):
    parent = burden.PLANS[overlap.PLANS[PLANS[phase]]]
    refit = triad.PLANS[transition.PLANS[reserve.PLANS[single.PLANS[parent]]]][2]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit][0]][0]
    return ap.shift.plan(guard.PLANS[guard_phase][1])[0]


def cli(script, description, plans, exp, dataset_for_phase, runner):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=plans, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != (exp if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = dataset_for_phase(args.phase)
    if args.action == 'plan':
        print(exp, dataset)
        return
    if args.action != 'run' and (common.DATASET != dataset or 'DETR_SPLIT_MANIFEST' in os.environ):
        env = dict(os.environ, DETR_DATASET=dataset, CUDA_VISIBLE_DEVICES='')
        env.pop('DETR_SPLIT_MANIFEST', None)
        subprocess.run([sys.executable, '-Bu', script, *sys.argv[1:]], env=env, check=True)
        return
    check(common.DATASET == dataset and 'DETR_SPLIT_MANIFEST' not in os.environ, 'Unexpected dataset')
    try:
        runner(args.phase, args.action, args.seal)
    except Exception:
        print('FAILED', args.phase, exp, flush=True)
        raise


def main():
    cli(__file__, __doc__, PLANS, 'BOXIOU', dataset_for, process)


if __name__ == '__main__':
    main()
