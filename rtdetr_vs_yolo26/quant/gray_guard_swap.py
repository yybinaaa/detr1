"""P13-6..8. Separate matched-box geometry and confidence changes."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_identity as identity
from quant.gray_report import check, read

seed, gr, guard, ap, br = identity.seed, identity.gr, identity.guard, identity.ap, identity.br
errors = br.op.errors
PLANS = {'p136': 'p133', 'p137': 'p134', 'p138': 'p135'}
MODES = ['I', 'C', 'S', 'CS', 'M', 'M_self']
MIN_IOU = .50
CONTRASTS = {
    'C_minus_S': [0, 1, -1, 0, 0, 0],
    'C_minus_I': [-1, 1, 0, 0, 0, 0],
    'S_minus_I': [-1, 0, 1, 0, 0, 0],
    'CS_minus_I': [-1, 0, 0, 1, 0, 0],
    'M_minus_I': [-1, 0, 0, 0, 1, 0],
    'M_minus_CS': [0, 0, 0, -1, 1, 0],
    'interaction': [1, -1, -1, 1, 0, 0],
    'M_self_minus_M': [0, 0, 0, 0, -1, 1],
}


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = identity.register(parent)[:5]
    root = common.ROOT / 'guard_identity'
    path = root / f'IDENTITY_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    prior = {(r['role'], r['seed']): r for r in ref['runs']}
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(prior) == len(ref['runs']) == 6, 'Wrong identity report')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path),
               modes=MODES, min_pair_iou=MIN_IOU, ties='first in raw list', contrasts=CONTRASTS,
               primary='B shifted IoU .75 C minus S at native I thresholds')
    return reg, tasks, inputs, domain, old, prior


def groups(rows):
    blocks = defaultdict(list)
    for i, r in enumerate(rows):
        blocks[r['image_id'], r['category_id']].append(i)
    return blocks


def overlaps(a, b):
    a, b = np.asarray(a, dtype=float)[:, None], np.asarray(b, dtype=float)[None]
    check(np.isfinite(a).all() and np.isfinite(b).all()
          and (a[..., 2:] >= 0).all() and (b[..., 2:] >= 0).all(), 'Invalid box')
    hi = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    lo = np.maximum(a[..., :2], b[..., :2])
    area = np.maximum(hi - lo, 0).prod(axis=-1)
    union = a[..., 2:].prod(axis=-1) + b[..., 2:].prod(axis=-1) - area
    return np.divide(area, union, out=np.zeros_like(area), where=union > 0)


def reciprocal(source, donor):
    """First index wins ties on either side. Never consult scores or annotations."""
    right = groups(donor)
    pairs = {}
    for key, left in groups(source).items():
        if key not in right:
            continue
        other = right[key]
        a = [source[i]['bbox'] for i in left]
        b = [donor[j]['bbox'] for j in other]
        ious = overlaps(a, b)
        forward, reverse = ious.argmax(1), ious.argmax(0)
        valid = np.flatnonzero((reverse[forward] == np.arange(len(a)))
                               & (ious[np.arange(len(a)), forward] >= MIN_IOU))
        for i in valid:
            pairs[left[i]] = other[forward[i]]
        for i in {0, len(a) - 1, *valid[:1]}:
            j = forward[i]
            check(j == max(range(len(b)), key=lambda k: errors.iou(a[i], b[k]))
                  and reverse[j] == max(range(len(a)), key=lambda k: errors.iou(a[k], b[j]))
                  and abs(errors.iou(a[i], b[j]) - ious[i, j]) < 1e-12, 'Pair alignment changed')
    check(len(pairs) == len(set(pairs.values())), 'Repeated donor')
    return pairs


def synthesize(source, donor, pairs, mode):
    check(mode in ('C', 'S', 'CS'), 'Unknown substitution')
    result = []
    for i, original in enumerate(source):
        row = original.copy()
        if i in pairs:
            other = donor[pairs[i]]
            check(all(original[k] == other[k] for k in ('category_id', 'image_id')), 'Cross-group pair')
            if 'C' in mode:
                row['bbox'] = other['bbox']
            if 'S' in mode:
                row['score'] = other['score']
        result.append(row)
    check(len(result) == len(source) and all(
        row == dict(r, bbox=(donor[pairs[i]] if mode != 'S' and i in pairs else r)['bbox'],
                    score=(donor[pairs[i]] if mode != 'C' and i in pairs else r)['score'])
        for i, (r, row) in enumerate(zip(source, result))), 'Unexpected candidate change')
    return result


def streams_for_view(source, donor, truth, controls):
    import unified_eval
    from pycocotools.coco import COCO

    ids, cats, gt = truth
    pairs = reciprocal(source, donor)
    match = dict(source=len(source), donor=len(donor), matched=len(pairs),
                 images=len({source[i]['image_id'] for i in pairs}),
                 indices_sha256=ap.digest(sorted(pairs.items())), predictions_sha256={})
    events, scores = {}, []
    for h, mode in enumerate(MODES[:-1]):
        if mode in ('I', 'M'):
            tag = 'int8' if mode == 'I' else 'mixed'
            rows = source if mode == 'I' else donor
            scores.append(controls[tag]['ap_pp'])
        else:
            rows = synthesize(source, donor, pairs, mode)
            match['predictions_sha256'][mode] = ap.digest(rows)
            ev = unified_eval.run_eval(COCO(str(common.annotation_path('val'))), rows, img_ids=ids)
            scores.append(float(ev.stats[0]) * 100)
            del ev
        for u, overlap in enumerate(br.IOUS):
            events[u, h] = br.bf.events(rows, ids, cats, gt, overlap)
            check(sorted(events[u, h]) == ids, 'Image list changed')
    check(all(0 <= x <= 100 for x in scores), 'Invalid AP')
    return events, scores, match


def direct(events, held, cutoff):
    values = [0, 0]
    for i, iid in enumerate(sorted(events)):
        if held[i]:
            for score, kind, _ in events[iid][0]:
                if errors.active(score, cutoff):
                    values[int(kind == 'fp')] += int(held[i])
    return tuple(values)


def fixed_counts(streams, labels, weights, folds):
    """Use one native INT8 fit for all views and all five candidate lists."""
    ranked = {key: br.cut.Ranked(rows) for key, rows in streams.items()}
    out = np.zeros((len(weights), 2, 2, 5, 2), dtype=np.int64)
    audit = br.AUDIT if len(weights) == ap.DRAWS + 1 else range(len(weights))
    for f in range(br.op.N_FOLDS):
        mask = labels == f
        for j, freq in enumerate(weights):
            held = freq * mask
            train = freq - held
            check(held.any() and train.any(), 'Empty fold')
            for u in range(2):
                cutoff = br.refit.refit(ranked[0, u, 0], train)
                if not j:
                    check(cutoff == folds[f][u], 'Native cut changed')
                for v in range(2):
                    for h in range(5):
                        measurement = br.refit.measure(ranked[v, u, h], held, cutoff)
                        if j in audit:
                            check(measurement == direct(streams[v, u, h], held, cutoff),
                                  'Held counts differ from direct thresholding')
                        out[j, v, u, h] += measurement
    return out


def evaluate(pair, inputs, domain, old, prior, smoke=False):
    a, s, _ = pair[0][0]
    weights, positives = inputs[5:7]
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    totals, _, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
    controls = np.stack([totals['int8'], totals['mixed']], axis=3)
    check(engines == prior[a, s]['engines'] and np.array_equal(controls[0], prior[a, s]['counts']),
          'Parent controls changed')
    streams, scores, matches = {}, [], []
    for v in range(2):
        rows, points, match = streams_for_view(cache['int8'][v], cache['mixed'][v],
                                              inputs[2:5], pair[v][-1])
        streams.update({(v, u, h): x for (u, h), x in rows.items()})
        scores.append(points)
        matches.append(match)
    del cache
    counts = fixed_counts(streams, np.asarray(inputs[9]), weights, old[a, s, 'int8']['folds'])
    check(np.array_equal(counts[..., 0, :], totals['int8']), 'INT8 refits changed')
    counts = np.concatenate((counts, totals['mixed'][..., None, :]), axis=3)
    check((counts >= 0).all() and (counts[..., 0] <= positives[:, None, None, None]).all(),
          'Impossible event count')
    return counts, dict(role=a, seed=s, engines=engines, matches=matches, ap_pp=scores,
                        counts=counts[0].tolist(), counts_sha256=br.bf.digest(counts))


def summarize(data, positives, n):
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    results = {a: {} for a in ('B', 'F', 'B-F')}
    for key, coef in CONTRASTS.items():
        delta = {}
        for a in ('B', 'F'):
            raw = sum(np.einsum('...ht,h->...t', data[a, s], coef) for s in ap.SEEDS)
            delta[a] = raw / (len(ap.SEEDS) * denom[:, None, None, :])
        delta['B-F'] = delta['B'] - delta['F']
        for a, x in delta.items():
            results[a][key] = {v: [br.refit.interval(x[:, j, u]) for u in range(2)]
                               for j, v in enumerate(ap.VIEWS)}
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'two views, six engines per precision, reciprocal pairing')
        return
    data, runs = {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        data[a, s], row = evaluate(pair, inputs, domain, old, prior)
        runs.append(row)
        for v in ap.VIEWS:
            print('VERIFIED', phase, a, s, v, flush=True)
    check(len(data) == len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs,
                   results=summarize(data, inputs[6], len(inputs[2])))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'SWAP_{phase}.json', summary, action)
    print('AUDITED', phase, '24 controls, 36 hybrids, 2000 refits, 96 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('SWAP' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    seed_phase = identity.strata.PLANS[identity.PLANS[PLANS[args.phase]]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('SWAP', dataset)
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
        print('FAILED', args.phase, 'SWAP', flush=True)
        raise


if __name__ == '__main__':
    main()
