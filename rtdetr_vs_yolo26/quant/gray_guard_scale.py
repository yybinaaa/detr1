"""P16-0..2. Transfer native-fold global box-size corrections to paired views."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_rerank as rerank
from quant.gray_report import check, read

misses, vote, geometry = rerank.misses, rerank.vote, rerank.geometry
identity, errors, seed, gr, guard, ap, br = (misses.identity, misses.errors, misses.seed, misses.gr,
                                            misses.guard, misses.ap, misses.br)
PLANS = {'p160': 'p156', 'p161': 'p157', 'p162': 'p158'}
MODES = ['I', 'G', 'M']
FIT_IOU = .50
CONTRASTS = {'G_minus_I': [-1, 1, 0], 'M_minus_I': [-1, 0, 1], 'G_minus_M': [0, 1, -1]}


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = rerank.register(parent)[:5]
    root = common.ROOT / 'guard_rerank'
    path = root / f'RERANK_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    prior = {(r['role'], r['seed']): r for r in ref['runs']}
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(ref['runs']) == len(prior) == 6 and info['modes'] == ['I', 'J', 'M']
          and info['ious'] == [FIT_IOU, .75], 'Wrong control report')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), modes=MODES,
               min_score=errors.SCORE_THRESHOLD, max_detections=errors.MAX_DETECTIONS,
               fit_iou=FIT_IOU, target_sha256=info['target_sha256'], contrasts=CONTRASTS,
               warmup_passes=1, repeats=vote.REPEATS, fit='native I TP geometric mean GT / prediction',
               primary='B shifted IoU .75 G minus I at native I thresholds')
    return reg, tasks, inputs, domain, old, prior, ref['results']


def fit_rows(groups, truth):
    """Retain the native matched pairs. Thresholding later preserves their greedy prefix."""
    ids, cats, gt = truth
    samples = []
    for i, iid in enumerate(ids):
        for cid in cats:
            rows = gt[cid, iid]
            _, hits = errors.classify(rows, groups[cid, iid], FIT_IOU)
            for g in rows:
                d = hits.get(g['id'])
                if d is not None:
                    ratio = np.array(g['bbox'][2:]) / d['bbox'][2:]
                    check(np.all((ratio >= .5 - 1e-9) & (ratio <= 2 + 1e-9)), 'Impossible size ratio')
                    samples.append((i, d['score'], *np.log(ratio)))
    return np.array(samples, dtype=float).reshape(-1, 4)


def fit_scale(samples, train, cut):
    """Rows of train already have the held fold masked, including all copies of held images."""
    owners = samples[:, 0].astype(int)
    valid = (train[:, owners] * (samples[:, 1] >= cut[:, None])).astype(np.int64)
    count = valid.sum(1)
    mean = (valid @ samples[:, 2:]) / np.maximum(1, count[:, None])
    return np.exp(mean), count


def literal_fit(groups, truth, train, cut):
    ids, cats, gt = truth
    logs = [[], []]
    n = 0
    for copies, iid in zip(train, ids):
        if not copies:
            continue
        for cid in cats:
            active = [d for d in groups[cid, iid] if d['score'] >= cut]
            targets = [g for g in gt[cid, iid] if not (g.get('ignore') or g.get('iscrowd'))]
            matches, _, _ = errors.match(targets, active, FIT_IOU)
            for target, det, _ in matches:
                n += int(copies)
                for k in range(2):
                    logs[k].append(int(copies) * math.log(target['bbox'][k + 2] / det['bbox'][k + 2]))
    return [math.exp(math.fsum(axis) / max(1, n)) for axis in logs], n


def refit(cache, truth, groups, weights, labels, folds, audit):
    ranked = {}
    for h, precision in enumerate(('int8', 'mixed')):
        for v, rows in enumerate(cache[precision]):
            for u, overlap in enumerate(br.IOUS):
                events = br.bf.events(rows, *truth, overlap)
                ranked[v, u, h] = br.cut.Ranked(events)
    samples = fit_rows(groups, truth)
    n = len(weights)
    cuts = np.full((n, br.op.N_FOLDS, 2), np.inf)
    scale = np.empty((n, br.op.N_FOLDS, 2))
    mass = np.empty((n, br.op.N_FOLDS), dtype=np.int64)
    controls = np.zeros((n, 2, 2, 2, 2), dtype=np.int64)
    for f in range(br.op.N_FOLDS):
        held = weights * (labels == f)
        train = weights - held
        check((held.sum(1) > 0).all() and (train.sum(1) > 0).all() and not train[:, labels == f].any(),
              'Empty or leaking fold')
        for j, freq in enumerate(train):
            for u in range(2):
                cut = br.refit.refit(ranked[0, u, 0], freq)
                if j == 0:
                    check(cut == folds[f][u], 'Native threshold changed')
                if cut is not None:
                    check(cut >= errors.SCORE_THRESHOLD, 'Invalid threshold')
                    cuts[j, f, u] = cut
                for v in range(2):
                    for h in range(2):
                        controls[j, v, u, h] += br.refit.measure(ranked[v, u, h], held[j], cut)
        for start in range(0, n, 128):
            sl = slice(start, start + 128)
            scale[sl, f], mass[sl, f] = fit_scale(samples, train[sl], cuts[sl, f, 0])
        for j in audit:
            ratio, count = literal_fit(groups, truth, train[j], cuts[j, f, 0])
            check(count == mass[j, f] and np.allclose(ratio, scale[j, f], rtol=0, atol=1e-12),
                  'Fold fit mismatch')
    check(np.isfinite(scale).all() and np.all((scale >= .5 - 1e-9) & (scale <= 2 + 1e-9)), 'Invalid scale')
    return cuts, scale, mass, controls


def adjust(box, factor, extent):
    if min(box[2:]) == 0:
        return list(box)
    center = geometry.center(box)
    size = [min(z * m, 2 * min(c, edge - c))
            for c, z, m, edge in zip(center, box[2:], factor, extent)]
    return [float(center[0] - size[0] / 2), float(center[1] - size[1] / 2), *map(float, size)]


def transform(rows, factor, extent):
    return [dict(d, bbox=adjust(d['bbox'], factor, extent)) for d in rows]


def project(box, factors, extent):
    if min(box[2:]) == 0:
        return np.tile(box, (len(factors), 1))
    center = np.asarray(geometry.center(box))
    cap = 2 * np.minimum(center, extent - center)
    size = np.minimum(factors * box[2:], cap)
    return np.column_stack((center - size / 2, size))


def overlap_matrix(boxes, targets, crowd=False):
    a = boxes[:, None, :]
    b = np.array([t['bbox'] for t in targets], dtype=float)[None, :, :]
    lo = np.maximum(a[..., :2], b[..., :2])
    hi = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    inter = np.maximum(hi - lo, 0).prod(-1)
    area = a[..., 2:].prod(-1)
    denom = area if crowd else area + b[..., 2:].prod(-1) - inter
    return np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)


def consume(boxes, active, targets, used, overlap):
    """Match a score-ordered candidate over draws. The last GT wins an exact tie."""
    if not targets or not active.any():
        return np.zeros_like(active)
    score = overlap_matrix(boxes, targets)
    score[used] = -1
    best = len(targets) - 1 - score[:, ::-1].argmax(1)
    rows = np.arange(len(boxes))
    matched = active & (score[rows, best] >= overlap)
    used[rows[matched], best[matched]] = True
    return matched


def class_counts(rows, targets, factors, cuts, extent, overlap):
    """Vectorize over resamples. Candidate order and cutoffs never depend on the new boxes."""
    normal = [g for g in targets if not (g.get('ignore') or g.get('iscrowd'))]
    ignore = [g for g in targets if g.get('ignore') and not g.get('iscrowd')]
    crowd = [g for g in targets if g.get('iscrowd')]
    used = np.zeros((len(factors), len(normal)), dtype=bool)
    skipped = np.zeros((len(factors), len(ignore)), dtype=bool)
    result = np.zeros((len(factors), 2), dtype=np.int64)
    minimum = cuts.min()
    for d in rows:
        if d['score'] < minimum:
            break
        active = d['score'] >= cuts
        if not targets:
            result[:, 1] += active
            continue
        boxes = project(d['bbox'], factors, extent)
        hit = consume(boxes, active, normal, used, overlap)
        other = active & ~hit
        other &= ~consume(boxes, other, ignore, skipped, overlap)
        if crowd and other.any():
            other &= (overlap_matrix(boxes, crowd, True) < overlap).all(1)
        result[:, 0] += hit
        result[:, 1] += other
    return result


def replay(groups, truth, labels, weights, cuts, scale, extents, u, audit):
    ids, cats, gt = truth
    result = np.zeros((len(weights), 2), dtype=np.int64)
    overlap = br.IOUS[u]
    for i, iid in enumerate(ids):
        selected = np.flatnonzero(weights[:, i])
        if not len(selected):
            continue
        f = labels[i]
        local = cuts[selected, f, u]
        factors = scale[selected, f]
        for cid in cats:
            rows = groups[cid, iid]
            if not rows or rows[0]['score'] < local.min():
                continue
            targets = gt[cid, iid]
            counts = class_counts(rows, targets, factors, local, extents[iid], overlap)
            for k in np.flatnonzero(np.isin(selected, audit)):
                active = [d for d in rows if d['score'] >= local[k]]
                moved = transform(active, factors[k], extents[iid])
                events, _ = errors.classify(targets, moved, overlap)
                direct = [sum(tag == kind for _, tag in events) for kind in ('tp', 'fp')]
                check(np.array_equal(counts[k], direct), 'Scalar replay failed')
            result[selected] += counts * weights[selected, i, None]
    return result


def point_rows(rows, ids, labels, factors, extents):
    by_id = defaultdict(list)
    for i, d in enumerate(rows):
        by_id[d['image_id']].append(i)
    check(sorted(by_id) == ids, 'Wrong image IDs')
    output, jobs = list(rows), []
    changed = constrained = degenerate = 0
    for k, iid in enumerate(ids):
        index = by_id[iid]
        check(len(index) == errors.MAX_DETECTIONS, 'Unexpected candidate count')
        source = [rows[i] for i in index]
        factor, extent = factors[labels[k]], extents[iid]
        result = transform(source, factor, extent)
        for i, d in zip(index, result):
            box, new = rows[i]['bbox'], d['bbox']
            check(d == dict(rows[i], bbox=new) and not geometry.outside(new, extent)
                  and not geometry.outside(box, extent) and min(new[2:]) >= 0, 'Invalid box or metadata')
            check(max(abs(a - b) for a, b in zip(geometry.center(box), geometry.center(new))) <= 1e-9,
                  'Changed center')
            if min(box[2:]) == 0:
                check(new == box, 'Moved zero-area box')
                degenerate += 1
            else:
                check(min(new[2:]) > 0, 'Collapsed box')
                constrained += int(any(z * m - t > 1e-6 for z, m, t in zip(box[2:], factor, new[2:])))
            changed += int(any(abs(x - y) > 1e-6 for x, y in zip(box, new)))
            output[i] = d
        jobs.append((source, factor, extent, result))
    stats = dict(candidates=len(rows), changed=changed, constrained=constrained, degenerate=degenerate,
                 predictions_sha256=ap.digest(output))
    return output, stats, jobs


def time_scale(jobs, path, binding, action):
    """Time only G. Compare outputs outside the clock, and replay saved samples in report."""
    if action == 'smoke' or (action == 'run' and not path.exists()):
        samples = []
        for rep in range(vote.REPEATS + 1):
            for rows, factor, extent, expected in jobs:
                start = perf_counter_ns()
                out = transform(rows, factor, extent)
                elapsed = perf_counter_ns() - start
                check(out == expected, 'Timing output changed')
                if rep:
                    samples.append(elapsed)
        if action == 'smoke':
            return vote.timing_summary(samples, len(jobs))
        guard.space()
        guard.FREEZE(path, dict(binding=binding, elapsed_ns=samples), 'run')
    saved = read(path)
    check(saved['binding'] == binding, 'Mismatched timing record')
    return dict(vote.timing_summary(saved['elapsed_ns'], len(jobs)), sha256=common.sha256(path))


def evaluate(pair, inputs, domain, old, prior, phase, action):
    import unified_eval
    from pycocotools.coco import COCO

    a, s, _ = pair[0][0]
    ref = prior[a, s]
    truth, labels = inputs[2:5], np.asarray(inputs[9])
    ids, weights, positives = truth[0], inputs[5], inputs[6]
    smoke = action == 'smoke'
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    audit = range(len(weights)) if smoke else br.AUDIT
    totals, _, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
    check(engines == ref['engines'], 'Wrong engine hashes')
    groups = [identity.detections(r) for r in cache['int8']]
    cuts, scale, mass, controls = refit(cache, truth, groups[0], weights, labels,
                                       old[a, s, 'int8']['folds'], audit)
    counts = np.zeros((len(weights), 2, 2, 3, 2), dtype=np.int64)
    counts[..., 0, :] = controls[..., 0, :]
    counts[..., 2, :] = controls[..., 1, :]
    check(np.array_equal(controls[..., 0, :], totals['int8'])
          and np.array_equal(controls[0], np.asarray(ref['counts'])[:, :, [0, 2]]), 'Wrong endpoints')
    annotation = common.annotation_path('val')
    extents = {r['id']: (r['width'], r['height']) for r in read(annotation)['images']}
    scores, stats = [], []
    for v, name in enumerate(ap.VIEWS):
        output, record, jobs = point_rows(cache['int8'][v], ids, labels, scale[0], extents)
        binding = dict(phase=phase, role=a, seed=s, view=name, engine_sha256=engines['int8'],
                       ids_sha256=ap.digest(ids), predictions_sha256=record['predictions_sha256'],
                       inputs_sha256=common.sha256(common.ROOT / f'{phase}_inputs.json'))
        path = common.ROOT / 'runs' / f'{phase}_{a}_{s}_{name}_G.json'
        record['timing'] = time_scale(jobs, path, binding, action)
        stats.append(record)
        del jobs
        ev = unified_eval.run_eval(COCO(str(annotation)), output, img_ids=ids)
        points = [pair[v][-1]['int8']['ap_pp'], float(ev.stats[0]) * 100, pair[v][-1]['mixed']['ap_pp']]
        del ev
        check(points[::2] == ref['ap_pp'][v][::2] and 0 <= points[1] <= 100, 'Wrong AP')
        scores.append(points)
        for u, overlap in enumerate(br.IOUS):
            counts[:, v, u, 1] = replay(groups[v], truth, labels, weights, cuts, scale, extents, u, audit)
            events = br.bf.events(output, *truth, overlap)
            raw = sum(np.asarray(rerank.swap.direct(events, weights[0] * (labels == f), cuts[0, f, u]))
                      for f in range(br.op.N_FOLDS))
            check(np.array_equal(raw, counts[0, v, u, 1]), 'Point counts mismatch')
    check((counts >= 0).all() and (counts[..., 0] <= positives[:, None, None, None]).all(), 'Impossible counts')
    return counts, dict(role=a, seed=s, engines=engines, ap_pp=scores, views=stats,
                        factors=scale[0].tolist(), matches=mass[0].tolist(), empty_fits=int((mass == 0).sum()),
                        factors_sha256=ap.digest(scale.tolist()), matches_sha256=br.bf.digest(mass),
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
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'two views, fixed INT8 cuts, native-only size correction')
        return
    data, runs = {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        data[a, s], row = evaluate(pair, inputs, domain, old, prior, phase, action)
        runs.append(row)
        for v in ap.VIEWS:
            print('VERIFIED', phase, a, s, v, flush=True)
    check(len(data) == len(runs) == 6 and register(phase)[0] == reg, 'Changed inputs')
    guard.FREEZE(path, reg, 'report')
    results = summarize(data, inputs[6], len(inputs[2]))
    for role in results:
        check(results[role]['M_minus_I'] == previous[role]['M_minus_I'], 'Prior intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'SCALE_{phase}.json', summary, action)
    print('AUDITED', phase, '24 controls, 12 corrections, 12 timings, 2000 refits, 36 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('SCALE' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    swap = rerank.swap
    boundary_phase = misses.PLANS[rerank.PLANS[PLANS[args.phase]]]
    crossing_phase = vote.PLANS[rerank.boundary.PLANS[boundary_phase]]
    identity_phase = swap.PLANS[geometry.PLANS[rerank.crossing.PLANS[crossing_phase]]]
    seed_phase = swap.identity.strata.PLANS[swap.identity.PLANS[identity_phase]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('SCALE', dataset)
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
        print('FAILED', args.phase, 'SCALE', flush=True)
        raise


if __name__ == '__main__':
    main()
