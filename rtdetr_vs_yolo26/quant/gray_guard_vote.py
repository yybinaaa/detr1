"""P14-6..8. Single-engine box voting on fixed INT8 scores and candidate identities."""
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
from quant import gray_guard_crossing as crossing
from quant.gray_report import check, read

swap, geometry = crossing.swap, crossing.geometry
seed, gr, guard, ap, br = swap.seed, swap.gr, swap.guard, swap.ap, swap.br
errors = br.op.errors
PLANS = {'p146': 'p143', 'p147': 'p144', 'p148': 'p145'}
MODES = list('IWXCM')
MIN_IOU = .50
TOL = 1e-6
REPEATS = 3


def coefficients(plus, minus):
    return [plus.count(m) - minus.count(m) for m in MODES]


CONTRASTS = {f'{a}_minus_{b}': coefficients(a, b)
             for a, b in ('WI', 'XI', 'CI', 'WX', 'CW', 'MI', 'WM')}
CONTRASTS['interaction'] = coefficients('CI', 'WX')


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = crossing.register(parent)[:5]
    root = common.ROOT / 'guard_crossing'
    path = root / f'CROSS_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    prior = {(r['role'], r['seed']): r for r in ref['runs']}
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(prior) == len(ref['runs']) == 6 and info['modes'] == list('ISKLHRM'), 'Wrong controls')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), modes=MODES,
               contrasts=CONTRASTS, min_iou=MIN_IOU, min_score=errors.SCORE_THRESHOLD, tolerance=TOL,
               repeats=REPEATS, warmup_passes=1, weighting='raw score including self, one step',
               primary='B shifted IoU .75 W minus I at native I thresholds')
    return reg, tasks, inputs, domain, old, prior, ref['results']


def eligible(box, score, extent):
    return (score >= errors.SCORE_THRESHOLD and min(box[2:]) > 0
            and not geometry.outside(box, extent))


def reference(d, group, extent, mode):
    """Scalar check, with the neighborhood selected again from the original rows."""
    box = d['bbox']
    if not eligible(box, d['score'], extent):
        return box
    neighbors = [r for r in group if eligible(r['bbox'], r['score'], extent)
                 and errors.iou(box, r['bbox']) >= MIN_IOU]
    if len(neighbors) < 2:
        return box
    mass = math.fsum(r['score'] for r in neighbors)
    mean = [math.fsum(r['score'] * r['bbox'][k] for r in neighbors) / mass for k in range(4)]
    if mode == 'C':
        return mean
    if mode == 'W':
        x, y = geometry.center(box)
        w = min(mean[2], 2 * max(0., min(x, extent[0] - x)))
        h = min(mean[3], 2 * max(0., min(y, extent[1] - y)))
        return [x - w / 2, y - h / 2, w, h]
    width, height = box[2:]
    x, y = geometry.center(mean)
    return [min(max(0., x - width / 2), extent[0] - width),
            min(max(0., y - height / 2), extent[1] - height), width, height]


def vote_image(rows, extent, modes=('W', 'X', 'C'), audit=False):
    """Vote once on an image. The outputs never become inputs to another vote."""
    check(modes and set(modes) <= set('WXC') and min(extent) > 0, 'Invalid vote settings')
    check(len({row['image_id'] for row in rows}) <= 1, 'Expected one image')
    output = {m: list(rows) for m in modes}
    stats = dict(candidates=len(rows), eligible=0, supported=0,
                 changed={m: 0 for m in modes}, constrained={m: 0 for m in modes})
    for indices in swap.groups(rows).values():
        group = [rows[i] for i in indices]
        boxes = np.asarray([d['bbox'] for d in group], dtype=float)
        scores = np.asarray([d['score'] for d in group], dtype=float)
        check(np.isfinite(boxes).all() and np.isfinite(scores).all() and (scores >= 0).all()
              and (boxes[:, 2:] >= 0).all(), 'Invalid detection')
        origin, size = boxes[:, :2], boxes[:, 2:]
        mask = ((scores >= errors.SCORE_THRESHOLD) & (size > 0).all(1)
                & (origin >= -TOL).all(1) & (origin + size <= np.asarray(extent) + TOL).all(1))
        good = np.flatnonzero(mask)
        stats['eligible'] += len(good)
        if len(good) < 2:
            continue
        adjacent = swap.overlaps(boxes[good], boxes[good]) >= MIN_IOU
        np.fill_diagonal(adjacent, True)
        keep = adjacent.sum(1) > 1
        active = good[keep]
        if not len(active):
            continue
        stats['supported'] += len(active)
        weights = adjacent[keep] * scores[good]
        mean = np.einsum('ij,jk->ik', weights, boxes[good]) / weights.sum(1, keepdims=True)
        centers = origin[active] + size[active] / 2
        targets = mean[:, :2] + mean[:, 2:] / 2
        for mode in modes:
            if mode == 'W':
                limits = 2 * np.maximum(0., np.minimum(centers, extent - centers))
                dims = np.minimum(mean[:, 2:], limits)
                result = np.column_stack((centers - dims / 2, dims))
                clipped = np.abs(dims - mean[:, 2:]) > TOL
            elif mode == 'X':
                dims = size[active]
                xy = targets - dims / 2
                limited = np.minimum(np.maximum(0., xy), extent - dims)
                result = np.column_stack((limited, dims))
                clipped = np.abs(xy - limited) > TOL
            else:
                result = mean
                clipped = np.zeros_like(centers, dtype=bool)
            stats['constrained'][mode] += int(clipped.any(1).sum())
            stats['changed'][mode] += int((np.abs(result - boxes[active]) > TOL).any(1).sum())
            for j, box in zip(active, result.tolist()):
                output[mode][indices[j]] = dict(group[j], bbox=box)
            if audit:
                check((result[:, :2] >= -TOL).all() and (result[:, 2:] >= 0).all()
                      and (result[:, :2] + result[:, 2:] <= np.asarray(extent) + TOL).all(),
                      'Out-of-frame vote')
                if mode == 'W':
                    check(np.allclose(result[:, :2] + result[:, 2:] / 2, centers, atol=TOL, rtol=0),
                          'Center changed')
                if mode == 'X':
                    check(np.array_equal(result[:, 2:], size[active]), 'Size changed')
                for k in {0, len(active) - 1}:
                    expected = reference(group[active[k]], group, extent, mode)
                    check(np.allclose(result[k], expected, atol=1e-9, rtol=0), 'Scalar vote differs')
                for j in np.flatnonzero(~mask):
                    check(group[j] is output[mode][indices[j]], 'Ineligible row changed')
                for j in good[~keep]:
                    check(group[j] is output[mode][indices[j]], 'Isolated row changed')
    if audit:
        for mode in modes:
            check(len(output[mode]) == len(rows) and all(
                a is b or b == dict(a, bbox=b['bbox']) for a, b in zip(rows, output[mode])),
                'Row order, class or score changed')
    return output, stats


def timing_summary(samples, n):
    check(len(samples) == REPEATS * n and all(type(t) is int and t > 0 for t in samples),
          'Bad timing samples')
    median, p95 = np.quantile(samples, [.5, .95]) / 1e6
    return dict(samples=len(samples), median_ms=float(median), p95_ms=float(p95))


def time_width(jobs, path, binding, action):
    """Time only W. Compare outputs outside the clock, and replay saved samples in report."""
    if action == 'smoke' or (action == 'run' and not path.exists()):
        samples = []
        for rep in range(REPEATS + 1):
            for rows, extent, expected in jobs:
                start = perf_counter_ns()
                voted, _ = vote_image(rows, extent, ('W',))
                elapsed = perf_counter_ns() - start
                check(voted['W'] == expected, 'Timing output changed')
                if rep:
                    samples.append(elapsed)
        if action == 'smoke':
            return timing_summary(samples, len(jobs))
        guard.space()
        guard.FREEZE(path, dict(binding=binding, elapsed_ns=samples), 'run')
    saved = read(path)
    check(saved['binding'] == binding, 'Mismatched timing record')
    return dict(timing_summary(saved['elapsed_ns'], len(jobs)), sha256=common.sha256(path))


def proposals(rows, ids, extents):
    groups = defaultdict(list)
    for index, r in enumerate(rows):
        groups[r['image_id']].append(index)
    check(sorted(groups) == ids, 'Image order mismatch')
    output = {m: list(rows) for m in 'WXC'}
    stats = dict(candidates=0, eligible=0, supported=0, changed=dict.fromkeys('WXC', 0),
                 constrained=dict.fromkeys('WXC', 0))
    jobs = []
    for iid in ids:
        indices = groups[iid]
        check(len(indices) == errors.MAX_DETECTIONS, 'Candidate limit changed')
        source = [rows[i] for i in indices]
        local, info = vote_image(source, extents[iid], audit=True)
        jobs.append((source, extents[iid], local['W']))
        for name in ('candidates', 'eligible', 'supported'):
            stats[name] += info[name]
        for mode in output:
            for name in ('changed', 'constrained'):
                stats[name][mode] += info[name][mode]
            for i, r in zip(indices, local[mode]):
                output[mode][i] = r
    stats['predictions_sha256'] = {m: ap.digest(out) for m, out in output.items()}
    return output, stats, jobs


def evaluate(pair, inputs, domain, old, prior, phase, action):
    import unified_eval
    from pycocotools.coco import COCO

    a, s, _ = pair[0][0]
    ids, cats, gt, weights, positives = inputs[2:7]
    smoke = action == 'smoke'
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    totals, _, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
    parent = prior[a, s]
    check(engines == parent['engines'], 'Changed engines')
    annotation = common.annotation_path('val')
    extents = {r['id']: (r['width'], r['height']) for r in read(annotation)['images']}
    inputs_sha = common.sha256(common.ROOT / f'{phase}_inputs.json')
    streams, scores, reports = {}, [], []
    for v, name in enumerate(ap.VIEWS):
        source = cache['int8'][v]
        output, report, jobs = proposals(source, ids, extents)
        binding = dict(phase=phase, role=a, seed=s, view=name, inputs_sha256=inputs_sha,
                       ids_sha256=ap.digest(ids), engine_sha256=engines['int8'],
                       predictions_sha256=report['predictions_sha256']['W'])
        timing_path = common.ROOT / 'runs' / f'{phase}_{a}_{s}_{name}_W.json'
        report['timing'] = time_width(jobs, timing_path, binding, action)
        reports.append(report)
        del jobs
        points = []
        for h, mode in enumerate(MODES):
            if mode in ('I', 'M'):
                tag = 'int8' if mode == 'I' else 'mixed'
                rows = cache[tag][v]
                points.append(pair[v][-1][tag]['ap_pp'])
            else:
                rows = output[mode]
                ev = unified_eval.run_eval(COCO(str(annotation)), rows, img_ids=ids)
                points.append(float(ev.stats[0]) * 100)
                del ev
            for u, overlap in enumerate(br.IOUS):
                streams[v, u, h] = br.bf.events(rows, ids, cats, gt, overlap)
                check(sorted(streams[v, u, h]) == ids, 'Image list changed')
        check(all(0 <= x <= 100 for x in points)
              and points[::4] == parent['ap_pp'][v][::2], 'Changed control AP')
        scores.append(points)
        del output
    counts = swap.fixed_counts(streams, np.asarray(inputs[9]), weights, old[a, s, 'int8']['folds'])
    check(np.array_equal(counts[..., 0, :], totals['int8'])
          and np.array_equal(counts[0][:, :, [0, 4]], np.asarray(parent['counts'])[:, :, [0, 6]]),
          'Changed I/M counts')
    check((counts >= 0).all() and (counts[..., 0] <= positives[:, None, None, None]).all(),
          'Impossible counts')
    return counts, dict(role=a, seed=s, engines=engines, ap_pp=scores, votes=reports,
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
        print('CHECKED', phase, 'two views, INT8 voting, fixed scores and classes')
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
    guard.FREEZE(common.ROOT / f'VOTE_{phase}.json', summary, action)
    print('AUDITED', phase, '24 controls, 36 votes, 12 timings, 2000 refits, 96 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('VOTE' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    identity_phase = swap.PLANS[geometry.PLANS[crossing.PLANS[PLANS[args.phase]]]]
    seed_phase = swap.identity.strata.PLANS[swap.identity.PLANS[identity_phase]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('VOTE', dataset)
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
        print('FAILED', args.phase, 'VOTE', flush=True)
        raise


if __name__ == '__main__':
    main()
