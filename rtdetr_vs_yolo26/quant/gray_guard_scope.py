"""P16-3..5. Separate the set of corrected boxes from the sizes used on that set."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_scale as scale
from quant.gray_report import check, read

rerank, geometry, misses, vote = scale.rerank, scale.geometry, scale.misses, scale.vote
swap, boundary = rerank.swap, rerank.boundary
identity, errors, seed, gr, guard, ap, br = (scale.identity, scale.errors, scale.seed, scale.gr,
                                            scale.guard, scale.ap, scale.br)
PLANS = {'p163': 'p160', 'p164': 'p161', 'p165': 'p162'}
MODES = ['I', 'G', 'Gp', 'Wb']
STEPS = [(2, 1), (3, 2), (3, 1)]
CONTRASTS = {f'{MODES[a]}_minus_{MODES[b]}': [int(i == a) - int(i == b) for i in range(4)]
             for a, b in STEPS + [(1, 0), (2, 0), (3, 0)]}
FLOW = [f'{MODES[a]}_minus_{MODES[b]}_{k}' for a, b in STEPS for k in ('gained', 'lost')]


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = scale.register(parent)[:5]
    other = misses.PLANS[rerank.PLANS[info['parent']]]
    prior, reports = [], []
    for folder, tag, p, modes in [('guard_scale', 'SCALE', parent, scale.MODES),
                                  ('guard_boundary', 'BOUND', other, boundary.MODES)]:
        root = common.ROOT / folder
        ref = read(root / f'{tag}_{p}.json')
        frozen = root / f'{p}_inputs.json'
        previous = info if p == parent else boundary.register(p)[0]
        guard.FREEZE(frozen, previous, 'report')
        rows = {(r['role'], r['seed']): r for r in ref['runs']}
        check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in previous.items())
              and len(ref['runs']) == len(rows) == 6 and ref['modes'] == modes, 'Wrong upstream report')
        prior.append(rows)
        reports.append(ref['results'])
    check(set(prior[0]) == set(prior[1]), 'Training runs differ')
    for key, r in prior[0].items():
        b = prior[1][key]
        check(r['engines'] == b['engines']
              and np.array_equal(np.asarray(r['counts'])[:, :, 0], np.asarray(b['counts'])[:, :, 0]),
              'Mismatched INT8 baselines')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices', 'target_sha256',
                                 'fit_iou', 'min_score', 'max_detections')}
    check(all(previous[k] == reg[k] for k in reg.keys() & previous.keys()), 'Upstream protocols differ')
    reg.update(phase=phase, parent=parent, boundary=other, modes=MODES, contrasts=CONTRASTS,
               parent_sha256=common.sha256(common.ROOT / 'guard_scale' / f'SCALE_{parent}.json'),
               boundary_sha256=common.sha256(common.ROOT / 'guard_boundary' / f'BOUND_{other}.json'),
               min_pair_iou=swap.MIN_IOU, boundary_tolerance=geometry.BORDER_TOL, flow_names=FLOW,
               primary='B shifted IoU .75 Wb minus Gp at native I thresholds')
    return reg, tasks, inputs, domain, old, prior, reports


def restrict(source, corrected, pairs):
    """Change only the membership of the already fitted global correction."""
    check(len(source) == len(corrected) and all(0 <= i < len(source) for i in pairs), 'Invalid scope')
    result = [corrected[i] if i in pairs else d for i, d in enumerate(source)]
    check(all(r is d or r == dict(d, bbox=r['bbox']) for r, d in zip(result, source)), 'Metadata changed')
    return result


def boxes_for_draws(d, factors, extent):
    original = np.broadcast_to(d['bbox'], (len(factors), 4))
    full = scale.project(d['bbox'], factors, extent)
    donor = np.broadcast_to(d['bounded'], original.shape)
    return original, full, full if d['paired'] else original, donor


def class_replay(rows, targets, cuts, factors, extent, overlap, audit):
    """One common score sequence, four independently consumed sets of target IDs."""
    normal = [g for g in targets if not (g.get('ignore') or g.get('iscrowd'))]
    ignored = [g for g in targets if g.get('ignore') and not g.get('iscrowd')]
    crowds = [g for g in targets if g.get('iscrowd')]
    n = len(cuts)
    used = np.zeros((4, n, len(normal)), dtype=bool)
    skipped = np.zeros((4, n, len(ignored)), dtype=bool)
    counts = np.zeros((n, 4, 2), dtype=np.int64)
    for d in rows:
        active = d['score'] >= cuts
        if not active.any():
            break
        if not targets:
            counts[:, :, 1] += active[:, None]
            continue
        for h, boxes in enumerate(boxes_for_draws(d, factors, extent)):
            hit = scale.consume(boxes, active, normal, used[h], overlap)
            other = active & ~hit
            other &= ~scale.consume(boxes, other, ignored, skipped[h], overlap)
            if crowds and other.any():
                other &= (scale.overlap_matrix(boxes, crowds, True) < overlap).all(1)
            counts[:, h, 0] += hit
            counts[:, h, 1] += other
    for j in audit:
        active = [d for d in rows if d['score'] >= cuts[j]]
        moved = scale.transform(active, factors[j], extent)
        partial = [t if d['paired'] else d for d, t in zip(active, moved)]
        bounded = [dict(d, bbox=d['bounded']) for d in active]
        for h, stream in enumerate((active, moved, partial, bounded)):
            events, hits = errors.classify(targets, stream, overlap)
            direct = [sum(tag == kind for _, tag in events) for kind in ('tp', 'fp')]
            check(np.array_equal(counts[j, h], direct)
                  and np.array_equal(used[h, j], [g['id'] in hits for g in normal]), 'Literal matches differ')
    flows = np.stack([(used[h] & ~used[k]).sum(1) for a, b in STEPS for h, k in [(a, b), (b, a)]], axis=1)
    return counts, flows


def replay(groups, truth, labels, weights, cuts, factors, extents, u, audit):
    ids, cats, gt = truth
    counts = np.zeros((len(weights), 4, 2), dtype=np.int64)
    flows = np.zeros((len(weights), len(FLOW)), dtype=np.int64)
    for i, iid in enumerate(ids):
        selected = np.flatnonzero(weights[:, i])
        if not len(selected):
            continue
        fold = labels[i]
        thresholds = cuts[selected, fold, u]
        indices = np.flatnonzero(np.isin(selected, audit))
        for cid in cats:
            rows = groups[cid, iid]
            if not rows or rows[0]['score'] < thresholds.min():
                continue
            observed, changes = class_replay(rows, gt[cid, iid], thresholds, factors[selected, fold],
                                             extents[iid], br.IOUS[u], indices)
            counts[selected] += observed * weights[selected, i, None, None]
            flows[selected] += changes * weights[selected, i, None]
    for k, (a, b) in enumerate(STEPS):
        check(np.array_equal(counts[:, a, 0] - counts[:, b, 0], flows[:, 2*k] - flows[:, 2*k+1])
              and (flows[:, 2*k] <= counts[:, a, 0]).all() and (flows[:, 2*k+1] <= counts[:, b, 0]).all(),
              'Gain/loss accounting changed')
    return counts, flows


def directions(groups, truth, labels, cuts, factors, extents):
    """Point estimates on a common anchor set. Never reassign the original target."""
    ids, cats, gt = truth
    values, keys = [], []
    for i, iid in enumerate(ids):
        f = labels[i]
        for cid in cats:
            targets = [g for g in gt[cid, iid] if not (g.get('iscrowd') or g.get('ignore'))]
            active = [d for d in groups[cid, iid] if d['score'] >= cuts[f, 1]]
            for target, d, _ in errors.match(targets, active, .50)[0]:
                if not d['paired']:
                    continue
                box = target['bbox']
                size = np.array(box[2:])
                moved = scale.adjust(d['bbox'], factors[f], extents[iid])
                delta = (np.array(geometry.center(d['bbox'])) - geometry.center(box)) / size
                logs = [np.log(b[2:] / size) for b in (d['bbox'], moved, d['bounded'])]
                values.append(np.concatenate([delta, *logs]))
                keys.append((iid, cid, target['id'], d['index']))
    x = np.asarray(values, dtype=float).reshape(-1, 8)
    check(np.isfinite(x).all() and len(set(keys)) == len(keys), 'Invalid anchor errors')
    advantage = np.abs(x[:, 4:6]) - np.abs(x[:, 6:8])
    return dict(anchors=len(x), anchors_sha256=ap.digest(keys), signed_sum=x.sum(0).tolist(),
                absolute_sum=np.abs(x).sum(0).tolist(), closer=(advantage > 1e-12).sum(0).tolist(),
                farther=(advantage < -1e-12).sum(0).tolist())


def view(source, donor, truth, labels, cuts, factors, extents, previous, ref, v):
    import unified_eval
    from pycocotools.coco import COCO

    ids = truth[0]
    pairs = swap.reciprocal(source, donor)
    prior = ref['matches'][v]
    check(ap.digest(sorted(pairs.items())) == prior['indices_sha256'] and len(pairs) == prior['matched'],
          'Pair set changed')
    raw, overflow = geometry.geometry(source, donor, pairs, 'W', extents)
    bounded, outside = boundary.project(raw, pairs, extents, 'W')
    check(overflow == len(outside) == prior['outside']['W']
          and ap.digest(bounded) == prior['predictions_sha256']['Wb'], 'Width transfer changed')
    full, stats, jobs = scale.point_rows(source, ids, labels, factors, extents)
    del jobs, raw
    check(all(previous['views'][v][k] == x for k, x in stats.items()), 'Global predictions changed')
    partial = restrict(source, full, pairs)
    groups = identity.detections([dict(d, index=i, paired=i in pairs, bounded=bounded[i]['bbox'])
                                  for i, d in enumerate(source)])
    record = dict(indices_sha256=prior['indices_sha256'], matched=len(pairs),
                  predictions_sha256=ap.digest(partial), corrected=sum(partial[i] != source[i] for i in pairs),
                  directions=directions(groups, truth, labels, cuts, factors, extents))
    scores, direct = [], np.zeros((2, 4, 2), dtype=np.int64)
    for h, rows in enumerate((source, full, partial, bounded)):
        ev = unified_eval.run_eval(COCO(str(common.annotation_path('val'))), [dict(d) for d in rows], img_ids=ids)
        scores.append(float(ev.stats[0]) * 100)
        del ev
        for u, overlap in enumerate(br.IOUS):
            events = br.bf.events(rows, *truth, overlap)
            for f in range(br.op.N_FOLDS):
                direct[u, h] += swap.direct(events, labels == f, cuts[f, u])
    check(np.allclose(scores[:2] + scores[3:], previous['ap_pp'][v][:2] + ref['ap_pp'][v][4:], atol=1e-9, rtol=0)
          and all(0 <= z <= 100 for z in scores), 'AP mismatch')
    return groups, scores, direct, record


def evaluate(pair, inputs, domain, old, prior, smoke=False):
    a, s, _ = pair[0][0]
    previous, ref = (table[a, s] for table in prior)
    truth, labels = inputs[2:5], np.asarray(inputs[9])
    weights, positives = inputs[5:7]
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    audit = range(len(weights)) if smoke else br.AUDIT
    totals, _, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
    check(engines == previous['engines'] == ref['engines'], 'Wrong engine hashes')
    native = identity.detections(cache['int8'][0])
    cuts, factors, mass, controls = scale.refit(cache, truth, native, weights, labels,
                                               old[a, s, 'int8']['folds'], audit)
    check(np.array_equal(factors[0], previous['factors']) and np.array_equal(mass[0], previous['matches'])
          and np.array_equal(controls[..., 0, :], totals['int8']), 'Fit or baseline changed')
    if not smoke:
        check(ap.digest(factors.tolist()) == previous['factors_sha256']
              and br.bf.digest(mass) == previous['matches_sha256'], 'Resampled fit changed')
    counts = np.zeros((len(weights), 2, 2, 4, 2), dtype=np.int64)
    flows = np.zeros((len(weights), 2, 2, len(FLOW)), dtype=np.int64)
    extents = {r['id']: (r['width'], r['height']) for r in read(common.annotation_path('val'))['images']}
    scores, views = [], []
    for v in range(2):
        groups, points, direct, record = view(cache['int8'][v], cache['mixed'][v], truth, labels,
                                              cuts[0], factors[0], extents, previous, ref, v)
        views.append(record)
        scores.append(points)
        for u in range(2):
            counts[:, v, u], flows[:, v, u] = replay(groups, truth, labels, weights, cuts, factors, extents,
                                                      u, audit)
        check(np.array_equal(direct, counts[0, v]), 'Point counts mismatch')
        del groups
    joint = np.concatenate((counts[..., :2, :], controls[..., 1:, :]), axis=-2)
    check(np.array_equal(joint[0], previous['counts']) and np.array_equal(counts[..., 0, :], totals['int8'])
          and np.array_equal(counts[0, :, :, 3], np.asarray(ref['counts'])[:, :, 4]), 'Wrong endpoints')
    if not smoke:
        check(br.bf.digest(joint) == previous['counts_sha256'], 'Resampled control counts changed')
    check((counts >= 0).all() and (counts[..., 0] <= positives[:, None, None, None]).all()
          and (flows >= 0).all(), 'Impossible counts')
    return (counts, flows), dict(role=a, seed=s, engines=engines, views=views, ap_pp=scores,
                                 counts=counts[0].tolist(), counts_sha256=br.bf.digest(counts),
                                 flows=flows[0].tolist(), flows_sha256=br.bf.digest(flows))


def summarize(data, positives, n):
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    results = {a: {} for a in ('B', 'F', 'B-F')}
    for key, coef in CONTRASTS.items():
        delta = {}
        for a in ('B', 'F'):
            raw = sum(np.einsum('...ht,h->...t', data[a, s][0], coef) for s in ap.SEEDS)
            delta[a] = raw / (len(ap.SEEDS) * denom[:, None, None, :])
        delta['B-F'] = delta['B'] - delta['F']
        for a, x in delta.items():
            results[a][key] = {v: [br.refit.interval(x[:, j, u]) for u in range(2)]
                               for j, v in enumerate(ap.VIEWS)}
    raw = {a: sum(data[a, s][1] for s in ap.SEEDS) / (len(ap.SEEDS) * denom[:, 0, None, None, None])
           for a in ('B', 'F')}
    raw['B-F'] = raw['B'] - raw['F']
    for a, x in raw.items():
        for k, key in enumerate(FLOW):
            y = x[..., k]
            results[a][key] = {v: [misses.interval(y[:, j, u]) for u in range(2)]
                               for j, v in enumerate(ap.VIEWS)}
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'two views, fixed INT8 cuts, paired subset and per-box widths')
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
    results = summarize(data, inputs[6], len(inputs[2]))
    for role in results:
        for name, prior_report in zip(('G_minus_I', 'Wb_minus_I'), previous):
            check(results[role][name] == prior_report[role][name], 'Upstream intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'SCOPE_{phase}.json', summary, action)
    print('AUDITED', phase, '24 controls, 36 reconstructions, 2000 refits, 72 contrasts, 72 flows', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('SCOPE' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    swap = rerank.swap
    boundary_phase = misses.PLANS[rerank.PLANS[scale.PLANS[PLANS[args.phase]]]]
    crossing_phase = vote.PLANS[rerank.boundary.PLANS[boundary_phase]]
    identity_phase = swap.PLANS[geometry.PLANS[rerank.crossing.PLANS[crossing_phase]]]
    seed_phase = swap.identity.strata.PLANS[swap.identity.PLANS[identity_phase]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('SCOPE', dataset)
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
        print('FAILED', args.phase, 'SCOPE', flush=True)
        raise


if __name__ == '__main__':
    main()
