"""P15-3..5. Decompose same-target gains and losses with a common INT8 working point."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_boundary as boundary
from quant.gray_report import check, read

vote, crossing, geometry, swap = boundary.vote, boundary.crossing, boundary.geometry, boundary.swap
identity, errors = swap.identity, swap.errors
seed, gr, guard, ap, br = swap.seed, swap.gr, swap.guard, swap.ap, swap.br
PLANS = {'p153': 'p150', 'p154': 'p151', 'p155': 'p152'}
MODES = ['I', 'M']
REASONS = ['absent', 'near', 'low', 'competition']
DIRECTIONS = ['gained', 'lost', 'net']
NEAR_IOU = .50
METRICS = {k: row for k, row in zip(REASONS, np.eye(4, dtype=int).tolist())}
METRICS.update(below=[1, 1, 0, 0], total=[1, 1, 1, 1], low_minus_below=[-1, -1, 1, 0])


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = boundary.register(parent)[:5]
    root = common.ROOT / 'guard_boundary'
    path = root / f'BOUND_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(ref['runs']) == 6 and info['modes'] == ['I', 'X', 'W', 'Xb', 'Wb'], 'Wrong boundary report')
    cross_path = common.ROOT / 'guard_crossing' / f"CROSS_{info['crossing']}.json"
    check(common.sha256(cross_path) == info['crossing_sha256'], 'Wrong control summary')
    cross = read(cross_path)
    prior = {(r['role'], r['seed']): r for r in cross['runs']}
    check(len(prior) == 6 and cross['modes'] == list('ISKLHRM'), 'Wrong control axes')
    for r in ref['runs']:
        base = prior[r['role'], r['seed']]
        check(r['engines'] == base['engines']
              and np.array_equal(np.asarray(r['counts'])[:, :, 0], np.asarray(base['counts'])[:, :, 0]),
              'Inconsistent INT8 controls')
    keys, owners, _ = identity.layout(*inputs[2:5])
    check(len(keys) == info['gt'] and np.array_equal(
        inputs[5] @ np.bincount(owners, minlength=info['images']), inputs[6]), 'GT denominator changed')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path),
               crossing=info['crossing'], crossing_sha256=info['crossing_sha256'],
               modes=MODES, min_score=errors.SCORE_THRESHOLD, max_detections=errors.MAX_DETECTIONS,
               near_iou=NEAR_IOU, target_sha256=ap.digest(keys), reasons=REASONS, metrics=METRICS,
               directions=DIRECTIONS, primary='B shifted IoU .75 net low minus net below per 100 GT')
    return reg, tasks, inputs, domain, old, (prior, keys, owners), cross['results']


def profile(keys, gt, groups, hits, overlap):
    """Per GT, retain matched score, best geometrically eligible score and relaxed coverage."""
    truth = {r['id']: r for rows in gt.values() for r in rows}
    scores = np.full((2, len(keys)), -np.inf)
    nearby = np.zeros(len(keys), dtype=bool)
    for i, key in enumerate(keys):
        iid, cid, gid = key
        for d in groups[cid, iid]:
            ov = errors.iou(truth[gid]['bbox'], d['bbox'])
            if ov >= NEAR_IOU:
                nearby[i] = True
            if ov >= overlap:
                scores[1, i] = max(scores[1, i], d['score'])
        if key in hits:
            scores[0, i] = hits[key]
    check(np.sum(np.isfinite(scores[0])) == len(hits) and np.all(scores[0] <= scores[1])
          and np.all(nearby | ~np.isfinite(scores[1])), 'Inconsistent coverage or hit identity')
    return scores, nearby


def states(profile_data, cut):
    """-1 = hit. Otherwise use exactly one of the four miss categories."""
    (hit, best), nearby = profile_data
    return np.select([hit >= cut, best >= cut, np.isfinite(best), nearby],
                     [-1, 3, 2, 1], default=0).astype(np.int8)


def literal(keys, gt, groups, overlap, cuts):
    """Filter before matching. Check every geometrically eligible survivor of a missed GT."""
    observed = {}
    for cid, iid in sorted({(c, i) for i, c, _ in keys}):
        targets = [g for g in gt[cid, iid] if not (g.get('ignore') or g.get('iscrowd'))]
        active = [d for d in groups[cid, iid] if d['score'] >= cuts[iid]]
        matches, _, missed = errors.match(targets, active, overlap)
        assigned = {id(d): g['id'] for g, d, _ in matches}
        for g, _, _ in matches:
            observed[iid, cid, g['id']] = -1
        for g in missed:
            usable = [d for d in groups[cid, iid] if errors.iou(d['bbox'], g['bbox']) >= overlap]
            passed = [d for d in usable if d['score'] >= cuts[iid]]
            if passed:
                check(all(id(d) in assigned and assigned[id(d)] != g['id'] for d in passed),
                      'Unexplained above-cutoff miss')
                code = 3
            elif usable:
                code = 2
            else:
                code = int(any(errors.iou(d['bbox'], g['bbox']) >= NEAR_IOU for d in groups[cid, iid]))
            observed[iid, cid, g['id']] = code
    check(len(observed) == len(keys), 'Literal audit missed targets')
    return np.array([observed[k] for k in keys], dtype=np.int8)


def partition(left, right, copies):
    """Gains use I miss states and losses use M miss states. Keep the sign explicit."""
    check(left.shape == right.shape == copies.shape and np.all(copies >= 0)
          and all(np.all((z >= -1) & (z <= 3)) for z in (left, right)), 'Invalid state panel')
    def selected(missed, found):
        return np.stack([(copies * ((missed == k) & (found == -1))).sum(1, dtype=np.int64)
                         for k in range(len(REASONS))], axis=1)
    result = np.stack((selected(left, right), selected(right, left)), axis=1)
    check(np.array_equal(result.sum((1, 2)), (copies * ((left == -1) ^ (right == -1))).sum(1)),
          'Incomplete discordant allocation')
    return result


def evaluate(pair, inputs, domain, old, prior, smoke=False):
    a, s, _ = pair[0][0]
    ids, cats, gt, weights, positives = inputs[2:7]
    labels = np.asarray(inputs[9])
    table, keys, owners = prior
    ref = table[a, s]
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    totals, _, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
    check(engines == ref['engines'], 'Wrong engine hashes')
    scores = [[task[-1][t]['ap_pp'] for t in ('int8', 'mixed')] for task in pair]
    check(scores == [row[::2] for row in ref['ap_pp']], 'Control AP changed')
    groups = {(v, h): identity.detections(cache[t][v]) for h, t in enumerate(('int8', 'mixed'))
              for v in range(2)}
    del cache
    counts = np.zeros((len(weights), 2, 2, 2, 2), dtype=np.int64)
    flows = np.zeros((len(weights), 2, 2, 2, 4), dtype=np.int64)
    audit = range(len(weights)) if smoke else br.AUDIT
    for u, overlap in enumerate(br.IOUS):
        ranked, profiles = {}, {}
        for k, group in groups.items():
            events, hits = identity.matches(ids, cats, gt, group, overlap)
            ranked[k] = br.cut.Ranked(events)
            profiles[k] = profile(keys, gt, group, hits, overlap)
        cuts = np.full((len(weights), br.op.N_FOLDS), np.inf)
        for f in range(br.op.N_FOLDS):
            mask = labels == f
            for j, freq in enumerate(weights):
                held = freq * mask
                train = freq - held
                check(held.any() and train.any(), 'Empty fold')
                cutoff = br.refit.refit(ranked[0, 0], train)
                if j == 0:
                    check(cutoff == old[a, s, 'int8']['folds'][f][u], 'Changed native INT8 cut')
                if cutoff is not None:
                    check(cutoff >= errors.SCORE_THRESHOLD, 'Below candidate floor')
                    cuts[j, f] = cutoff
                for (v, h), events in ranked.items():
                    counts[j, v, u, h] += br.refit.measure(events, held, cutoff)
        for v in range(2):
            for start in range(0, len(weights), 128):
                sl = slice(start, start + 128)
                copies = weights[sl][:, owners]
                cut = cuts[sl][:, labels[owners]]
                panels = [states(profiles[v, h], cut) for h in range(2)]
                for h, state in enumerate(panels):
                    check(np.array_equal((copies * (state == -1)).sum(1, dtype=np.int64),
                                         counts[sl, v, u, h, 0]), 'Mismatch in matched targets')
                    for j in audit:
                        if start <= j < sl.stop:
                            thresholds = dict(zip(ids, cuts[j, labels]))
                            expected = literal(keys, gt, groups[v, h], overlap, thresholds)
                            check(np.array_equal(state[j - start], expected), 'Literal replay mismatch')
                flows[sl, v, u] = partition(*panels, copies)
    check(np.array_equal(counts[..., 0, :], totals['int8'])
          and np.array_equal(counts[0], np.asarray(ref['counts'])[:, :, [0, 6]]), 'Control counts changed')
    check((counts >= 0).all() and (counts[..., 0] <= positives[:, None, None, None]).all()
          and (flows.sum((3, 4)) <= positives[:, None, None]).all(), 'Impossible counts')
    check(np.array_equal(flows[..., 0, :].sum(-1) - flows[..., 1, :].sum(-1),
                         counts[..., 1, 0] - counts[..., 0, 0]), 'Net recoveries disagree with TP difference')
    return (counts, flows), dict(role=a, seed=s, engines=engines, ap_pp=scores,
                                 counts=counts[0].tolist(), counts_sha256=br.bf.digest(counts),
                                 flows=flows[0].tolist(), flows_sha256=br.bf.digest(flows))


def interval(x):
    check(x.shape == (ap.DRAWS + 1,) and np.isfinite(x).all(), 'Invalid scalar rates')
    return dict(point=float(x[0]), percentile_95=np.quantile(x[1:], [.025, .975]).tolist())


def summarize(data, positives, n):
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    controls, flow = {}, {}
    for role in ('B', 'F'):
        counts = sum(data[role, s][0] for s in ap.SEEDS)
        raw = sum(data[role, s][1] for s in ap.SEEDS)
        controls[role] = (counts[..., 1, :] - counts[..., 0, :]) / (len(ap.SEEDS) * denom[:, None, None])
        flow[role] = raw / (len(ap.SEEDS) * denom[:, 0, None, None, None, None])
    controls['B-F'] = controls['B'] - controls['F']
    flow['B-F'] = flow['B'] - flow['F']
    results = {}
    for role, x in controls.items():
        item = {'M_minus_I': {v: [br.refit.interval(x[:, j, u]) for u in range(2)]
                              for j, v in enumerate(ap.VIEWS)}}
        gained, lost = flow[role][..., 0, :], flow[role][..., 1, :]
        check(np.allclose((gained - lost).sum(-1), x[..., 0], rtol=0, atol=1e-9), 'Net rates changed')
        for direction, panel in zip(DIRECTIONS, (gained, lost, gained - lost)):
            item[direction] = {}
            for metric, coef in METRICS.items():
                y = panel @ coef
                item[direction][metric] = {v: [interval(y[:, j, u]) for u in range(2)]
                                           for j, v in enumerate(ap.VIEWS)}
        results[role] = item
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'two views, shared INT8 cuts, four exclusive miss categories')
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
        check(results[role]['M_minus_I'] == previous[role]['M_minus_I'], 'Prior intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'MISS_{phase}.json', summary, action)
    print('AUDITED', phase, '24 controls, 2000 refits, 12 endpoint and 252 flow intervals', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('MISS' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    identity_phase = swap.PLANS[geometry.PLANS[crossing.PLANS[vote.PLANS[boundary.PLANS[PLANS[args.phase]]]]]]
    seed_phase = swap.identity.strata.PLANS[swap.identity.PLANS[identity_phase]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('MISS', dataset)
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
        print('FAILED', args.phase, 'MISS', flush=True)
        raise


if __name__ == '__main__':
    main()
