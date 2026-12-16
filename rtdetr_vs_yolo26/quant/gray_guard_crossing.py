"""P14-3..5. Separate score threshold crossings from reordering at fixed eligibility."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_geometry as geometry
from quant.gray_report import check, read

swap = geometry.swap
seed, gr, guard, ap, br = swap.seed, swap.gr, swap.guard, swap.ap, swap.br
errors = br.op.errors
PLANS = {'p143': 'p140', 'p144': 'p141', 'p145': 'p142'}
MODES = list('ISKLHRM')
FLOW = ['both', 'down', 'up', 'neither', 'down_tp', 'down_fp', 'down_ignored',
        'up_tp', 'up_fp', 'up_ignored', 'down_tp_overlap', 'up_fp_overlap',
        'rematched', 'I_active', 'M_active']


def coefficients(plus, minus):
    return [plus.count(m) - minus.count(m) for m in MODES]


CONTRASTS = {f'{a}_minus_{b}': coefficients(a, b)
             for a, b in ('KS', 'KI', 'RK', 'RS', 'RI', 'LK', 'HK', 'SH', 'SL', 'SI', 'MI')}
CONTRASTS['interaction'] = coefficients('SK', 'LH')


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = geometry.register(parent)[:5]
    root = common.ROOT / 'guard_geometry'
    path = root / f'GEO_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    previous = common.ROOT / 'guard_swap' / f"SWAP_{info['parent']}.json"
    check(common.sha256(previous) == info['parent_sha256'], 'Wrong swap parent')
    substitution = read(previous)
    prior = {(r['role'], r['seed']): r for r in substitution['runs']}
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(ref['runs']) == len(prior) == len(substitution['runs']) == 6, 'Wrong geometry report')
    for r in ref['runs']:
        hist = prior[r['role'], r['seed']]
        check(hist['engines'] == r['engines'] and np.array_equal(np.asarray(r['counts'])[:, :, [0, 7]],
              np.asarray(hist['counts'])[:, :, [0, 4]]) and all(x['indices_sha256'] == y['indices_sha256']
              for x, y in zip(r['matches'], hist['matches'])), 'Different upstream controls')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path),
               modes=MODES, min_pair_iou=swap.MIN_IOU, ties='first in raw list', contrasts=CONTRASTS,
               swap=info['parent'], swap_sha256=info['parent_sha256'], flow_names=FLOW,
               primary='B shifted IoU .75 K minus S at native I thresholds')
    return reg, tasks, inputs, domain, old, prior, substitution['results']


def by_image(rows):
    result = defaultdict(list)
    for d in rows:
        result[d['image_id']].append(d)
    return result


def outcomes(rows, iid, cats, gt, overlap):
    """Map each surviving source-list index to its status, including ignored boxes."""
    state = {}
    groups = defaultdict(list)
    for index, d in rows.items():
        groups[d['category_id']].append(dict(d, index=index))
    for cid, dets in groups.items():
        truth = gt[cid, iid]
        eligible = [g for g in truth if not (g.get('ignore') or g.get('iscrowd'))]
        ignore = [g for g in truth if g.get('ignore') and not g.get('iscrowd')]
        crowd = [g for g in truth if g.get('iscrowd')]
        hits, rest, _ = errors.match(eligible, dets, overlap)
        omitted, rest, _ = errors.match(ignore, rest, overlap)
        state.update((d['index'], 0) for _, d, _ in hits)
        state.update((d['index'], 2) for _, d, _ in omitted)
        for d in rest:
            state[d['index']] = 2 if any(errors.crowd_overlap(d, g) >= overlap for g in crowd) else 1
    check(state.keys() == rows.keys() and set(groups).issubset(cats), 'Unclassified candidate')
    return state


def nearby(box, rows):
    return any(box['category_id'] == d['category_id'] and errors.iou(box['bbox'], d['bbox']) >= swap.MIN_IOU
               for d in rows.values())


def surviving(source, donor, pairs, left, right):
    """All dictionaries follow raw index order, including ties and newly promoted rows."""
    active_i = {k: source[k] for k in sorted(left)}
    active_m = {k: donor[k] for k in sorted(right)}
    down = {k for k in left if k in pairs and pairs[k] not in right}
    up = {k for k, j in pairs.items() if k not in left and j in right}
    both = {k: pairs[k] for k in left if k in pairs and k not in down}
    # Rematch only above-threshold candidates, mapping local positions back to raw indices.
    ix, mx = list(active_i), list(active_m)
    fresh = swap.reciprocal(list(active_i.values()), list(active_m.values()))
    filtered = {ix[i]: mx[j] for i, j in fresh.items()}

    def transfer(indices, mapping):
        return {i: (dict(source[i], score=donor[mapping[i]]['score']) if i in mapping else source[i])
                for i in sorted(indices)}

    panels = [active_i, transfer((left - down) | up, pairs), transfer(left, both),
              transfer(left - down, both), transfer(left | up, {**both, **{i: pairs[i] for i in up}}),
              transfer(left, filtered), active_m]
    return panels, down, up, len(both), len(fresh)


def evaluate_image(source, donor, pairs, left, right, truth, overlap):
    panels, down, up, both, fresh = surviving(source, donor, pairs, left, right)
    result = [outcomes(rows, *truth, overlap) for rows in panels]
    counts = np.array([[list(x.values()).count(k) for k in (0, 1)] for x in result], dtype=np.int64)
    lowered = [result[0][i] for i in down]
    raised = [result[1][i] for i in up]
    flow = [both, len(down), len(up), len(pairs) - both - len(down) - len(up),
            *[lowered.count(k) for k in range(3)], *[raised.count(k) for k in range(3)],
            sum(result[0][i] == 0 and nearby(source[i], panels[-1]) for i in down),
            sum(result[1][i] == 1 and nearby(source[i], panels[0]) for i in up),
            fresh, len(left), len(right)]
    return counts, np.asarray(flow, dtype=np.int64)


def literal(source, donor, pairs, threshold, truth, overlap):
    """Independent replay from the full raw lists. Filter only after applying each policy."""
    iid, cats, gt = truth
    a = [i for i, r in enumerate(source) if r['score'] >= threshold]
    b = [i for i, r in enumerate(donor) if r['score'] >= threshold]
    fresh = swap.reciprocal([source[i] for i in a], [donor[j] for j in b])
    rematch = {a[i]: b[j] for i, j in fresh.items()}
    totals = []
    for mode in MODES:
        rows = []
        if mode == 'M':
            rows = donor
        else:
            for i, row in enumerate(source):
                j = (rematch if mode == 'R' else pairs).get(i)
                if j is not None:
                    passed, other = row['score'] >= threshold, donor[j]['score'] >= threshold
                    if (mode in ('S', 'R') or (mode == 'K' and passed and other)
                            or (mode == 'L' and passed) or (mode == 'H' and other)):
                        row = dict(row, score=donor[j]['score'])
                rows.append(row)
        active = [r for r in rows if r['score'] >= threshold]
        events = br.bf.events(active, [iid], cats, gt, overlap)[iid][0]
        totals.append([sum(status == t for _, status, _ in events) for t in ('tp', 'fp')])
    return np.array(totals)


def membership(candidates, thresholds):
    idx = np.argsort([-r['score'] for r in candidates], kind='stable')
    scores = np.asarray([candidates[i]['score'] for i in idx])
    return idx, np.searchsorted(-scores, -thresholds, side='right')


def replay(source, donor, pairs, thresholds, truth, overlap, audit):
    """The two active prefix lengths uniquely determine all seven policies."""
    check(len(source) == len(donor) == errors.MAX_DETECTIONS and
          np.all(thresholds >= errors.SCORE_THRESHOLD), 'Invalid active-set support')
    ai, na = membership(source, thresholds)
    bi, nb = membership(donor, thresholds)
    key = na * (len(donor) + 1) + nb
    keys, inverse = np.unique(key, return_inverse=True)
    records, diagnostics = [], []
    for k in keys:
        x, y = divmod(int(k), len(donor) + 1)
        values, flow = evaluate_image(source, donor, pairs, set(ai[:x].tolist()), set(bi[:y].tolist()),
                                      truth, overlap)
        records.append(values)
        diagnostics.append(flow)
    counts, flows = np.stack(records)[inverse], np.stack(diagnostics)[inverse]
    for j in audit:
        expected = literal(source, donor, pairs, thresholds[j], truth, overlap)
        check(np.array_equal(counts[j], expected), 'Literal threshold replay failed')
    check((flows[:, :4].sum(1) == len(pairs)).all()
          and (flows[:, 4:7].sum(1) == flows[:, 1]).all()
          and (flows[:, 7:10].sum(1) == flows[:, 2]).all()
          and (flows[:, 10] <= flows[:, 4]).all() and (flows[:, 11] <= flows[:, 8]).all()
          and (flows[:, 12] >= flows[:, 0]).all(), 'Inconsistent pair flows')
    return counts, flows


def aligned(source, donor, prev, inputs, key):
    pairs = swap.reciprocal(source, donor)
    swapped = swap.synthesize(source, donor, pairs, 'S')
    check(ap.digest(sorted(pairs.items())) == prev['indices_sha256']
          and len(pairs) == prev['matched'] and ap.digest(swapped) == prev['predictions_sha256']['S'],
          'Changed pair indices or transferred scores')
    truth, cuts, labels = inputs[2:5], inputs[8], inputs[9]
    point, _ = guard.band.score(swapped, truth, np.asarray(labels), cuts[key])
    streams = {(u, h): br.cut.Ranked(br.bf.events(rows, *truth, overlap))
               for h, rows in enumerate((source, swapped, donor))
               for u, overlap in enumerate(br.IOUS)}
    left, right = by_image(source), by_image(donor)
    check(sorted(left) == sorted(right) == truth[0], 'Wrong images')
    local = {}
    for iid in truth[0]:
        local[iid] = swap.reciprocal(left[iid], right[iid])
    check(sum(map(len, local.values())) == len(pairs), 'Pair count changed')
    return left, right, local, streams, point


def refit(streams, labels, weights, folds):
    cuts = np.full((br.op.N_FOLDS, 2, len(weights)), np.inf)
    controls = np.zeros((len(weights), 2, 2, 3, 2), dtype=np.int64)
    for f in range(br.op.N_FOLDS):
        mask = labels == f
        for j, freq in enumerate(weights):
            held = freq * mask
            train = freq - held
            check(held.any() and train.any(), 'Empty fold')
            for u in range(2):
                cutoff = br.refit.refit(streams[0][u, 0], train)
                if not j:
                    check(cutoff == folds[f][u], 'Changed working point')
                if cutoff is not None:
                    cuts[f, u, j] = cutoff
                for v in range(2):
                    for h in range(3):
                        controls[j, v, u, h] += br.refit.measure(streams[v][u, h], held, cutoff)
    return cuts, controls


def evaluate(pair, inputs, domain, old, prior, smoke=False):
    a, s, _ = pair[0][0]
    ids, cats, gt, weights, positives = inputs[2:7]
    labels = np.asarray(inputs[9])
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    audit = range(len(weights)) if smoke else br.AUDIT
    totals, _, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
    parent = prior[a, s]
    check(engines == parent['engines'], 'Wrong engines')
    views, scores = [], []
    for v in range(2):
        prior_match = parent['matches'][v]
        data = aligned(cache['int8'][v], cache['mixed'][v], prior_match, inputs, (a, s))
        views.append(data)
        pts = [pair[v][-1]['int8']['ap_pp'], data[-1], pair[v][-1]['mixed']['ap_pp']]
        check(np.allclose(pts, np.asarray(parent['ap_pp'][v])[[0, 2, 4]], atol=1e-9, rtol=0),
              'Prior AP changed')
        scores.append(pts)
    cuts, controls = refit([v[3] for v in views], labels, weights, old[a, s, 'int8']['folds'])
    counts = np.zeros((len(weights), 2, 2, len(MODES), 2), dtype=np.int64)
    flows = np.zeros((len(weights), 2, 2, len(FLOW)), dtype=np.int64)
    for v, (left, right, local, _, _) in enumerate(views):
        for u, overlap in enumerate(br.IOUS):
            for idx, iid in enumerate(ids):
                panels, flow = replay(left[iid], right[iid], local[iid], cuts[labels[idx], u],
                                      (iid, cats, gt), overlap, audit)
                counts[:, v, u] += weights[:, idx, None, None] * panels
                flows[:, v, u] += weights[:, idx, None] * flow
    check(np.array_equal(counts[..., [0, 1, 6], :], controls)
          and np.array_equal(controls[..., 0, :], totals['int8'])
          and np.array_equal(controls[0], np.asarray(parent['counts'])[:, :, [0, 2, 4]]),
          'Historical I/S/M controls changed')
    check((counts >= 0).all() and (counts[..., 0] <= positives[:, None, None, None]).all()
          and (flows >= 0).all(), 'Illegal counts')
    return counts, dict(role=a, seed=s, engines=engines, ap_pp=scores, counts=counts[0].tolist(),
                        flows=flows[0].tolist(), counts_sha256=br.bf.digest(counts),
                        flows_sha256=br.bf.digest(flows))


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
        print('CHECKED', phase, 'two views, fixed I fit, threshold crossings and rematching')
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
        for key in ('S_minus_I', 'M_minus_I'):
            check(results[role][key] == previous[role][key], 'Prior intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'CROSS_{phase}.json', summary, action)
    print('AUDITED', phase, '24 controls, 12 transfers, 2000 refits, 144 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('CROSS' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    identity_phase = swap.PLANS[geometry.PLANS[PLANS[args.phase]]]
    seed_phase = swap.identity.strata.PLANS[swap.identity.PLANS[identity_phase]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('CROSS', dataset)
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
        print('FAILED', args.phase, 'CROSS', flush=True)
        raise


if __name__ == '__main__':
    main()
