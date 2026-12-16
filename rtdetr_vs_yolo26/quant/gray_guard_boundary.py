"""P15-0..2. Are the center and size contrasts robust to image boundaries?"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_vote as vote
from quant.gray_report import check, read

crossing, geometry, swap = vote.crossing, vote.geometry, vote.swap
seed, gr, guard, ap, br = swap.seed, swap.gr, swap.guard, swap.ap, swap.br
PLANS = {'p150': 'p146', 'p151': 'p147', 'p152': 'p148'}
MODES = ['I', 'X', 'W', 'Xb', 'Wb']
CONTRASTS = {f'{a}_minus_{b}': [int(k == a) - int(k == b) for k in MODES] for a, b in (
    ('Wb', 'Xb'), ('Wb', 'I'), ('Xb', 'I'), ('Wb', 'W'), ('Xb', 'X'),
    ('X', 'W'), ('X', 'I'), ('W', 'I'))}
CONTRASTS['boundary_effect'] = [0, 1, -1, -1, 1]  # (Wb - Xb) - (W - X)


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = vote.register(parent)[:5]
    root = common.ROOT / 'guard_vote'
    path = root / f'VOTE_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(ref['runs']) == 6 and info['modes'] == list('IWXCM'), 'Wrong voting report')
    cross_path = common.ROOT / 'guard_crossing' / f"CROSS_{info['parent']}.json"
    check(common.sha256(cross_path) == info['parent_sha256'], 'Wrong crossing report')
    cross = read(cross_path)
    geo_path = common.ROOT / 'guard_geometry' / f"GEO_{cross['parent']}.json"
    check(common.sha256(geo_path) == cross['parent_sha256'], 'Wrong geometry report')
    geo = read(geo_path)
    prior = {(r['role'], r['seed']): r for r in geo['runs']}
    flows = {(r['role'], r['seed']): r for r in cross['runs']}
    check(len(prior) == len(flows) == 6 and geo['modes'] == list('IXWCDUVM') and not geo['clip']
          and cross['flow_names'] == crossing.FLOW, 'Wrong geometry or crossing layout')
    for r in ref['runs']:
        k = r['role'], r['seed']
        x, y = prior[k], flows[k]
        check(x['engines'] == y['engines'] == r['engines']
              and np.array_equal(np.asarray(x['counts'])[:, :, [0, 7]], np.asarray(r['counts'])[:, :, [0, 4]]),
              'Changed endpoints')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path),
               geometry=geo['phase'], geometry_sha256=common.sha256(geo_path),
               crossing=cross['phase'], crossing_sha256=common.sha256(cross_path),
               modes=MODES, min_pair_iou=swap.MIN_IOU, ties='first in raw list', contrasts=CONTRASTS,
               boundary_tolerance=geometry.BORDER_TOL, min_score=swap.errors.SCORE_THRESHOLD,
               primary='B shifted IoU .75 Wb minus Xb at native I thresholds')
    return reg, tasks, inputs, domain, old, (prior, flows), geo['results']


def constrain(box, extent, mode):
    """Only project overflow beyond the registered tolerance. Leave in-frame rows exact."""
    check(mode in ('X', 'W'), 'Unknown projection')
    if not geometry.outside(box, extent):
        return box
    x, y, w, h = box
    if mode == 'W':
        cx, cy = geometry.center(box)
        sw = min(w, 2 * max(0., min(cx, extent[0] - cx)))
        sh = min(h, 2 * max(0., min(cy, extent[1] - cy)))
        out = [cx - sw / 2, cy - sh / 2, sw, sh]
        check(all(abs(a - b) < 1e-9 for a, b in zip(geometry.center(out), (cx, cy))), 'Center changed')
    else:
        out = [max(0., min(x, extent[0] - w)), max(0., min(y, extent[1] - h)), w, h]
    check(not geometry.outside(out, extent) and min(out[2:]) > 0, 'Infeasible projection')
    return out


def project(raw, pairs, extents, mode):
    bounded = list(raw)
    beyond = set()
    for i in pairs:
        row = raw[i]
        box = constrain(row['bbox'], extents[row['image_id']], mode)
        if box is not row['bbox']:
            beyond.add(i)
            bounded[i] = dict(row, bbox=box)
    check(all(r is t or r == dict(t, bbox=r['bbox']) for r, t in zip(bounded, raw)),
          'Candidate scores, classes or order changed')
    return bounded, beyond


def exposure(source, pairs, outside, cutoffs):
    """Point-sample exposure before matching to ground truth. Includes ignored detections."""
    active = {i for i, r in enumerate(source) if swap.errors.active(r['score'], cutoffs[r['image_id']])}
    paired = active.intersection(pairs)
    affected = {k: paired & outside[k] for k in 'XW'}
    return dict(active=len(active), paired=len(paired), X=len(affected['X']), W=len(affected['W']),
                both=len(affected['X'] & affected['W']),
                images=len({source[i]['image_id'] for i in affected['X'] | affected['W']}))


def view(source, donor, truth, parent, flow, cuts, v):
    import unified_eval
    from pycocotools.coco import COCO

    ids, cats, gt = truth
    annotation = common.annotation_path('val')
    extents = {r['id']: (r['width'], r['height']) for r in read(annotation)['images']}
    pairs = swap.reciprocal(source, donor)
    prev = parent['matches'][v]
    stats = dict(source=len(source), donor=len(donor), images=len({source[i]['image_id'] for i in pairs}),
                 matched=len(pairs), indices_sha256=ap.digest(sorted(pairs.items())))
    check(all(prev[k] == x for k, x in stats.items()) and prev['outside']['I'] == prev['outside']['M'] == 0,
          'Pair indices or source geometry changed')
    outputs, outside = {'I': source}, {}
    stats.update(outside={}, predictions_sha256={}, exposure=[])
    for mode in 'XW':
        raw, beyond = geometry.geometry(source, donor, pairs, mode, extents)
        outputs[mode] = raw
        outputs[mode + 'b'], outside[mode] = project(raw, pairs, extents, mode)
        stats['outside'][mode] = beyond
        check(len(outside[mode]) == beyond == prev['outside'][mode], 'Overflow count changed')
    for u, cutoffs in enumerate(cuts):
        flow_row = dict(zip(crossing.FLOW, flow[v][u]))
        ex = exposure(source, pairs, outside, cutoffs)
        check(ex['active'] == flow_row['I_active'] and ex['paired'] == flow_row['both'] + flow_row['down'],
              'Changed above-threshold set')
        stats['exposure'].append(ex)
    events, scores = {}, []
    for h, mode in enumerate(MODES):
        rows = outputs[mode]
        if mode == 'I':
            scores.append(parent['ap_pp'][v][0])
        else:
            digest = ap.digest(rows)
            stats['predictions_sha256'][mode] = digest
            ev = unified_eval.run_eval(COCO(str(annotation)), rows, img_ids=ids)
            scores.append(float(ev.stats[0]) * 100)
            del ev
            if mode in ('X', 'W'):
                check(digest == prev['predictions_sha256'][mode]
                      and abs(scores[-1] - parent['ap_pp'][v][h]) <= 1e-9, 'Changed unbounded boxes or AP')
        for u, overlap in enumerate(br.IOUS):
            events[u, h] = br.bf.events(rows, ids, cats, gt, overlap)
            check(sorted(events[u, h]) == ids, 'Image list changed')
    check(all(0 <= x <= 100 for x in scores), 'Invalid AP')
    return events, scores, stats


def evaluate(pair, inputs, domain, old, prior, smoke=False):
    a, s, _ = pair[0][0]
    ids, weights, positives, labels = inputs[2], inputs[5], inputs[6], np.asarray(inputs[9])
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    totals, _, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
    parent, ref = (table[a, s] for table in prior)
    check(engines == parent['engines'], 'Wrong engines')
    folds = old[a, s, 'int8']['folds']
    cuts = [{iid: folds[f][u] for iid, f in zip(ids, labels)} for u in range(2)]
    check(all(c is None or c >= swap.errors.SCORE_THRESHOLD for col in cuts for c in col.values()),
          'Cutoff below candidate floor')
    streams, scores, matches = {}, [], []
    for v in range(2):
        for tag, k in (('int8', 0), ('mixed', 7)):
            check(pair[v][-1][tag]['ap_pp'] == parent['ap_pp'][v][k], 'Engine AP changed')
        rows, points, match = view(cache['int8'][v], cache['mixed'][v], inputs[2:5], parent,
                                   ref['flows'], cuts, v)
        streams.update({(v, u, h): x for (u, h), x in rows.items()})
        scores.append(points)
        matches.append(match)
    del cache
    counts = swap.fixed_counts(streams, labels, weights, folds)
    check(np.array_equal(counts[..., 0, :], totals['int8'])
          and np.array_equal(counts[0][:, :, :3], np.asarray(parent['counts'])[:, :, :3]),
          'Changed I/X/W working point')
    for v, row in enumerate(matches):
        for u, ex in enumerate(row['exposure']):
            for h, mode in enumerate(('X', 'W'), 1):
                if not ex[mode]:
                    check(np.array_equal(counts[0, v, u, h], counts[0, v, u, h + 2]),
                          'Changed count without exposed candidate')
    check((counts >= 0).all() and (counts[..., 0] <= positives[:, None, None, None]).all(),
          'Impossible counts')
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
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'two views, fixed INT8 scores and pairs, constrained X and W')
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
        for key in ('X_minus_I', 'W_minus_I', 'X_minus_W'):
            check(results[role][key] == previous[role][key], 'Prior intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'BOUND_{phase}.json', summary, action)
    print('AUDITED', phase, '24 controls, 48 hybrids, 2000 refits, 108 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('BOUND' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    identity_phase = swap.PLANS[geometry.PLANS[crossing.PLANS[vote.PLANS[PLANS[args.phase]]]]]
    seed_phase = swap.identity.strata.PLANS[swap.identity.PLANS[identity_phase]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('BOUND', dataset)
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
        print('FAILED', args.phase, 'BOUND', flush=True)
        raise


if __name__ == '__main__':
    main()
