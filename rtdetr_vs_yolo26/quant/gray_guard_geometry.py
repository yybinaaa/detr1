"""P14-0..2. Matched center and size changes under two fixed candidate lists."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_swap as swap
from quant.gray_report import check, read

seed, gr, guard, ap, br = swap.seed, swap.gr, swap.guard, swap.ap, swap.br
PLANS = {'p140': 'p136', 'p141': 'p137', 'p142': 'p138'}
MODES = list('IXWCDUVM')
BORDER_TOL = 1e-6


def coefficients(plus, minus):
    return [plus.count(m) - minus.count(m) for m in MODES]


CONTRASTS = {f'{a}_minus_{b}': coefficients(a, b)
             for a, b in ('XW', 'XI', 'WI', 'CI', 'UV', 'UD', 'VD', 'MD', 'MI', 'DI')}
CONTRASTS.update(I_interaction=coefficients('CI', 'XW'), M_interaction=coefficients('MD', 'UV'),
                 geometry_difference=coefficients('MI', 'DC'))


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = swap.register(parent)[:5]
    root = common.ROOT / 'guard_swap'
    path = root / f'SWAP_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    prior = {(r['role'], r['seed']): r for r in ref['runs']}
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(prior) == len(ref['runs']) == 6, 'Wrong swap report')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path),
               modes=MODES, min_pair_iou=swap.MIN_IOU, ties='first in raw list', contrasts=CONTRASTS,
               clip=False, boundary_tolerance=BORDER_TOL,
               primary='B shifted IoU .75 X minus W at native I thresholds')
    return reg, tasks, inputs, domain, old, prior, ref['results']


def center(box):
    x, y, w, h = box
    return x + w / 2, y + h / 2


def combine(position, size):
    cx, cy = center(position)
    w, h = size[2:]
    return [cx - w / 2, cy - h / 2, w, h]


def outside(box, extent):
    x, y, w, h = box
    width, height = extent
    return min(x, y, width - x - w, height - y - h) < -BORDER_TOL


def geometry(source, donor, pairs, mode, extents):
    """Pair indices always refer to I and M, even when preserving the M scores."""
    check(mode in MODES, 'Unknown geometry mode')
    native = mode in 'IXWC'
    base = source if native else donor
    out = list(base)
    beyond = 0
    for i, j in pairs.items():
        a, b = source[i], donor[j]
        check((a['image_id'], a['category_id']) == (b['image_id'], b['category_id']), 'Wrong group')
        position = (b if mode in 'XCUM' else a)['bbox']
        size = (b if mode in 'WCVM' else a)['bbox']
        box = position if mode in 'ICDM' else combine(position, size)
        idx = i if native else j
        if mode not in 'IM':
            out[idx] = dict(base[idx], bbox=box)
        cx, cy = center(out[idx]['bbox'])
        px, py = center(position)
        check(out[idx]['bbox'][2:] == size[2:] and abs(cx - px) < 1e-9 and abs(cy - py) < 1e-9,
              'Geometry changed')
        beyond += int(outside(box, extents[a['image_id']]))
    check(len(out) == len(base) and all(r is t or r == dict(t, bbox=r['bbox']) for r, t in zip(out, base)),
          'Changed score, order or class')
    return out, beyond


def view(source, donor, truth, parent, v):
    import unified_eval
    from pycocotools.coco import COCO

    ids, cats, gt = truth
    annotation = common.annotation_path('val')
    extents = {r['id']: (r['width'], r['height']) for r in read(annotation)['images']}
    pairs = swap.reciprocal(source, donor)
    prev = parent['matches'][v]
    stats = dict(source=len(source), donor=len(donor), images=len({source[i]['image_id'] for i in pairs}),
                 matched=len(pairs), indices_sha256=ap.digest(sorted(pairs.items())))
    check(all(prev[k] == x for k, x in stats.items()), 'Pair indices changed')
    stats.update(outside={}, predictions_sha256={})
    events, scores = {}, []
    for h, mode in enumerate(MODES):
        rows, outside_count = geometry(source, donor, pairs, mode, extents)
        stats['outside'][mode] = outside_count
        if mode in 'IM':
            scores.append(parent['ap_pp'][v][0 if mode == 'I' else 4])
        else:
            stats['predictions_sha256'][mode] = ap.digest(rows)
            ev = unified_eval.run_eval(COCO(str(annotation)), rows, img_ids=ids)
            scores.append(float(ev.stats[0]) * 100)
            del ev
        for u, overlap in enumerate(br.IOUS):
            events[u, h] = br.bf.events(rows, ids, cats, gt, overlap)
            check(sorted(events[u, h]) == ids, 'Image list changed')
    check(all(0 <= x <= 100 for x in scores) and abs(scores[3] - parent['ap_pp'][v][1]) <= 1e-9
          and stats['predictions_sha256']['C'] == prev['predictions_sha256']['C'], 'Changed C endpoint')
    check(all(stats['outside'][a] == stats['outside'][b] for a, b in zip('IXWC', 'DUVM')),
          'Boundary counts differ between anchors')
    return events, scores, stats


def paired_counts(streams, labels, weights, folds):
    """Replay the verified five-condition reference routine with I and M in both panels."""
    def panel(indices):
        data = {(v, u, h): streams[v, u, k] for h, k in enumerate(indices)
                for v in range(2) for u in range(2)}
        return swap.fixed_counts(data, labels, weights, folds)

    left = panel([0, 1, 2, 3, 7])
    right = panel([0, 4, 5, 6, 7])
    check(np.array_equal(left[..., [0, 4], :], right[..., [0, 4], :]), 'Endpoint counts disagree')
    return np.concatenate((left[..., :4, :], right[..., 1:, :]), axis=3)


def evaluate(pair, inputs, domain, old, prior, smoke=False):
    a, s, _ = pair[0][0]
    weights, positives = inputs[5:7]
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    totals, _, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
    parent = prior[a, s]
    historical = np.asarray(parent['counts'])
    check(engines == parent['engines'] and np.array_equal(totals['mixed'][0], historical[:, :, 5]),
          'Mixed self-fit changed')
    streams, scores, matches = {}, [], []
    for v in range(2):
        for tag, k in (('int8', 0), ('mixed', 4)):
            check(pair[v][-1][tag]['ap_pp'] == parent['ap_pp'][v][k], 'Engine AP changed')
        rows, points, match = view(cache['int8'][v], cache['mixed'][v], inputs[2:5], parent, v)
        streams.update({(v, u, h): x for (u, h), x in rows.items()})
        scores.append(points)
        matches.append(match)
    del cache
    counts = paired_counts(streams, np.asarray(inputs[9]), weights, old[a, s, 'int8']['folds'])
    check(np.array_equal(counts[..., 0, :], totals['int8']), 'INT8 refits changed')
    check(np.array_equal(counts[0][:, :, [0, 3, 7]], historical[:, :, [0, 1, 4]]), 'Changed I/C/M')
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
    reg, tasks, inputs, domain, old, prior, previous = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'two views, two anchors, fixed scores, shared pairs')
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
        for key in ('C_minus_I', 'M_minus_I'):
            check(results[role][key] == previous[role][key], 'Prior intervals changed')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'GEO_{phase}.json', summary, action)
    print('AUDITED', phase, '24 controls, 72 hybrids, 2000 refits, 156 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('GEO' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    identity_phase = swap.PLANS[PLANS[args.phase]]
    seed_phase = swap.identity.strata.PLANS[swap.identity.PLANS[identity_phase]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('GEO', dataset)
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
        print('FAILED', args.phase, 'GEO', flush=True)
        raise


if __name__ == '__main__':
    main()
