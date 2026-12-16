"""P15-6..8. Reorder unchanged INT8 boxes and audit recoveries at a fixed score budget."""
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
from quant import gray_guard_misses as misses
from quant.gray_report import check, read

boundary, vote, crossing, swap = misses.boundary, misses.vote, misses.crossing, misses.swap
geometry = misses.geometry
identity, errors, seed, gr, guard, ap, br = (misses.identity, misses.errors, misses.seed, misses.gr,
                                            misses.guard, misses.ap, misses.br)
PLANS = {'p156': 'p153', 'p157': 'p154', 'p158': 'p155'}
MODES = ['I', 'J', 'M']
GROUP_IOU, SUPPORT_IOU = .50, .75
CONTRASTS = {'J_minus_I': [-1, 1, 0], 'M_minus_I': [-1, 0, 1], 'J_minus_M': [0, 1, -1]}
FLOW = ['low_near', 'low_clear', 'recovered_near', 'recovered_clear', 'other_gained', 'lost']


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old = misses.register(parent)[:5]
    root = common.ROOT / 'guard_misses'
    path = root / f'MISS_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    prior = {(r['role'], r['seed']): r for r in ref['runs']}
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(ref['runs']) == len(prior) == 6 and info['modes'] == ['I', 'M']
          and info['reasons'] == misses.REASONS and info['near_iou'] == GROUP_IOU, 'Wrong miss report')
    keys, owners, _ = identity.layout(*inputs[2:5])
    check(ap.digest(keys) == info['target_sha256'], 'Target identity changed')
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'refit', 'refit_sha256',
                                 'point_sha256', 'folds_sha256', 'draws', 'draws_sha256', 'seed', 'models',
                                 'source_reports', 'seeds', 'ious', 'audit_indices')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), modes=MODES,
               min_score=errors.SCORE_THRESHOLD, max_detections=errors.MAX_DETECTIONS,
               group_iou=GROUP_IOU, support_iou=SUPPORT_IOU, target_sha256=info['target_sha256'],
               warmup_passes=1, repeats=vote.REPEATS, contrasts=CONTRASTS, flow_names=FLOW,
               primary='B shifted IoU .75 J minus I at native I thresholds')
    return reg, tasks, inputs, domain, old, (prior, keys, owners), ref['results']


def rerank(rows):
    """Disjoint same-class stars in original score order. Only exchange two scores per star."""
    out = list(rows)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r['score'] >= errors.SCORE_THRESHOLD and min(r['bbox'][2:]) > 0:
            groups[r['image_id'], r['category_id']].append(i)
    clusters = swaps = 0
    for block in groups.values():
        if len(block) < 2:
            continue
        indices = sorted(block, key=lambda i: -rows[i]['score'])
        boxes = [rows[i]['bbox'] for i in indices]
        overlap = swap.overlaps(boxes, boxes)
        np.fill_diagonal(overlap, 1.)
        available = np.ones(len(block), dtype=bool)
        for k, anchor in enumerate(indices):
            if not available[k]:
                continue
            members = np.flatnonzero(available & (overlap[k] >= GROUP_IOU))
            available[members] = False
            if len(members) < 2:
                continue
            clusters += 1
            support = overlap[np.ix_(members, members)] >= SUPPORT_IOU
            scores = [rows[indices[m]]['score'] for m in members]
            mass = [math.fsum(p for p, ok in zip(scores, active) if ok) for active in support]
            winner = indices[members[mass.index(max(mass))]]
            if rows[winner]['score'] < rows[anchor]['score']:
                out[anchor] = dict(rows[anchor], score=rows[winner]['score'])
                out[winner] = dict(rows[winner], score=rows[anchor]['score'])
                swaps += 1
    return out, clusters, swaps


def literal_rerank(rows):
    """Independent scalar replay in global order with explicit image and class checks."""
    out = list(rows)
    remaining = [i for i, d in enumerate(rows) if d['score'] >= errors.SCORE_THRESHOLD
                 and d['bbox'][2] > 0 and d['bbox'][3] > 0]
    remaining.sort(key=lambda i: (-rows[i]['score'], i))

    def overlap(i, j):
        return 1. if i == j else errors.iou(rows[i]['bbox'], rows[j]['bbox'])

    while remaining:
        a = remaining[0]
        group = [i for i in remaining if rows[i]['category_id'] == rows[a]['category_id']
                 and rows[i]['image_id'] == rows[a]['image_id'] and overlap(i, a) >= GROUP_IOU]
        taken = set(group)
        remaining = [i for i in remaining if i not in taken]
        b = max(group, key=lambda i: math.fsum(rows[j]['score'] for j in group
                                               if overlap(i, j) >= SUPPORT_IOU))
        out[a] = dict(rows[a], score=rows[b]['score'])
        out[b] = dict(rows[b], score=rows[a]['score'])
    return out


def proposals(rows, ids):
    by_id = defaultdict(list)
    for i, d in enumerate(rows):
        by_id[d['image_id']].append(i)
    check(sorted(by_id) == ids, 'Wrong image IDs')
    output, jobs = list(rows), []
    stats = dict(candidates=len(rows), clusters=0, swaps=0, changed_images=0)
    for k, iid in enumerate(ids):
        index = by_id[iid]
        check(len(index) == errors.MAX_DETECTIONS, 'Unexpected candidate count')
        source = [rows[i] for i in index]
        result, clusters, swaps = rerank(source)
        if k in (0, len(ids) // 2, len(ids) - 1):
            check(result == literal_rerank(source), 'Scalar reranking mismatch')
        check(len(source) == len(result) and all(a == dict(b, score=a['score']) for a, b in zip(source, result))
              and sum(a != b for a, b in zip(source, result)) == 2 * swaps, 'Changed rows or swap count')
        check(sorted((d['category_id'], d['score']) for d in result)
              == sorted((d['category_id'], d['score']) for d in source), 'Score budget changed')
        jobs.append((source, result))
        stats['clusters'] += clusters
        stats['swaps'] += swaps
        stats['changed_images'] += int(swaps > 0)
        for i, d in zip(index, result):
            output[i] = d
    stats['predictions_sha256'] = ap.digest(output)
    return output, stats, jobs


def time_rerank(jobs, path, binding, action):
    """Time only J. Compare outputs outside the clock, and replay saved samples in report."""
    if action == 'smoke' or (action == 'run' and not path.exists()):
        samples = []
        for rep in range(vote.REPEATS + 1):
            for rows, expected in jobs:
                start = perf_counter_ns()
                out, _, _ = rerank(rows)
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


def split_states(original, reordered, mixed, loose):
    """M-only hits with a low-scoring I match, split by a surviving relaxed-IoU box."""
    low = (original == 2) & (mixed == -1)
    near, clear = low & loose, low & ~loose
    recovered = reordered == -1
    return (near, clear, near & recovered, clear & recovered,
            (original != -1) & recovered & ~low, (original == -1) & ~recovered)


def track(groups, inputs, keys, owners, weights, folds, smoke):
    ids, cats, gt = inputs[2:5]
    labels = np.asarray(inputs[9])
    streams, ranked, profiles = {}, [{}, {}], {}
    for (v, h), group in groups.items():
        for u, overlap in enumerate(br.IOUS):
            events, hits = identity.matches(ids, cats, gt, group, overlap)
            streams[v, u, h] = events
            ranked[v][u, h] = br.cut.Ranked(events)
            profiles[v, u, h] = misses.profile(keys, gt, group, hits, overlap)
    cuts, counts = crossing.refit(ranked, labels, weights, folds)
    flows = np.zeros((len(weights), 2, 2, len(FLOW)), dtype=np.int64)
    audit = range(len(weights)) if smoke else br.AUDIT
    check(list(br.IOUS) == [GROUP_IOU, SUPPORT_IOU], 'Unexpected overlaps')
    for v in range(2):
        loose = profiles[v, 0, 0][0][1]
        for u, overlap in enumerate(br.IOUS):
            for start in range(0, len(weights), 128):
                sl = slice(start, start + 128)
                copies = weights[sl][:, owners]
                cut = cuts[:, u, sl].T[:, labels[owners]]
                panels = [misses.states(profiles[v, u, h], cut) for h in range(3)]
                for h, state in enumerate(panels):
                    check(np.array_equal((copies * (state == -1)).sum(1, dtype=np.int64),
                                         counts[sl, v, u, h, 0]), 'Changed target identities')
                    for j in audit:
                        if start <= j < sl.stop:
                            thresholds = dict(zip(ids, cuts[labels, u, j]))
                            direct = misses.literal(keys, gt, groups[v, h], overlap, thresholds)
                            check(np.array_equal(state[j - start], direct), 'Literal mismatch')
                            raw = sum(np.asarray(swap.direct(streams[v, u, h], weights[j] * (labels == f),
                                                             cuts[f, u, j])) for f in range(br.op.N_FOLDS))
                            check(np.array_equal(raw, counts[j, v, u, h]), 'Wrong direct TP/FP counts')
                for t, active in enumerate(split_states(*panels, loose >= cut)):
                    flows[sl, v, u, t] = (copies * active).sum(1, dtype=np.int64)
    check(not flows[:, :, 0, 0].any() and (flows[..., 2:4] <= flows[..., :2]).all()
          and np.array_equal(flows[..., 2:5].sum(-1) - flows[..., 5],
                             counts[..., 1, 0] - counts[..., 0, 0]), 'Inconsistent net recovery')
    return counts, flows


def evaluate(pair, inputs, domain, old, prior, phase, action):
    import unified_eval
    from pycocotools.coco import COCO

    a, s, _ = pair[0][0]
    table, keys, owners = prior
    ref = table[a, s]
    ids, weights, positives = inputs[2], inputs[5], inputs[6]
    smoke = action == 'smoke'
    if smoke:
        weights, positives = weights[br.AUDIT], positives[br.AUDIT]
    totals, _, cache, engines = seed.collect(pair, inputs, domain, old, weights, smoke)
    check(engines == ref['engines'], 'Wrong engine hashes')
    groups, scores, stats = {}, [], []
    for v, name in enumerate(ap.VIEWS):
        source = cache['int8'][v]
        output, record, jobs = proposals(source, ids)
        binding = dict(phase=phase, role=a, seed=s, view=name, engine_sha256=engines['int8'],
                       ids_sha256=ap.digest(ids), predictions_sha256=record['predictions_sha256'],
                       inputs_sha256=common.sha256(common.ROOT / f'{phase}_inputs.json'))
        path = common.ROOT / 'runs' / f'{phase}_{a}_{s}_{name}_J.json'
        record['timing'] = time_rerank(jobs, path, binding, action)
        stats.append(record)
        del jobs
        ev = unified_eval.run_eval(COCO(str(common.annotation_path('val'))), output, img_ids=ids)
        points = [pair[v][-1]['int8']['ap_pp'], float(ev.stats[0]) * 100, pair[v][-1]['mixed']['ap_pp']]
        del ev
        check(points[::2] == ref['ap_pp'][v] and 0 <= points[1] <= 100, 'Wrong AP')
        scores.append(points)
        for h, rows in enumerate((source, output, cache['mixed'][v])):
            groups[v, h] = identity.detections(rows)
    counts, flows = track(groups, inputs, keys, owners, weights, old[a, s, 'int8']['folds'], smoke)
    check(np.array_equal(counts[..., 0, :], totals['int8'])
          and np.array_equal(counts[0][:, :, [0, 2]], np.asarray(ref['counts'])), 'Wrong endpoints')
    check(np.array_equal(flows[0, ..., :2].sum(-1), np.asarray(ref['flows'])[:, :, 0, 2]),
          'Low-score target count changed')
    check((counts >= 0).all() and (counts[..., 0] <= positives[:, None, None, None]).all()
          and (flows >= 0).all() and (flows <= positives[:, None, None, None]).all(), 'Impossible counts')
    return (counts, flows), dict(role=a, seed=s, engines=engines, ap_pp=scores, rerank=stats,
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
        for k, key in enumerate(FLOW + ['low_total']):
            y = x[..., k] if k < len(FLOW) else x[..., 0] + x[..., 1]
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
        print('CHECKED', phase, 'two views, fixed INT8 cuts, within-class score permutations')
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
        for view in ap.VIEWS:
            for u in range(2):
                now = results[role]['low_total'][view][u]
                prev = previous[role]['gained']['low'][view][u]
                check(all(np.allclose(now[k], prev[k], atol=1e-9, rtol=0) for k in ('point', 'percentile_95')),
                      'Changed low-score gain interval')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs, results=results)
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'RERANK_{phase}.json', summary, action)
    print('AUDITED', phase, '24 controls, 12 reranks, 12 timings, 2000 refits, 36 contrasts, 84 flows', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('RERANK' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    identity_phase = swap.PLANS[geometry.PLANS[crossing.PLANS[vote.PLANS[boundary.PLANS[misses.PLANS[PLANS[args.phase]]]]]]]
    seed_phase = swap.identity.strata.PLANS[swap.identity.PLANS[identity_phase]]
    route_phase = seed.rank.PLANS[seed.PLANS[seed_phase]]
    refit_phase = seed.rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('RERANK', dataset)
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
        print('FAILED', args.phase, 'RERANK', flush=True)
        raise


if __name__ == '__main__':
    main()
