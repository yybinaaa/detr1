"""P12-6..8. Same-image diagnostic of transfer between training seeds."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_rank as rank
from quant.gray_report import check, read

gr, guard, ap, br = rank.gr, rank.guard, rank.ap, rank.br
PLANS = {'p126': 'p123', 'p127': 'p124', 'p128': 'p125'}
POLICIES = [*rank.POLICIES, 'others', 'own']
PAIRS = [(5, i) for i in (4, 6, 0, 1, 2, 3)] + [(6, 4)]
TIE_PREFIX = 'gray-seed-v1/'


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, choices = rank.register(parent)
    root = common.ROOT / 'guard_rank'
    path = root / f'RANK_{parent}.json'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    ref = read(path)
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(ref['runs']) == len({(r['role'], r['seed']) for r in ref['runs']}) == 6
          and info['seeds'] == [42, 43, 44] and info['ious'] == [.5, .75], 'Wrong ranking panel')
    reg = {k: v for k, v in info.items() if k not in ('features', 'tie_break')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), policies=POLICIES,
               primary='B shifted IoU .75 others minus random, same-image diagnostic',
               rank_iou=.75, rank_by='sum of two other seeds TP gains', tie_break='uniform expectation',
               ap_tie_prefix=TIE_PREFIX, uses_same_image_truth=True)
    return reg, tasks, inputs, domain, old, choices, ref


def tie_weights(scores, weights):
    """Expected number of mixed copies under a uniform lottery at the boundary."""
    check(scores.shape == weights.shape and scores.ndim == 2 and scores.dtype.kind == 'i'
          and weights.dtype.kind in 'iu' and (weights >= 0).all(), 'Bad ranking arrays')
    n = scores.shape[1]
    check(n > 0 and n % 2 == 0 and (weights.sum(1) == n).all(), 'Bad copy count')
    order = np.argsort(scores, axis=1)[:, ::-1]
    cum = np.take_along_axis(weights, order, axis=1).cumsum(1)
    boundary = scores[np.arange(len(scores)), order[np.arange(len(scores)), (cum < n // 2).sum(1)]]
    high = weights * (scores > boundary[:, None])
    tied = weights * (scores == boundary[:, None])
    slots = n // 2 - high.sum(1).astype(np.int64)
    size = tied.sum(1)
    check(((slots > 0) & (slots <= size)).all(), 'Invalid tie')
    # Integer numerators avoid apparent TP or FP changes from summing repeated fractions.
    size = size.astype(np.int64)
    selected = high.astype(np.int64) * size[:, None] + tied.astype(np.int64) * slots[:, None]
    check(np.array_equal(selected.sum(1), size * (n // 2)), 'Invalid allocation')
    for j in br.AUDIT if len(weights) == ap.DRAWS + 1 else range(len(weights)):
        copies = sorted(np.repeat(scores[j], weights[j].astype(np.int64)), reverse=True)
        cut = copies[n // 2 - 1]
        check(cut == boundary[j] and copies.count(cut) == size[j]
              and copies[:n // 2].count(cut) == slots[j], 'Expanded lottery mismatch')
    meta = dict(boundary=int(boundary[0]), tied=int(size[0]), slots=int(slots[0]))
    return (selected, size), meta


def point_mask(scores, ids):
    check(len(scores) == len(ids) == len(set(ids)) and len(ids) % 2 == 0, 'Bad image IDs')
    keys = [hashlib.sha256((TIE_PREFIX + str(i)).encode()).hexdigest() for i in ids]
    order = np.lexsort((keys, -scores.astype(np.int64)))
    mask = np.zeros(len(ids), dtype=bool)
    mask[order[:len(ids) // 2]] = True
    return mask


def sign_table(others, own):
    key = (np.sign(others) + 1) * 3 + np.sign(own) + 1
    return np.bincount(key, minlength=9).reshape(3, 3).tolist()


def image_counts(streams, labels, weights):
    """Keep one copy per image. Its multiplicity enters the fit and the final aggregation."""
    n = len(labels)
    ranked = {k: br.cut.Ranked(rows) for k, rows in streams.items()}
    out = np.zeros((len(weights), 2, 2, n, 2), dtype=np.int32)
    thresholds = []
    audit = br.AUDIT if len(weights) == ap.DRAWS + 1 else range(len(weights))
    ids = sorted(streams[0, 0])
    for f in range(br.op.N_FOLDS):
        held = labels == f
        cuts = []
        for j, freq in enumerate(weights):
            train = freq * ~held
            check((freq * held).any() and train.any(), 'Empty fold')
            for u in range(2):
                cutoff = br.refit.refit(ranked[0, u], train)
                if not j:
                    cuts.append(cutoff)
                if cutoff is None:
                    continue
                for v in range(2):
                    r = ranked[v, u]
                    end = r.negative.searchsorted(-cutoff, side='right')
                    bins = np.bincount(2 * r.index[:end] + r.fp[:end], minlength=2 * n).reshape(n, 2)
                    out[j, v, u, held] = bins[held]
                    if j in audit:
                        for k in np.flatnonzero(held):
                            expected = [0, 0]
                            for score, kind, _ in streams[v, u][ids[k]][0]:
                                if br.op.errors.active(score, cutoff):
                                    expected[int(kind == 'fp')] += 1
                            check(out[j, v, u, k].tolist() == expected, 'Per-image count changed')
        thresholds.append(cuts)
    return out, thresholds


def aggregate(panel, copies):
    """Aggregate per-image TP/FP for a draw by view, keeping the same gate for both IoUs."""
    return np.einsum('dvuni,dvn->dvui', panel, copies, dtype=np.result_type(copies, np.int64))


def collect(pair, inputs, domain, old, weights, smoke):
    a, s, view = pair[0][0]
    check(view == 'native' and pair[1][0] == (a, s, 'shifted'), 'Unpaired views')
    _, _, ids, cats, gt, _, _, _, cuts, labels, _ = inputs
    labels = np.asarray(labels)
    check(ids == sorted(ids), 'Image order changed')
    images, totals, cache, engines = {}, {}, {}, {}
    for left, right in zip(*(gr.predictions(t, inputs, domain) for t in pair)):
        tag = left[0]
        check(tag == right[0], 'Unpaired precision')
        if tag == 'fp16':
            continue
        streams, locked = {}, []
        cache[tag] = [left[1], right[1]]
        for v, rows in enumerate(cache[tag]):
            score, hits = guard.band.score(rows, (ids, cats, gt), labels, cuts[a, s])
            check(abs(score - pair[v][-1][tag]['ap_pp']) <= 1e-9, 'Base AP changed')
            locked.append((weights @ hits.reshape(len(ids), -1)).reshape(len(weights), 2, 2))
            for u, overlap in enumerate(br.IOUS):
                streams[v, u] = br.bf.events(rows, ids, cats, gt, overlap)
                check(sorted(streams[v, u]) == ids, 'Missing events')
        panel, folds = image_counts(streams, labels, weights)
        engine = pair[0][4]['engine_sha256'] if tag == 'mixed' else pair[0][-1][tag]['engine_sha256']
        hist = old[a, s, tag]
        check(hist['folds'] == folds and hist['engine_sha256'] == engine, 'Threshold or engine changed')
        totals[tag] = aggregate(panel, weights[:, None, :])
        reference = np.stack([np.stack(locked, axis=1), totals[tag]], axis=3)
        check(np.array_equal(reference[0], hist['counts']), 'Historical point mismatch')
        if not smoke:
            check(br.bf.digest(reference) == hist['counts_sha256'], 'Historical count hash changed')
        engines[tag], images[tag] = engine, panel
    return totals, images['mixed'] - images['int8'], cache, engines


def excluded_score(gains, held):
    check(sorted(gains) == list(ap.SEEDS) and held in gains, 'Missing training seed')
    return sum(gains[s][:, :, 1, :, 0] for s in ap.SEEDS if s != held)


def allocate(gains, held, weights, ids):
    own = gains[held][:, :, 1, :, 0]
    other = excluded_score(gains, held)
    selected, optimal, masks, diagnostics = [], [], [], {}
    for v, name in enumerate(ap.VIEWS):
        chosen, left = tie_weights(other[:, v], weights)
        upper, right = tie_weights(own[:, v], weights)
        mask = point_mask(other[0, v], ids)
        check((other[0, v, mask] >= left['boundary']).all()
              and (other[0, v, ~mask] <= left['boundary']).all(), 'Point ranking changed')
        diagnostics[name] = dict(others=left, own=right, signs=sign_table(other[0, v], own[0, v]),
                                 ids_sha256=ap.digest(np.asarray(ids)[mask].tolist()))
        selected.append(chosen)
        optimal.append(upper)
        masks.append(mask)
    return combine(selected), combine(optimal), np.stack(masks), diagnostics


def combine(parts):
    return tuple(np.stack(values, 1) for values in zip(*parts))


def expected_gain(diff, lottery):
    numerator, denominator = lottery
    return aggregate(diff, numerator) / denominator[:, :, None, None]


def evaluate(role, tasks, inputs, domain, old, choices, ref, smoke=False):
    _, _, ids, cats, gt, weights, positives, _, cuts, labels, _ = inputs
    if smoke:
        weights, choices, positives = weights[br.AUDIT], choices[br.AUDIT], positives[br.AUDIT]
    panels = {}
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        if a == role:
            check(s not in panels, 'Duplicate training seed')
            panels[s] = collect(pair, inputs, domain, old, weights, smoke)
    gains = {s: panel[1] for s, panel in panels.items()}
    by_id = {iid: k for k, iid in enumerate(ids)}
    data, runs = {}, []
    for s in ap.SEEDS:
        totals, diff, cache, engines = panels[s]
        held, own, masks, details = allocate(gains, s, weights, ids)
        plain, mixed = totals['int8'], totals['mixed']
        sigma, rms = (plain + aggregate(diff, choices[:, :, k]) for k in range(2))
        cross = plain + expected_gain(diff, held)
        bound = plain + expected_gain(diff, own)
        out = np.stack([plain, mixed, sigma, rms, (plain + mixed) / 2, cross, bound], axis=3)
        check((out[..., 0] <= positives[:, None, None, None] + 1e-9).all()
              and (out >= -1e-9).all(), 'Invalid routed counts')
        check((out[:, :, 1, 2:6, 0] <= bound[:, :, 1, None, 0] + 1e-9).all(), 'Half-budget bound violated')
        prior = next(r for r in ref['runs'] if (r['role'], r['seed']) == (role, s))
        check(prior['engines'] == engines and np.array_equal(out[0, :, :, :5], prior['counts']),
              'Parent policies changed')
        actual = plain[0] + aggregate(diff[:1], masks[None])[0]
        check((actual[:, 1, 0] <= bound[0, :, 1, 0] + 1e-9).all(), 'Point bound violated')
        scores = []
        for v in range(2):
            rows = [row for tag in ('int8', 'mixed') for row in cache[tag][v]
                    if masks[v, by_id[row['image_id']]] == (tag == 'mixed')]
            scores.append(rank.routed_score(rows, masks[v], ids, cats, gt, labels, cuts[role, s], old,
                                            (role, s), actual[v]))
        data[role, s] = out
        runs.append(dict(role=role, seed=s, engines=engines, counts=out[0].tolist(),
                         diagnostics=details, point_counts=actual.tolist(), routed_ap_pp=scores))
    return data, runs


def summarize(data, positives, n):
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    results = {a: {} for a in ('B', 'F', 'B-F')}
    for left, right in PAIRS:
        delta = {}
        for a in ('B', 'F'):
            raw = sum(data[a, s][..., left, :] - data[a, s][..., right, :] for s in ap.SEEDS)
            delta[a] = raw / (len(ap.SEEDS) * denom[:, None, None, :])
        delta['B-F'] = delta['B'] - delta['F']
        for a, x in delta.items():
            key = POLICIES[left] + '_minus_' + POLICIES[right]
            results[a][key] = {v: [br.refit.interval(x[:, j, u]) for u in range(2)]
                               for j, v in enumerate(ap.VIEWS)}
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, choices, ref = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'two donor seeds, two views, 18 upstream engines')
        return
    data, runs = {}, []
    for role in ('B', 'F'):
        panel, rows = evaluate(role, tasks, inputs, domain, old, choices, ref)
        data.update(panel)
        runs.extend(rows)
        for s in ap.SEEDS:
            for v in ap.VIEWS:
                print('VERIFIED', phase, role, s, v, flush=True)
    check(len(data) == len(runs) == 6 and register(phase)[0] == reg, 'Changed ranking or inputs')
    check(rank.summarize(data, inputs[6], len(inputs[2])) == ref['results'], 'Parent intervals changed')
    guard.FREEZE(path, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs,
                   results=summarize(data, inputs[6], len(inputs[2])))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'SEED_{phase}.json', summary, action)
    print('AUDITED', phase, '24 streams, 2000 refits, 84 prior and 84 new contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('SEED' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    route_phase = rank.PLANS[PLANS[args.phase]]
    refit_phase = rank.route.PLANS[route_phase][0]
    guard_phase = gr.gf.PLANS[gr.PLANS[refit_phase][0]][0]
    dataset = ap.shift.plan(guard.PLANS[guard_phase][1])[0]
    if args.action == 'plan':
        print('SEED', dataset)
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
        print('FAILED', args.phase, 'SEED', flush=True)
        raise


if __name__ == '__main__':
    main()
