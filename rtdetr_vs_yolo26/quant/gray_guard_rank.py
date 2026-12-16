"""P12-3..5. Compare two label-free rankings at the same fixed half-batch budget."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_route as route
from quant.gray_report import check, read

gr, guard, ap, br = route.gr, route.guard, route.ap, route.br
PLANS = {'p123': 'p120', 'p124': 'p121', 'p125': 'p122'}
RULES = ('sigma', 'rms')
POLICIES = ['int8', 'mixed', *RULES, 'random']
PAIRS = [(3, 2), *((i, j) for i in (2, 3) for j in (4, 0, 1))]


def local_rms(pixels):
    x = np.asarray(pixels, dtype=np.float64)
    check(x.ndim == 2 and x.size >= 2 and min(x.shape) > 0 and np.isfinite(x).all(), 'Invalid grayscale')
    dx, dy = np.diff(x, axis=1), np.diff(x, axis=0)
    return float(np.sqrt(((dx * dx).sum() + (dy * dy).sum()) / (dx.size + dy.size)))


def quota(scores, ids, weights):
    """Choose exactly half of each resampled batch, including partial boundary multiplicities."""
    n = len(ids)
    check(n > 0 and n % 2 == 0 and len(set(ids)) == n and scores.shape == (n,)
          and np.isfinite(scores).all(), 'Invalid rank panel')
    check(weights.ndim == 2 and weights.shape[1] == n and weights.dtype.kind in 'iu'
          and (weights >= 0).all() and (weights.sum(1) == n).all(), 'Invalid batch weights')
    order = np.lexsort((ids, scores))
    copies = weights[:, order].astype(np.int64)
    before = copies.cumsum(1) - copies
    keep = np.empty_like(copies)
    keep[:, order] = np.minimum(copies, np.maximum(n // 2 - before, 0))
    check((keep.sum(1) == n // 2).all() and (keep <= weights).all(), 'Wrong quota')
    for k in br.AUDIT if len(weights) == ap.DRAWS + 1 else range(len(weights)):
        expanded = sorted((float(scores[i]), ids[i], i) for i, count in enumerate(weights[k])
                          for _ in range(int(count)))
        expected = np.bincount([i for _, _, i in expanded[:n // 2]], minlength=n)
        check(np.array_equal(keep[k], expected), 'Expanded ranking mismatch')
    return keep


def register(phase):
    parent = PLANS[phase]
    info, tasks, inputs, domain, old, _ = route.register(parent)
    root = common.ROOT / 'guard_route'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    path = root / f'ROUTE_{parent}.json'
    ref = read(path)
    check(ref['inputs_sha256'] == common.sha256(frozen) and all(ref[k] == v for k, v in info.items())
          and len(ref['runs']) == 6, 'Route registration mismatch')
    ids, weights = inputs[2], inputs[5]
    images = sorted(read(common.annotation_path('val'))['images'], key=lambda im: im['id'])
    check([im['id'] for im in images] == ids and (weights[0] == 1).all(), 'Wrong image order')
    features, choices = {}, []
    for v, folder in zip(ap.VIEWS, (common.DATA_ROOT, Path(domain['root']))):
        values = []
        for im in images:
            x = ap.shift.grayscale(folder / 'images/val' / im['file_name'], im)
            values.append((x.std(), local_rms(x.reshape(im['height'], im['width']))))
        selected, stats = [], {}
        for rule, scores in zip(RULES, np.asarray(values).T):
            digest = ap.digest(scores.tolist())
            if rule == 'sigma':
                check(digest == info['features'][v]['sigma_sha256'], 'Global contrast changed')
            keep = quota(scores, ids, weights)
            boundary = np.sort(scores)[len(ids) // 2 - 1]
            mask = keep[0].astype(bool)
            stats[rule] = dict(scores_sha256=digest, ids_sha256=ap.digest(np.asarray(ids)[mask].tolist()),
                               boundary=float(boundary), tied=int((scores == boundary).sum()),
                               tied_selected=int((mask & (scores == boundary)).sum()))
            selected.append(keep)
        stats['overlap'] = int((selected[0][0] * selected[1][0]).sum())
        features[v] = stats
        choices.append(np.stack(selected, axis=1))
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'point_sha256', 'folds_sha256',
                                 'draws', 'draws_sha256', 'seed', 'models', 'source_reports', 'seeds', 'ious')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), refit=info['parent'],
               refit_sha256=info['parent_sha256'], features=features, quota=len(ids) // 2,
               policies=POLICIES, audit_indices=list(ap.AUDIT), tie_break='image_id',
               primary='B shifted IoU .75 rms minus sigma, half batch, native refits')
    return reg, tasks, inputs, domain, old, np.stack(choices, axis=1)

def assignments(streams, labels, weights, choices):
    """Refit on every native training copy. Count full and selected held copies separately."""
    ranked = {k: br.cut.Ranked(rows) for k, rows in streams.items()}
    out = np.zeros((len(weights), 2, 2, 3, 2), dtype=np.int64)
    thresholds = []
    for f in range(br.op.N_FOLDS):
        fold = labels == f
        cuts = []
        for j, freq in enumerate(weights):
            held = freq * fold
            train = freq - held
            check(held.any() and train.any(), 'Empty fold')
            selected = choices[j] * fold
            for u in range(2):
                cutoff = br.refit.refit(ranked[0, u], train)
                if not j:
                    cuts.append(cutoff)
                for v in range(2):
                    stream = ranked[v, u]
                    for h, panel in enumerate((held, *selected[v])):
                        out[j, v, u, h] += br.refit.measure(stream, panel, cutoff)
        thresholds.append(cuts)
    return out, thresholds


def pool(plain, mixed):
    i, m = plain[..., 0, :], mixed[..., 0, :]
    # Subtract the selected copies from INT8 once and replace those copies with mixed predictions.
    routed = i[..., None, :] - plain[..., 1:, :] + mixed[..., 1:, :]
    return np.stack([i, m, routed[..., 0, :], routed[..., 1, :], (i + m) / 2], axis=3)


def routed_score(rows, mask, ids, cats, gt, labels, cuts, old, key, counts):
    score = guard.band.score(rows, (ids, cats, gt), labels, cuts)[0]
    for u, overlap in enumerate(br.IOUS):
        streams = br.bf.events(rows, ids, cats, gt, overlap)
        actual = [0, 0]
        for k, iid in enumerate(ids):
            precision = 'mixed' if mask[k] else 'int8'
            cutoff = old[(*key, precision)]['folds'][labels[k]][u]
            for value, kind, _ in streams[iid][0]:
                if br.op.errors.active(value, cutoff):
                    actual[int(kind == 'fp')] += 1
        check(counts[u].tolist() == actual, 'Routed replay failed')
    return score


def evaluate(pair, inputs, domain, old, choices, smoke=False):
    a, s, v = pair[0][0]
    check(v == 'native' and pair[1][0] == (a, s, 'shifted'), 'Unpaired views')
    _, _, ids, cats, gt, all_weights, positives, _, cuts, labels, _ = inputs
    labels = np.asarray(labels)
    weights = all_weights[br.AUDIT] if smoke else all_weights
    choices = choices[br.AUDIT] if smoke else choices
    check(choices.shape == (len(weights), 2, 2, len(ids)) and (choices >= 0).all()
          and (choices <= weights[:, None, None, :]).all()
          and (choices.sum(-1) == len(ids) // 2).all(), 'Invalid selections')
    masks = choices[0].astype(bool)
    by_id = {iid: k for k, iid in enumerate(ids)}
    data, engines = {}, {}
    routed = {rule: [[], []] for rule in RULES}
    for left, right in zip(*(gr.predictions(t, inputs, domain) for t in pair)):
        tag = left[0]
        check(tag == right[0], 'Unpaired precision')
        if tag == 'fp16':
            continue
        streams, locked = {}, []
        for v, (_, rows) in enumerate((left, right)):
            for h, rule in enumerate(RULES):
                selected = masks[v, h] if tag == 'mixed' else ~masks[v, h]
                routed[rule][v].extend(d for d in rows if selected[by_id[d['image_id']]])
            score, hits = guard.band.score(rows, (ids, cats, gt), labels, cuts[a, s])
            check(abs(score - pair[v][-1][tag]['ap_pp']) <= 1e-9, 'Base AP changed')
            locked.append((weights @ hits.reshape(len(ids), -1)).reshape(len(weights), 2, 2))
            for u, overlap in enumerate(br.IOUS):
                streams[v, u] = br.bf.events(rows, ids, cats, gt, overlap)
        counts, folds = assignments(streams, labels, weights, choices)
        hist = old[a, s, tag]
        engine = pair[0][4]['engine_sha256'] if tag == 'mixed' else pair[0][-1][tag]['engine_sha256']
        check(hist['folds'] == folds and hist['engine_sha256'] == engine, 'Threshold or engine changed')
        reference = np.stack([np.stack(locked, axis=1), counts[..., 0, :]], axis=3)
        if not smoke:
            check(br.bf.digest(reference) == hist['counts_sha256'], 'Historical refit draws changed')
        engines[tag] = engine
        data[tag] = counts
    out = pool(data['int8'], data['mixed'])
    expected = (positives[br.AUDIT] if smoke else positives)[:, None, None, None]
    check((out[..., 0] <= expected + 1e-10).all() and (out >= 0).all(), 'Invalid route counts')
    scores = {}
    for h, rule in enumerate(RULES):
        scores[rule] = [routed_score(rows, masks[v, h], ids, cats, gt, labels, cuts[a, s], old,
                                     (a, s), out[0, v, :, h + 2])
                        for v, rows in enumerate(routed[rule])]
    return out, dict(role=a, seed=s, engines=engines, counts=out[0].tolist(), routed_ap_pp=scores)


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
    reg, tasks, inputs, domain, old, choices = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'half budgets, two views, 18 upstream engines')
        return
    data, runs = {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        data[a, s], row = evaluate(pair, inputs, domain, old, choices)
        runs.append(row)
        for v in ap.VIEWS:
            print('VERIFIED', phase, a, s, v, flush=True)
    check(len(data) == len(runs) == 6 and register(phase)[0] == reg, 'Changed ranking or inputs')
    guard.FREEZE(path, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs,
                   results=summarize(data, inputs[6], len(inputs[2])))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'RANK_{phase}.json', summary, action)
    print('AUDITED', phase, '24 prediction streams, 2000 refits, 84 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('RANK' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(guard.PLANS[gr.gf.PLANS[gr.PLANS[route.PLANS[PLANS[args.phase]][0]][0]][0]][1])[0]
    if args.action == 'plan':
        print('RANK', dataset)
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
        print('FAILED', args.phase, 'RANK', flush=True)
        raise


if __name__ == '__main__':
    main()
