"""P12-0..2. Route once by image contrast, with a rate-matched random assignment control."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_guard_refit as gr
from quant.gray_report import check, read

guard, ap, br = gr.guard, gr.ap, gr.br
PLANS = {'p120': ('p116', 'p86'), 'p121': ('p117', 'p87'), 'p122': ('p118', 'p88')}
POLICIES = ['int8', 'mixed', 'route', 'random_expectation']


def choose(sigma, low):
    check(np.isfinite(low) and low > 0 and np.isfinite(sigma).all() and (sigma >= 0).all(),
          'Invalid contrast')
    return (sigma > 0) & (sigma < low)


def register(phase):
    parent, band = PLANS[phase]
    info, tasks, inputs, domain, _ = gr.register(parent)
    root = common.ROOT / 'guard_refit'
    frozen = root / f'{parent}_inputs.json'
    guard.FREEZE(frozen, info, 'report')
    path = root / f'GREF_{parent}.json'
    summary = read(path)
    old = {(r['role'], r['seed'], r['precision']): r for r in summary['runs']}
    check(summary['inputs_sha256'] == common.sha256(frozen) and all(summary[k] == v for k, v in info.items())
          and len(old) == len(summary['runs']) == 18, 'Incomplete refits')
    src = common.ROOT / 'band' / f'BAND_{band}.json'
    data = read(src)
    ids = inputs[2]
    train = data['train']
    check(data['phase'] == band and data['source_reports'] == info['source_reports']
          and data['quantiles'] == [.1, .9] and train == guard.band.training_band(), 'Training range changed')
    images = sorted(read(common.annotation_path('val'))['images'], key=lambda x: x['id'])
    check([im['id'] for im in images] == ids, 'Validation image order')
    masks, features = [], {}
    for v, folder in zip(ap.VIEWS, (common.DATA_ROOT, Path(domain['root']))):
        sigma = np.array([ap.shift.grayscale(folder / 'images/val' / im['file_name'], im).std()
                          for im in images], dtype=np.float64)
        mask = choose(sigma, train['band'][0])
        check(int(mask.sum()) == data['profile'][v]['raised'], 'Affected images changed')
        masks.append(mask)
        features[v] = dict(mixed=int(mask.sum()), sigma_sha256=ap.digest(sigma.tolist()),
                           ids_sha256=ap.digest(np.asarray(ids)[mask].tolist()))
    reg = {k: info[k] for k in ('dataset', 'target', 'split', 'images', 'gt', 'point_sha256', 'folds_sha256',
                                 'draws', 'draws_sha256', 'seed', 'models', 'source_reports', 'seeds', 'ious')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), band=band,
               band_sha256=common.sha256(src), train=train, features=features, policies=POLICIES,
               primary='B shifted IoU .75 route minus matched random expectation, native refits')
    return reg, tasks, inputs, domain, old, np.stack(masks)


def assignments(streams, labels, weights, masks, precision):
    """Train on all native fitting images. Restrict only held-out evaluation by the gate."""
    ranked = {k: br.cut.Ranked(rows) for k, rows in streams.items()}
    out = np.zeros((len(weights), 2, 2, 2, 2), dtype=np.int64)
    selected = masks if precision == 'mixed' else ~masks
    thresholds = []
    for f in range(br.op.N_FOLDS):
        fold = labels == f
        cuts = []
        for j, freq in enumerate(weights):
            held = freq * fold
            train = freq - held
            check(held.any() and train.any(), 'Empty fold')
            for u in range(2):
                cutoff = br.refit.refit(ranked[0, u], train)
                if not j:
                    cuts.append(cutoff)
                for v in range(2):
                    stream = ranked[v, u]
                    out[j, v, u, 0] += br.refit.measure(stream, held, cutoff)
                    out[j, v, u, 1] += br.refit.measure(stream, held * selected[v], cutoff)
        thresholds.append(cuts)
    return out, thresholds


def pool(plain, mixed, rates):
    """The control samples without preference at the same fraction within each view and draw."""
    check(plain.shape == mixed.shape and rates.shape == plain.shape[:2] and np.all((0 <= rates) & (rates <= 1)),
          'Unpaired route')
    i, m = plain[..., 0, :], mixed[..., 0, :]
    gate = plain[..., 1, :] + mixed[..., 1, :]
    random = i + rates[:, :, None, None] * (m - i)
    for value, baseline in ((0, i), (1, m)):
        check(np.array_equal(gate[rates == value], baseline[rates == value]), 'Degenerate gate changed counts')
    return np.stack([i, m, gate, random], axis=3)


def evaluate(pair, inputs, domain, old, masks, smoke=False):
    a, s, v = pair[0][0]
    check(v == 'native' and pair[1][0] == (a, s, 'shifted'), 'Unpaired views')
    _, _, ids, cats, gt, all_weights, positives, _, cuts, labels, _ = inputs
    labels = np.asarray(labels)
    weights = all_weights[br.AUDIT] if smoke else all_weights
    rates = (weights @ masks.T.astype(np.int64)) / len(ids)
    by_id = {iid: k for k, iid in enumerate(ids)}
    data, engines = {}, {}
    routed = [[], []]
    for left, right in zip(*(gr.predictions(t, inputs, domain) for t in pair)):
        tag = left[0]
        check(tag == right[0], 'Unpaired precision')
        if tag == 'fp16':
            continue
        streams, locked = {}, []
        for v, (_, rows) in enumerate((left, right)):
            selected = masks[v] if tag == 'mixed' else ~masks[v]
            routed[v].extend(d for d in rows if selected[by_id[d['image_id']]])
            score, hits = guard.band.score(rows, (ids, cats, gt), labels, cuts[a, s])
            check(abs(score - pair[v][-1][tag]['ap_pp']) <= 1e-9, 'Base AP changed')
            locked.append((weights @ hits.reshape(len(ids), -1)).reshape(len(weights), 2, 2))
            for u, overlap in enumerate(br.IOUS):
                streams[v, u] = br.bf.events(rows, ids, cats, gt, overlap)
        counts, folds = assignments(streams, labels, weights, masks, tag)
        hist = old[a, s, tag]
        engine = pair[0][4]['engine_sha256'] if tag == 'mixed' else pair[0][-1][tag]['engine_sha256']
        check(hist['folds'] == folds and hist['engine_sha256'] == engine, 'Threshold or engine changed')
        reference = np.stack([np.stack(locked, axis=1), counts[..., 0, :]], axis=3)
        if not smoke:
            check(br.bf.digest(reference) == hist['counts_sha256'], 'Historical refit draws changed')
        engines[tag] = engine
        data[tag] = counts
    out = pool(data['int8'], data['mixed'], rates)
    expected = (positives[br.AUDIT] if smoke else positives)[:, None, None, None]
    check((out[..., 0] <= expected + 1e-10).all() and (out >= 0).all(), 'Invalid route counts')
    scores, streams = [], {}
    for v, rows in enumerate(routed):
        scores.append(guard.band.score(rows, (ids, cats, gt), labels, cuts[a, s])[0])
        for u, overlap in enumerate(br.IOUS):
            streams[v, u] = br.bf.events(rows, ids, cats, gt, overlap)
    # Replay held images directly with engine-specific thresholds from their own fitting folds.
    for v in range(2):
        for u in range(2):
            actual = [0, 0]
            for k, iid in enumerate(ids):
                t = 'mixed' if masks[v, k] else 'int8'
                cutoff = old[a, s, t]['folds'][labels[k]][u]
                for score, kind, _ in streams[v, u][iid][0]:
                    if br.op.errors.active(score, cutoff):
                        actual[int(kind == 'fp')] += 1
            check(out[0, v, u, 2].tolist() == actual, 'Routed replay failed')
    return out, dict(role=a, seed=s, engines=engines, counts=out[0].tolist(), routed_ap_pp=scores)


def summarize(data, positives, n):
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    results = {a: {} for a in ('B', 'F', 'B-F')}
    for h in (0, 1, 3):
        delta = {}
        for a in ('B', 'F'):
            raw = sum(data[a, s][..., 2, :] - data[a, s][..., h, :] for s in ap.SEEDS)
            delta[a] = raw / (len(ap.SEEDS) * denom[:, None, None, :])
        delta['B-F'] = delta['B'] - delta['F']
        for a, x in delta.items():
            results[a][POLICIES[h]] = {v: [br.refit.interval(x[:, j, u]) for u in range(2)]
                                      for j, v in enumerate(ap.VIEWS)}
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, old, masks = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'training bands, two views, 18 upstream engines')
        return
    data, runs = {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        a, s, _ = pair[0][0]
        data[a, s], row = evaluate(pair, inputs, domain, old, masks)
        runs.append(row)
        for v in ap.VIEWS:
            print('VERIFIED', phase, a, s, v, flush=True)
    check(len(data) == len(runs) == 6 and register(phase)[0] == reg, 'Changed route or inputs')
    guard.FREEZE(path, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs,
                   results=summarize(data, inputs[6], len(inputs[2])))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'ROUTE_{phase}.json', summary, action)
    print('AUDITED', phase, '24 prediction streams, 2000 refits, 36 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('ROUTE' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(guard.PLANS[gr.gf.PLANS[gr.PLANS[PLANS[args.phase][0]][0]][0]][1])[0]
    if args.action == 'plan':
        print('ROUTE', dataset)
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
        print('FAILED', args.phase, 'ROUTE', flush=True)
        raise


if __name__ == '__main__':
    main()
