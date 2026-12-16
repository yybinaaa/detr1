"""P11-6..8. Native-only cross-fitted cutoffs for mixed and ordinary validation predictions."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_band_refit as br, gray_guard_froc as gf
from quant.gray_report import check, read

guard, gap, ap = gf.guard, gf.gap, gf.ap
PLANS = {'p116': ('p113', 'p100'), 'p117': ('p114', 'p101'), 'p118': ('p115', 'p102')}


def cache_path(phase, key):
    return common.ROOT / 'band_refit' / 'runs' / ('_'.join(map(str, (phase, *key))) + '.npz')


def register(phase):
    source, reference = PLANS[phase]
    # Reuse the registration only. No operating point comes from an empirical FROC curve.
    ref, inputs, domain = gf.register(source)[:3]
    root = common.ROOT / 'band_refit'
    path = root / f'BREF_{reference}.json'
    old = read(path)
    frozen = root / f'{reference}_inputs.json'
    check(old['inputs_sha256'] == common.sha256(frozen) and old['phase'] == reference
          and all(old[k] == v for k, v in read(frozen).items())
          and old['paired_sha256'] == ref['band_sha256'] and old['fit_view'] == 'native'
          and old['fit_per_precision'] and old['fit_per_iou'] and old['policies'] == list(br.POLICIES)
          and old['fold_seed'] == br.op.FOLD_SEED and old['fp_budget_per_image'] == br.op.FP_PER_IMAGE,
          'Wrong refit protocol')
    for field in ('point_sha256', 'folds_sha256', 'source_reports', 'draws_sha256', 'gt', 'ious', 'seeds'):
        check(old[field] == ref[field], 'Changed refit input: ' + field)
    prior = {(r['role'], r['seed'], r['precision']): r for r in old['runs']}
    check(len(prior) == len(old['runs']) == 12, 'Incomplete base panel')
    for key, r in prior.items():
        check(common.sha256(cache_path(reference, key)) == r['cache_sha256']
              and inputs[1][(*key, 'native')][0][3] == r['engine_sha256'], 'Control cache changed')
    binding, tasks = gap.panel(ref, *inputs[:2])
    reg = {k: v for k, v in ref.items() if k not in ('phase', 'primary', 'reference', 'reference_sha256',
                                                     'budgets', 'caps', 'fixed')}
    reg.update(phase=phase, parent_sha256=binding, reference=reference, reference_sha256=common.sha256(path),
               fold_seed=br.op.FOLD_SEED, fp_budget_per_image=br.op.FP_PER_IMAGE, fit_view='native',
               policies=['locked_fp16_iou50', 'refitted'], fit_per_iou=True, fit_per_precision=True,
               primary='B shifted IoU .75 native refitted mixed minus native refitted INT8')
    return reg, tasks, inputs, domain, prior


def fit(streams, labels, weights):
    """Every copy of an image remains in its original fold for fitting and for evaluation."""
    ordered = {k: br.cut.Ranked(rows) for k, rows in streams.items()}
    out = np.zeros((len(weights), 2, 2, 2), dtype=np.int64)
    thresholds = []
    for fold in range(br.op.N_FOLDS):
        mask = labels == fold
        cuts = []
        for j, freq in enumerate(weights):
            held = freq * mask
            train = freq - held
            check(held.any() and train.any(), 'Empty fold')
            for u in range(2):
                cutoff = br.refit.refit(ordered[0, u], train)
                if j == 0:
                    cuts.append(cutoff)
                for v in range(2):
                    out[j, v, u] += br.refit.measure(ordered[v, u], held, cutoff)
        thresholds.append(cuts)
    return out, thresholds


def replay(streams, labels, weights):
    """Literal image duplication and tied-score grouping, independent of weighted ranks."""
    ids = sorted(streams[0, 0])
    check(len(ids) == len(labels) and all(sorted(rows) == ids for rows in streams.values()),
          'Unpaired images')
    result = np.zeros((len(weights), 2, 2, 2), dtype=np.int64)
    thresholds = []
    for j, freq in enumerate(weights):
        for fold in range(br.op.N_FOLDS):
            train = [i for i, f, n in zip(ids, labels, freq) if f != fold for _ in range(n)]
            held = [i for i, f, n in zip(ids, labels, freq) if f == fold for _ in range(n)]
            check(train and held and set(train).isdisjoint(held), 'Empty or leaking split')
            cuts = []
            for u in range(2):
                scores = [(s, kind) for i in train for s, kind, _ in streams[0, u][i][0]]
                cap = len(train) * br.op.FP_PER_IMAGE
                threshold = br.op.errors.budget_threshold(scores, cap)
                check(sum(t == 'fp' and br.op.errors.active(s, threshold) for s, t in scores) <= cap,
                      'Fitting cap exceeded')
                cuts.append(threshold)
                for v in range(2):
                    for i in held:
                        for s, kind, _ in streams[v, u][i][0]:
                            if br.op.errors.active(s, threshold):
                                result[j, v, u, int(kind == 'fp')] += 1
            if not j:
                thresholds.append(cuts)
    return result, thresholds


def predictions(task, inputs, domain):
    (a, s, v), controls, run, export, built, receipt = task
    base, _, ids = inputs[:3]
    target = domain if v == 'shifted' else None
    check([t[0][0] for t in controls] == [(a, s, tag, v) for tag in ap.TAGS], 'Unpaired precision')
    for t, entry in zip(ap.TAGS, controls):
        _, path, sha, engine, point = entry[0]
        item = receipt[t]
        check(common.sha256(path) == sha == item['predictions_sha256'] and engine == item['engine_sha256']
              and point == item['ap_pp'], 'Control changed')
        pred = read(path)
        ap.verify_prediction(pred, ids, t, engine, target['domain'] if target else None)
        yield t, pred['results']
    rows, mixed = guard.inference(run, export, built, target, ids, base['protocol'], 'report')
    check(receipt['mixed'] == dict(mixed, counts=receipt['mixed']['counts']), 'Mixed prediction changed')
    yield 'mixed', rows


def verify_control(key, reg, meta, counts, folds):
    path = cache_path(reg['reference'], key)
    check(common.sha256(path) == meta['cache_sha256'] and folds == [[p[0] for p in f] for f in meta['folds']],
          'Ordinary threshold mismatch')
    with np.load(path, allow_pickle=False) as cache:
        old = cache['counts']
        check(br.bf.digest(old) == meta['counts_sha256'] == cache['sha256'].item()
              and np.array_equal(old[:, 0], counts), 'Ordinary refits changed')


def precision_streams(pair, inputs, domain):
    """Yield the same validated prediction events for each native-only cutoff policy."""
    a, s, view = pair[0][0]
    check(view == 'native' and pair[1][0] == (a, s, 'shifted')
          and pair[0][4]['engine_sha256'] == pair[1][4]['engine_sha256'], 'Unpaired views')
    _, _, ids, cats, gt, weights, positives, _, cuts, labels, _ = inputs
    labels = np.asarray(labels)
    for left, right in zip(*(predictions(t, inputs, domain) for t in pair)):
        tag = left[0]
        check(tag == right[0], 'Unpaired streams')
        streams, locked = {}, []
        for v, (_, rows) in enumerate((left, right)):
            point, hits = guard.band.score(rows, (ids, cats, gt), labels, cuts[a, s])
            exp = pair[v][-1][tag]
            check(abs(point - exp['ap_pp']) <= 1e-9
                  and np.array_equal(hits.sum(0), np.asarray(exp['counts'])[:, 2:]), 'Locked point changed')
            locked.append((weights @ hits.reshape(len(ids), -1)).reshape(len(weights), 2, 2))
            for u, overlap in enumerate(br.IOUS):
                streams[v, u] = br.bf.events(rows, ids, cats, gt, overlap)
        yield tag, streams, np.stack(locked, axis=1)


def evaluate(pair, inputs, domain, reg, prior, smoke=False):
    a, s, _ = pair[0][0]
    weights, positives, labels = inputs[5], inputs[6], np.asarray(inputs[9])
    samples, rows_out = {}, []
    for tag, streams, locked in precision_streams(pair, inputs, domain):
        key = a, s, tag
        audit, cuts_ref = replay(streams, labels, weights[br.AUDIT])
        values, folds = fit(streams, labels, weights[br.AUDIT] if smoke else weights)
        check(folds == cuts_ref and np.array_equal(values if smoke else values[br.AUDIT], audit),
              'Native fold replay failed')
        if smoke:
            continue
        check(np.all(values >= 0) and np.all(values[..., 0] <= positives[:, None, None]), 'Bad counts')
        if tag != 'mixed':
            verify_control(key, reg, prior[key], values, folds)
        counts = np.stack([locked, values], axis=3)
        samples[key] = counts
        engine = pair[0][4]['engine_sha256'] if tag == 'mixed' else prior[key]['engine_sha256']
        rows_out.append(dict(role=a, seed=s, precision=tag, engine_sha256=engine, folds=folds,
                             counts_sha256=br.bf.digest(counts), counts=counts[0].tolist()))
    if not smoke:
        check(len(samples) == 3, 'Incomplete refitted panel')
    return samples, rows_out


def summarize(data, positives, n):
    # Last axis before TP/FP is locked, refitted, then their paired difference.
    expanded = {k: np.concatenate((x, x[..., 1:2, :] - x[..., :1, :]), axis=3) for k, x in data.items()}
    denom = np.column_stack((positives / 100., np.full(len(positives), n)))
    results = {a: {} for a in (*gap.ROLES, 'B-F')}
    for name, (p, q) in gap.PAIRS.items():
        changes = {}
        for a in gap.ROLES:
            diff = sum(expanded[a, s, p] - expanded[a, s, q] for s in ap.SEEDS)
            changes[a] = diff / (len(ap.SEEDS) * denom[:, None, None, None, :])
        changes['B-F'] = changes['B'] - changes['F']
        for role, x in changes.items():
            results[role][name] = {v: [[br.refit.interval(x[:, j, u, k]) for k in range(3)]
                                        for u in range(2)] for j, v in enumerate(ap.VIEWS)}
    return results


def process(phase, action, seal):
    reg, tasks, inputs, domain, prior = register(phase)
    path = common.ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        guard.space()
    guard.FREEZE(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, '18 engines, 12 ordinary caches, original folds')
        return
    data, runs = {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        panel, rows = evaluate(pair, inputs, domain, reg, prior)
        data.update(panel)
        runs.extend(rows)
        for key in panel:
            for v in ap.VIEWS:
                print('VERIFIED', phase, *key, v, flush=True)
    check(len(data) == len(runs) == 18 and register(phase)[0] == reg, 'Incomplete or changed inputs')
    guard.FREEZE(path, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(path), runs=runs,
                   results=summarize(data, inputs[6], len(inputs[2])))
    if action == 'run':
        guard.space()
    guard.FREEZE(common.ROOT / f'GREF_{phase}.json', summary, action)
    print('AUDITED', phase, '36 streams, 180 cutoffs, 2000 refits, 108 contrasts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('GREF' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(guard.PLANS[gf.PLANS[PLANS[args.phase][0]][0]][1])[0]
    if args.action == 'plan':
        print('GREF', dataset)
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
        print('FAILED', args.phase, 'GREF', flush=True)
        raise


if __name__ == '__main__':
    main()
