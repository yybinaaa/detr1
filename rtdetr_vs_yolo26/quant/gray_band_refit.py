"""P10-0..2. Refit thresholds on the native folds only, before and after contrast correction."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_band_froc as bf
from quant.gray_report import check, read

ap, band, bap, froc = bf.ap, bf.band, bf.bap, bf.froc
op, cut, refit = band.op, froc.cut, froc.refit
PLANS = {'p100': ('p93', 'p66'), 'p101': ('p94', 'p67'), 'p102': ('p95', 'p68')}
IOUS = bf.IOUS
POLICIES = ('base', 'locked', 'refitted')
PAIRS = {'total': (2, 0), 'refit': (2, 1), 'correction': (1, 0)}
AUDIT = [0] + [i + 1 for i in ap.AUDIT]


def register(phase):
    parent, reference = PLANS[phase]
    info, tasks, ids, cats, gt, weights, positives, _, runs = bf.register(parent)
    root = common.ROOT / 'band_froc'
    frozen = root / f'{parent}_inputs.json'
    bap.FREEZE(frozen, info, 'report')
    path = root / f'BFROC_{parent}.json'
    prior = read(path)
    check(all(prior[k] == v for k, v in info.items()) and prior['inputs_sha256'] == common.sha256(frozen)
          and len(prior['runs']) == 12, 'Changed paired FROC reference')
    native = read(common.ROOT / 'band' / f"BAND_{info['parent']}.json")
    pfile = common.ROOT / 'point' / f"POINT_{native['point']}.json"
    point = read(pfile)
    labels = cut.assignments(ids)[0]
    folds = [np.asarray(ids)[labels == f].tolist() for f in range(op.N_FOLDS)]
    baseline = common.ROOT / 'refit' / f'REFIT_{reference}.json'
    old = read(baseline)
    check(common.sha256(pfile) == native['point_sha256'] and native['gt'] == info['gt']
          and point['annotations_sha256'] == info['annotations_sha256']
          and point['folds_sha256'] == native['folds_sha256'] and len(point['runs']) == 30
          and all(run[v]['gt'] == info['gt'] for run in point['runs'] for v in ap.VIEWS)
          and old['folds_sha256'] == native['folds_sha256'] == ap.digest(folds)
          and old['draws_sha256'] == info['draws_sha256'] and old['iou'] == IOUS[0]
          and old['fp_budget_per_image'] == op.FP_PER_IMAGE and old['policies'][0] == 'locked'
          and old['inputs_sha256'] == common.sha256(baseline.with_name(f'{reference}_inputs.json')),
          'Changed original refit or folds')
    points = {(r['role'], r['seed'], r['precision']): r for r in point['runs']}
    reg = {k: v for k, v in info.items() if k not in ('primary', 'caps', 'budgets', 'phase',
                                                      'reference', 'reference_sha256')}
    reg.update(phase=phase, paired=parent, paired_sha256=common.sha256(path),
               reference=reference, reference_sha256=common.sha256(baseline),
               point=native['point'], point_sha256=common.sha256(pfile),
               folds_sha256=ap.digest(folds), fold_seed=op.FOLD_SEED, fp_budget_per_image=op.FP_PER_IMAGE,
               policies=list(POLICIES), fit_view='native', fit_per_precision=True, fit_per_iou=True,
               primary='B INT8 shifted IoU .75 corrected and refitted minus uncorrected and fitted')
    return reg, tasks, ids, cats, gt, weights, positives, labels, runs, points, old['cache_sha256']


def streams_for(task, inputs):
    reg, _, ids, cats, gt, _, _, _, runs, _, _ = inputs
    job, archive, binding, changed, part, _, _ = task
    key, path, sha, engine, _ = job
    view = key[-1]
    original = read(path)
    ap.verify_prediction(original, ids, key[2], engine, None if view == 'native' else reg['target'])
    check(common.sha256(path) == sha and runs[key[:3]]['engine_sha256'] == engine
          and runs[key[:3]]['predictions_sha256'][ap.VIEWS.index(view)] == sha, 'Wrong reference')
    with gzip.open(archive, 'rt', encoding='utf8') as f:
        replacements, timing = band.checked_packet(json.load(f), changed, binding, cats)
    check(common.sha256(archive) == part['cache_sha256'] and timing == part['changed_image_median_ms'],
          'Changed input correction')
    source = original['results']
    corrected = band.substitute(source, ids, replacements)
    return {(ap.VIEWS.index(view), c, u): bf.events(rows, ids, cats, gt, overlap)
            for c, rows in enumerate((source, corrected)) for u, overlap in enumerate(IOUS)}


def compute(streams, labels, weights):
    """Fit native cutoffs only. An image's copies always stay in its original fold."""
    ranked = {key: cut.Ranked(rows) for key, rows in streams.items()}
    counts = np.zeros((len(weights), 3, 2, 2, 2), dtype=np.int64)
    masks = [labels == f for f in range(op.N_FOLDS)]
    for j, freq in enumerate(weights):
        for mask in masks:
            held = freq * mask
            train = freq - held
            for u in range(2):
                before, after = [refit.refit(ranked[0, c, u], train) for c in range(2)]
                for p, (c, threshold) in enumerate(((0, before), (1, before), (1, after))):
                    for v in range(2):
                        counts[j, p, v, u] += refit.measure(ranked[v, c, u], held, threshold)
    return counts


def replay(streams, labels, weights):
    """Reconstruct score groups and repeat images literally, without Ranked or multiplicity sums."""
    ids = sorted(streams[0, 0, 0])
    check(all(sorted(x) == ids for x in streams.values()) and len(ids) == len(labels), 'Unpaired images')
    counts = np.zeros((len(weights), 3, 2, 2, 2), dtype=np.int64)
    cutoffs = []
    for j, freq in enumerate(weights):
        split = [[i for i, label, n in zip(ids, labels, freq) if label == f for _ in range(n)]
                 for f in range(op.N_FOLDS)]
        for f, held in enumerate(split):
            train = [i for k, fold in enumerate(split) if k != f for i in fold]
            check(held and train and not set(train).intersection(held), 'Leaking or empty fold')
            values = []
            for u in range(2):
                pair = []
                for c in range(2):
                    fit = [(s, status) for i in train for s, status, _ in streams[0, c, u][i][0]]
                    threshold = op.errors.budget_threshold(fit, len(train) * op.FP_PER_IMAGE)
                    check(sum(t == 'fp' and op.errors.active(s, threshold) for s, t in fit)
                          <= len(train) * op.FP_PER_IMAGE, 'Exceeded native fitting budget')
                    pair.append(threshold)
                values.append(pair)
                for v in range(2):
                    for p in range(3):
                        held_rows = streams[v, int(p > 0), u]
                        for i in held:
                            for score, status, _ in held_rows[i][0]:
                                if op.errors.active(score, pair[int(p == 2)]):
                                    counts[j, p, v, u, int(status == 'fp')] += 1
            if not j:
                cutoffs.append(values)
    return counts, cutoffs


def verify(task_pair, inputs, counts, thresholds, indices):
    reg, _, _, _, _, _, positives, _, _, points, hashes = inputs
    key = task_pair[0][0][0][:3]
    point = points[key]
    check(point['engine_sha256'] == task_pair[0][0][3] == task_pair[1][0][3]
          and [row[0][0] for row in thresholds] == [fold['cutoff'] for fold in point['folds']],
          'Changed native operating point')
    check(counts.shape == (len(indices), 3, 2, 2, 2) and counts.dtype == np.int64
          and np.all(counts >= 0) and np.all(counts[..., 0] <= positives[indices, None, None, None]),
          'Invalid TP or FP counts')
    for v, view in enumerate(ap.VIEWS):
        check(counts[0, 0, v, 0].tolist() == [point[view]['tp'], point[view]['fp']], 'Changed P6-0..2 counts')
        if key[2] == 'fp16':
            part = task_pair[v][4]
            check(counts[0, 0, v, 0].tolist() == part['before'][0]
                  and counts[0, 1, v, 0].tolist() == part['after'][0], 'Changed FP16 correction')
    name = '_'.join(map(str, (reg['reference'], *key))) + '.npz'
    original = common.ROOT / 'refit' / 'runs' / name
    check(common.sha256(original) == hashes[name], 'Changed original resampling cache')
    with np.load(original, allow_pickle=False) as z:
        check(np.array_equal(counts[:, 0, :, 0], z['counts'][indices, 0]), 'Changed P6-6..8 draws')


def evaluate(pair, inputs, action):
    reg, _, _, _, _, weights, _, labels = inputs[:8]
    key = pair[0][0][0][:3]
    check([x[0][0] for x in pair] == [(*key, v) for v in ap.VIEWS], 'Unpaired model')
    streams = {k: v for task in pair for k, v in streams_for(task, inputs).items()}
    expected, thresholds = replay(streams, labels, weights[AUDIT])
    if action == 'smoke':
        actual = compute(streams, labels, weights[AUDIT])
        check(np.array_equal(actual, expected), 'Smoke replay mismatch')
        verify(pair, inputs, actual, thresholds, AUDIT)
        return
    binding = ap.digest([reg, key, [[task[0][2], task[0][3], task[4]['cache_sha256']] for task in pair]])
    path = common.ROOT / 'runs' / ('_'.join(map(str, (reg['phase'], *key))) + '.npz')
    check(not path.is_symlink() and not path.parent.is_symlink(), 'Linked cache')
    indices = np.arange(len(weights))
    if action == 'run' and not path.exists():
        values = compute(streams, labels, weights)
        verify(pair, inputs, values, thresholds, indices)
        check(np.array_equal(values[AUDIT], expected), 'Invalid new cache')
        check(shutil.disk_usage(path.parent).free >= 16 * 2**30 + 2**20, 'Low disk space')
        with path.open('xb') as f:
            np.savez_compressed(f, binding=binding, counts=values, sha256=bf.digest(values))
    with np.load(path, allow_pickle=False) as z:
        values = z['counts']
        check(z['binding'].item() == binding and z['sha256'].item() == bf.digest(values)
              and np.array_equal(values[AUDIT], expected), 'Invalid cache or failed scalar replay')
    verify(pair, inputs, values, thresholds, indices)
    return values, thresholds, common.sha256(path)


def summarize(data, weights, positives):
    denom = np.stack((positives / 100., weights.sum(1)), axis=1)
    rates = {}
    for role in band.ROLES:
        for tag in ap.TAGS:
            total = sum(data[role, s, tag] for s in ap.SEEDS)
            rates[role, tag] = total / (len(ap.SEEDS) * denom[:, None, None, None, :])
        rates[role, 'gap'] = rates[role, 'int8'] - rates[role, 'fp16']
    for tag in (*ap.TAGS, 'gap'):
        rates['B-F', tag] = rates['B', tag] - rates['F', tag]
    results = {}
    for (role, tag), value in rates.items():
        diffs = {name: value[:, i] - value[:, j] for name, (i, j) in PAIRS.items()}
        check(np.allclose(diffs['refit'] + diffs['correction'], diffs['total'], rtol=0, atol=1e-10),
              'Invalid policy differences')
        results.setdefault(role, {})[tag] = {
            view: {name: [refit.interval(delta[:, v, u]) for u in range(2)] for name, delta in diffs.items()}
            for v, view in enumerate(ap.VIEWS)}
    return results


def process(phase, action, seal):
    inputs = register(phase)
    reg, tasks, _, _, _, weights, positives = inputs[:7]
    frozen = common.ROOT / f'{phase}_inputs.json'
    bap.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(tasks), 'streams, native folds only')
        return
    data, runs = {}, []
    for pair in zip(tasks[::2], tasks[1::2]):
        key = pair[0][0][0][:3]
        counts, thresholds, sha = evaluate(pair, inputs, action)
        data[key] = counts
        runs.append(dict(role=key[0], seed=key[1], precision=key[2], engine_sha256=pair[0][0][3],
                         folds=thresholds, cache_sha256=sha, counts_sha256=bf.digest(counts),
                         counts=counts[0].tolist()))
        for view in ap.VIEWS:
            print('VERIFIED', phase, *key, view, flush=True)
    check(len(data) == 12 and register(phase)[:2] == (reg, tasks), 'Incomplete or changed inputs')
    bap.FREEZE(frozen, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), runs=runs,
                   results=summarize(data, weights, positives))
    if action == 'run':
        check(shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 2**20, 'Low disk space')
    bap.FREEZE(common.ROOT / f'BREF_{phase}.json', summary, action)
    print('AUDITED', phase, '24 streams, 2000 native refits, 108 paired intervals', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('BREF' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(ap.PLANS[bap.PLANS[bf.PLANS[PLANS[args.phase][0]][0]][1]])[0]
    if args.action == 'plan':
        print('BREF', dataset)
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
        print('FAILED', args.phase, 'BREF', flush=True)
        raise


if __name__ == '__main__':
    main()
