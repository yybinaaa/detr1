"""P6-6..8. Refit validation thresholds for every paired image bootstrap sample."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_cutoff_transfer as cut
from quant.gray_report import check, read

op = cut.op
ap = op.ap
PLANS = dict(zip(('p66', 'p67', 'p68'), ('p63', 'p64', 'p65')))


def weights_for(n, labels):
    draws = ap.indices(n)
    multiplicities = np.array([np.bincount(row, minlength=n) for row in draws], dtype=np.int32)
    check(all(np.all(multiplicities[:, labels == f].sum(axis=1) > 0) for f in range(op.N_FOLDS)),
          'Empty held-out fold')
    return np.vstack((np.ones(n, dtype=np.int32), multiplicities))


def register(phase):
    parent = PLANS[phase]
    reg, jobs, truth, folds, labels, original = cut.register(parent)
    root = common.ROOT / 'policy'
    ap.shift.gs.tf.freeze(root / f'{parent}_inputs.json', reg, 'report')
    path = root / f'CUT_{parent}.json'
    prev = read(path)
    check(all(prev[key] == val for key, val in reg.items())
          and prev['inputs_sha256'] == common.sha256(root / f'{parent}_inputs.json')
          and len(prev['runs']) == 30, 'Wrong cutoff analysis')
    n = reg['images']
    draws_sha = hashlib.sha256(ap.indices(n).astype('<i4').tobytes()).hexdigest()
    prior = read(common.ROOT / 'bootstrap' / f'{op.PLANS[reg["parent"]]}_inputs.json')
    check(draws_sha == prior['draws_sha256'] and prior['draws'] == ap.DRAWS, 'Changed paired draws')
    manifest = dict(phase=phase, parent=parent, parent_sha256=common.sha256(path), dataset=reg['dataset'],
                    target=reg['target'], images=n, seeds=reg['seeds'], models=reg['models'], split='val',
                    policies=list(cut.POLICIES), fold_seed=op.FOLD_SEED, folds_sha256=ap.digest(folds),
                    generator='PCG64', seed=ap.RNG_SEED, draws=ap.DRAWS, draws_sha256=draws_sha,
                    audit_indices=list(ap.AUDIT), iou=op.IOU, fp_budget_per_image=op.FP_PER_IMAGE)
    return manifest, jobs, truth, labels[0], original, prev


def refit(ranked, train):
    """An integer weight copies the whole image, including every tied score."""
    cap = int(train.sum()) * op.FP_PER_IMAGE
    cumulative = np.cumsum(train[ranked.false_images], dtype=np.int64)
    k = cumulative.searchsorted(cap, side='right')
    end = len(ranked.index) if k == len(cumulative) else int(
        ranked.negative.searchsorted(-ranked.false_scores[k], side='left'))
    while end and not train[ranked.index[end - 1]]:
        end -= 1
    return float(ranked.scores[end - 1]) if end else None


def measure(ranked, held, cutoff):
    if cutoff is None:
        return 0, 0
    end = ranked.negative.searchsorted(-cutoff, side='right')
    weights = held[ranked.index[:end]]
    fp = int(weights[ranked.fp[:end]].sum())
    return int(weights.sum()) - fp, fp


def compute(streams, labels, weights):
    counts = np.zeros((len(weights), 3, 2, 2), dtype=np.int64)
    masks = [labels == f for f in range(op.N_FOLDS)]
    for j, freq in enumerate(weights):
        for mask in masks:
            held = freq * mask
            train = freq - held
            cuts = [refit(stream, train) for stream in streams]
            for i, pair in enumerate(cut.policies(*cuts)):
                for v, cutoff in enumerate(pair):
                    counts[j, i, v] += measure(streams[v], held, cutoff)
    return counts


def cached(path, streams, labels, weights, binding, action):
    check(not path.is_symlink() and not path.parent.is_symlink(), 'Linked cache')
    if not path.exists() and action == 'run':
        check(shutil.disk_usage(path.parent).free >= 16 * 2**30 + 2**20, 'Low disk space')
        counts = compute(streams, labels, weights)
        with path.open('xb') as f:
            np.savez_compressed(f, counts=counts, binding=binding,
                                sha256=hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest())
    with np.load(path, allow_pickle=False) as saved:
        counts = saved['counts']
        check(saved['binding'].item() == binding and counts.shape == (ap.DRAWS + 1, 3, 2, 2)
              and counts.dtype == np.int64 and np.all(counts >= 0)
              and saved['sha256'].item() == hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest(),
              'Changed or incomplete draw counts')
    audit = [0] + [i + 1 for i in ap.AUDIT]
    check(np.array_equal(compute(streams, labels, weights[audit]), counts[audit]), 'Failed draw replay')
    check(np.array_equal(counts[:, 0, 0], counts[:, 2, 0])
          and np.all(counts[:, 1] <= np.minimum(counts[:, 0], counts[:, 2])), 'Inconsistent policy counts')
    return counts


def interval(series):
    check(series.shape == (ap.DRAWS + 1, 2) and np.isfinite(series).all(), 'Incomplete rates')
    return dict(point=series[0].tolist(), percentile_95=np.quantile(series[1:], [.025, .975], axis=0).tolist())


def summarize(data, denominators):
    # Sum paired counts within each resample before taking differences of rates.
    result = {}
    for tag in ap.TAGS:
        result[tag] = {}
        for role in ap.ROLES:
            raw = np.stack([data[role, seed, tag] for seed in ap.SEEDS])
            rate = raw.sum(axis=0) / (len(ap.SEEDS) * denominators[:, None, None, :])
            by_view = {}
            for v, view in enumerate(cut.VIEWS):
                by_view[view] = {}
                for i, policy in enumerate(cut.POLICIES):
                    delta = rate[:, i, v] - rate[:, 0, v]
                    single = raw[:, 0, i, v] / denominators[0]
                    base = raw[:, 0, 0, v] / denominators[0]
                    check(np.allclose((single - base).mean(0), delta[0], rtol=0, atol=1e-10),
                          'Unpaired seeds')
                    by_view[view][policy] = dict(value=interval(rate[:, i, v]), delta=interval(delta),
                                                 by_seed=single.tolist())
            result[tag][role] = by_view
    return result


def process(phase, action, seal):
    reg, jobs, truth, labels, original, prev = register(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    freeze = ap.shift.gs.tf.freeze
    freeze(frozen, reg, 'run' if seal else 'report')
    weights = weights_for(reg['images'], labels)
    images, cats, gt = truth
    totals = [sum(not (g.get('ignore') or g.get('iscrowd')) for c in cats for g in gt[c, i])
              for i in sorted(images)]
    positives = weights @ np.array(totals, dtype=np.int64)
    check(positives[0] == prev['gt'] and np.all(positives > 0), 'No effective positives')
    denominators = np.stack((positives / 100., weights.sum(axis=1)), axis=1)
    if action == 'check':
        print('CHECKED', phase, ap.DRAWS, 'paired draws, all folds populated')
        return
    data, hashes = {}, {}
    for a, b, ref, previous in zip(jobs[::2], jobs[1::2], original, prev['runs']):
        role, seed, tag, _ = a[0]
        key = (role, seed, tag)
        check(key == (previous['role'], previous['seed'], previous['precision'])
              and a[3] == previous['engine_sha256'] == b[3] == ref['engine_sha256'], 'Engine mismatch')
        streams = [cut.Ranked(op.events(job, truth, reg['target'])) for job in (a, b)]
        path = common.ROOT / 'runs' / f'{phase}_{role}_{seed}_{tag}.npz'
        binding = ap.digest([reg, key, a[2], b[2], a[3]])
        counts = cached(path, streams, labels, weights, binding, action)
        check(np.all(counts[:, :, :, 0] <= positives[:, None, None]), 'Too many TPs')
        expected = np.zeros((3, 2, 2), dtype=np.int64)
        for f in range(op.N_FOLDS):
            cuts = [stream.fit(labels, f) for stream in streams]
            check(cuts[0] == ref['folds'][f]['cutoff'], 'Changed native threshold')
            for j, pair in enumerate(cut.policies(*cuts)):
                for v, cutoff in enumerate(pair):
                    expected[j, v] += streams[v].count(labels, f, cutoff)
        check(np.array_equal(counts[0], expected) and all(
            counts[0, 0, v].tolist() == [ref[name]['tp'], ref[name]['fp']]
            for v, name in enumerate(cut.VIEWS)), 'Changed original five-fold counts')
        data[key] = counts
        hashes[path.name] = common.sha256(path)
        print('VERIFIED', phase, *key, flush=True)
    check(len(data) == len(hashes) == 30 and register(phase)[0] == reg, 'Incomplete or changed inputs')
    freeze(frozen, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), cache_sha256=hashes,
                   results=summarize(data, denominators))
    freeze(common.ROOT / f'REFIT_{phase}.json', summary, action)
    print('AUDITED', phase, '30 engines, 2000 paired refits, 3 policies', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('REFIT' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = op.ap.shift.plan(op.ap.PLANS[op.PLANS[cut.PLANS[PLANS[args.phase]]]])[0]
    if args.action == 'plan':
        print('REFIT', dataset)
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
        print('FAILED', args.phase, 'REFIT', flush=True)
        raise


if __name__ == '__main__':
    main()
