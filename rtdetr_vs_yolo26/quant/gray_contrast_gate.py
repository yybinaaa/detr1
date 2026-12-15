"""P8-0..2. Choose between two folded detection cutoffs using a single input image."""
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
from quant import gray_froc as froc
from quant.gray_report import check, read

ap, op, refit, cut = froc.ap, froc.op, froc.refit, froc.cut
PLANS = {'p80': 'p70', 'p81': 'p71', 'p82': 'p72'}
AUDIT = [0, *(i + 1 for i in ap.AUDIT)]


def decisions(features, labels, weights):
    """Each held image is routed independently. True means use the shifted cutoff."""
    check(features.shape == (2, len(labels)) and np.isfinite(features).all(), 'Invalid log contrast')
    choice = np.zeros((len(weights), 2, len(labels)), dtype=bool)
    for fold in range(op.N_FOLDS):
        mask = labels == fold
        train = weights[:, ~mask]
        check(np.all(train.sum(1) > 0), 'Empty training split')
        centers = (train @ features[:, ~mask].T) / train.sum(1)[:, None]
        held = features[None, :, mask]
        choice[:, :, mask] = (np.abs(held - centers[:, 1, None, None])
                              < np.abs(held - centers[:, 0, None, None]))
    return choice


def register(phase):
    # Reuse the verified pairing and bootstrap inputs. No FROC scores enter the rule.
    info, pairs, truth, weights, gt = froc.register(PLANS[phase])
    root = common.ROOT / 'refit'
    base = info['parent']
    old = read(root / f'{base}_inputs.json')
    previous = read(root / f'REFIT_{base}.json')
    images, cats, ann = truth
    ids = sorted(images)
    labels = cut.assignments(ids)[0]
    check(ap.digest([np.asarray(ids)[labels == i].tolist() for i in range(op.N_FOLDS)]) == old['folds_sha256'],
          'Changed held-out images')
    target, _ = common.sibling_root(info['target'], 'val')
    files = {im['id']: im for im in read(common.annotation_path('val'))['images']}
    features = np.log(np.array([[ap.shift.grayscale(folder / 'images/val' / files[i]['file_name'], files[i]).std()
                                 for i in ids] for folder in (common.DATA_ROOT, target)]))
    choice = decisions(features, labels, weights)
    totals = [sum(not (x.get('ignore') or x.get('iscrowd')) for c in cats for x in ann[c, i]) for i in ids]
    positives = weights @ np.array(totals, dtype=np.int64)
    check(positives[0] == gt and np.all(positives > 0), 'Invalid targets')
    reg = {k: v for k, v in info.items() if k not in ('budgets', 'primary', 'evaluation')}
    reg.update(phase=phase, evaluation='log_std_nearest_training_mean', gt=gt, folds_sha256=old['folds_sha256'],
               fp_per_image=op.FP_PER_IMAGE, features_sha256=hashlib.sha256(features.astype('<f8').tobytes()).hexdigest(),
               decisions_sha256=hashlib.sha256(choice.tobytes()).hexdigest())
    return reg, pairs, truth, weights, positives, labels, choice, old, previous['cache_sha256']


def compute(streams, labels, weights, choice):
    masks = [labels == fold for fold in range(op.N_FOLDS)]
    counts = np.zeros((len(weights), 2, 2), dtype=np.int64)
    for i, freq in enumerate(weights):
        for mask in masks:
            held = freq * mask
            rules = [refit.refit(stream, freq - held) for stream in streams]
            for v, stream in enumerate(streams):
                shifted = held * choice[i, v]
                counts[i, v] += refit.measure(stream, held - shifted, rules[0])
                counts[i, v] += refit.measure(stream, shifted, rules[1])
    return counts


def replay(rows, labels, weights, choice):
    """Direct event counts for the audit rows, with no ranked-prefix helpers."""
    ids = sorted(rows[0])
    ordered = [sorted(((s, k, j) for j, i in enumerate(ids) for s, k, _ in side[i][0]), reverse=True)
               for side in rows]
    result = np.zeros((len(weights), 2, 2), dtype=np.int64)
    for i, freq in enumerate(weights):
        for f in range(op.N_FOLDS):
            train = freq * (labels != f)
            cuts = []
            for events in ordered:
                limit = int(train.sum()) * op.FP_PER_IMAGE
                # Only the first excess false positive is needed to close the prefix.
                fp, last, cutoff = 0, None, None
                for score, status, idx in events:
                    if not train[idx]:
                        continue
                    if score != last:
                        cutoff, last = last, score
                    fp += int(train[idx]) if status == 'fp' else 0
                    if fp > limit:
                        break
                else:
                    cutoff = last
                cuts.append(cutoff)
            for j in np.flatnonzero((labels == f) & (freq > 0)):
                for v, side in enumerate(rows):
                    selected = cuts[int(choice[i, v, j])]
                    for score, kind, _ in side[ids[j]][0]:
                        if op.errors.active(score, selected):
                            result[i, v, int(kind == 'fp')] += freq[j]
    return result


def cached(path, streams, rows, labels, weights, positives, choice, binding, action):
    check(not path.is_symlink() and not path.parent.is_symlink(), 'Linked route cache')
    if not path.exists() and action == 'run':
        check(shutil.disk_usage(path.parent).free >= 16 * 2**30 + 2**20, 'Low disk space')
        counts = compute(streams, labels, weights, choice)
        with path.open('xb') as f:
            np.savez_compressed(f, counts=counts, binding=binding,
                                sha256=hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest())
    with np.load(path, allow_pickle=False) as saved:
        counts = saved['counts']
        check(saved['binding'].item() == binding and counts.shape == (len(weights), 2, 2)
              and counts.dtype == np.int64 and np.all(counts >= 0) and np.all(counts[:, :, 0] <= positives[:, None])
              and saved['sha256'].item() == hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest(),
              'Invalid route cache')
    direct = replay(rows, labels, weights[AUDIT], choice[AUDIT])
    check(np.array_equal(counts[AUDIT], direct), 'Direct route replay failed')
    return counts


def summarize(data, denom):
    results = {}
    for tag in ap.TAGS:
        means = {a: np.stack([data[a, s, tag] for s in ap.SEEDS]).mean(0) / denom[:, None, None, :]
                 for a in ap.ROLES}
        result = {}
        for a, values in means.items():
            result[a] = {}
            for v, view in enumerate(ap.VIEWS):
                routed = values[:, -1, v]
                cell = {'routed': refit.interval(routed)}
                for j, name in enumerate(cut.POLICIES):
                    cell['vs_' + name] = refit.interval(routed - values[:, j, v])
                result[a][view] = cell
        result['BF'] = {w: refit.interval(means['B'][:, -1, v] - means['F'][:, -1, v])
                        for v, w in enumerate(ap.VIEWS)}
        results[tag] = result
    return results


def process(phase, action, seal):
    reg, pairs, truth, weights, positives, labels, choice, old, hashes = register(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    froc.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(pairs), 'pairs, single-image contrast rule')
        return
    data, runs = {}, []
    for key, (a, b) in pairs.items():
        role, seed, tag = key
        rows = [op.events(job, truth, reg['target']) for job in (a, b)]
        original = [cut.Ranked(row) for row in rows]
        suffix = f'{role}_{seed}_{tag}.npz'
        source = common.ROOT / 'refit/runs' / f'{reg["parent"]}_{suffix}'
        check(common.sha256(source) == hashes[source.name], 'Reference cache changed')
        binding = ap.digest([old, key, a[2], b[2], a[3]])
        policies = refit.cached(source, original, labels, weights, binding, 'report')
        path = common.ROOT / 'runs' / f'{phase}_{suffix}'
        counts = cached(path, original, rows, labels, weights, positives, choice, ap.digest([reg, binding]), action)
        check(np.all(counts >= policies[:, cut.POLICIES.index('shared')]), 'Below shared threshold counts')
        data[key] = np.concatenate([policies, counts[:, None]], axis=1)
        runs.append(dict(role=role, seed=seed, precision=tag, engine_sha256=a[3],
                         predictions_sha256=[a[2], b[2]], cache_sha256=common.sha256(path), routed=counts[0].tolist()))
        print('VERIFIED', phase, *key, flush=True)
    check(len(data) == 30 and register(phase)[0] == reg, 'Incomplete or changed inputs')
    froc.FREEZE(frozen, reg, 'report')
    denom = np.stack((positives / 100., weights.sum(1)), axis=1)
    correct = (np.stack((~choice[:, 0], choice[:, 1]), axis=1) * weights[:, None, :]).sum(axis=2)
    summary = dict(reg, inputs_sha256=common.sha256(frozen), runs=runs, results=summarize(data, denom),
                   correct=correct[0].tolist(), accuracy_pct=refit.interval(100 * correct / reg['images']))
    froc.FREEZE(common.ROOT / f'GATE_{phase}.json', summary, action)
    print('AUDITED', phase, '30 engines, 2000 paired gates, 4 policies', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('GATE' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    parent = PLANS[args.phase]
    point = cut.PLANS[refit.PLANS[froc.PLANS[parent]]]
    dataset = ap.shift.plan(ap.PLANS[op.PLANS[point]])[0]
    if args.action == 'plan':
        print('GATE', dataset)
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
        print('FAILED', args.phase, 'GATE', flush=True)
        raise


if __name__ == '__main__':
    main()
