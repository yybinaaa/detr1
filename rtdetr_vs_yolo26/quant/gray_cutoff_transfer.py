"""P6-3..5. Repeat paired image folds and compare locked, shared and view-specific score cutoffs."""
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
from quant import gray_operating_point as op
from quant.gray_report import check, read

PLANS = dict(zip(('p63', 'p64', 'p65'), ('p60', 'p61', 'p62')))
REPEATS = 100
POLICIES = ('locked', 'shared', 'specific')
VIEWS = ('native', 'shifted')


def assignments(ids):
    """Reuse the registered PCG64 split first, then take 99 more permutations."""
    rng = np.random.Generator(np.random.PCG64(op.FOLD_SEED))
    labels = np.empty((REPEATS, len(ids)), dtype=np.int8)
    for row in labels:
        for fold, positions in enumerate(np.array_split(rng.permutation(len(ids)), op.N_FOLDS)):
            row[positions] = fold
    check(len(set(row.tobytes() for row in labels)) == REPEATS, 'Repeated split')
    return labels


def register(phase):
    parent = PLANS[phase]
    info, jobs, truth, folds = op.register(parent)
    root = common.ROOT / 'point'
    inputs = root / f'{parent}_inputs.json'
    op.ap.shift.gs.tf.freeze(inputs, info, 'report')
    path = root / f'POINT_{parent}.json'
    data = read(path)
    runs = data.pop('runs')
    check(data == dict(info, inputs_sha256=common.sha256(inputs)) and len(runs) == 30, 'Wrong parent')
    ids = sorted(truth[0])
    labels = assignments(ids)
    check([np.array(ids)[labels[0] == f].tolist() for f in range(op.N_FOLDS)] == folds,
          'First partition differs from the reference')
    reg = dict(phase=phase, parent=parent, parent_sha256=common.sha256(path), source_reports=info['source_reports'],
               dataset=info['dataset'], target=info['target'], images=len(ids), split='val', seeds=info['seeds'],
               models=info['models'], folds=op.N_FOLDS, repeats=REPEATS, generator='PCG64', seed=op.FOLD_SEED,
               assignments_sha256=hashlib.sha256(labels.tobytes()).hexdigest(), iou=op.IOU,
               fp_budget_per_image=op.FP_PER_IMAGE, policies=list(POLICIES))
    return reg, jobs, truth, folds, labels, runs


class Ranked:
    """Image-local matching stays fixed. Only complete equal-score groups can pass."""
    def __init__(self, rows):
        triples = [(score, i, status == 'fp') for i, image in enumerate(sorted(rows))
                   for score, status, _ in rows[image][0]]
        self.scores, index, fp = np.array(sorted(triples, reverse=True), dtype=float).reshape(-1, 3).T
        self.index = index.astype(np.int32)
        self.fp = fp.astype(bool)
        self.false_images = self.index[self.fp]
        self.false_scores = self.scores[self.fp]
        self.negative = -self.scores

    def fit(self, labels, fold):
        cap = op.FP_PER_IMAGE * int(np.count_nonzero(labels != fold))
        train_fp = np.flatnonzero(labels[self.false_images] != fold)
        # The (cap+1)th false positive and every score tied with it must be excluded.
        end = len(self.scores) if len(train_fp) <= cap else int(
            self.negative.searchsorted(-self.false_scores[train_fp[cap]], side='left'))
        while end and labels[self.index[end - 1]] == fold:
            end -= 1
        return float(self.scores[end - 1]) if end else None

    def count(self, labels, fold, cutoff):
        if cutoff is None:
            return (0, 0)
        end = self.negative.searchsorted(-cutoff, side='right')
        held = labels[self.index[:end]] == fold
        fp = int(np.count_nonzero(self.fp[:end] & held))
        return int(np.count_nonzero(held)) - fp, fp


def policies(native, shifted):
    shared = max(native, shifted) if native is not None and shifted is not None else None
    return ((native, native), (shared, shared), (native, shifted))


def replay(rows, labels, original):
    ranked = [Ranked(row) for row in rows]
    counts = np.zeros((len(labels), len(POLICIES), 2, 2), dtype=np.int64)
    for i, partition in enumerate(labels):
        for f in range(op.N_FOLDS):
            cuts = [stream.fit(partition, f) for stream in ranked]
            if i == 0:
                held = [iid for iid, k in zip(sorted(rows[0]), partition) if k == f]
                check(cuts[0] == original['folds'][f]['cutoff']
                      and cuts[1] == op.fit(rows[1], held)['cutoff'], 'Reference threshold mismatch')
            for j, pair in enumerate(policies(*cuts)):
                for v, cutoff in enumerate(pair):
                    result = ranked[v].count(partition, f, cutoff)
                    counts[i, j, v] += result
                    if i == j == 0:
                        ref = original['folds'][f][VIEWS[v]]
                        check(result == (ref['tp'], ref['fp']), 'Held-out point differs from reference')
    check(np.all(counts[:, 1] <= counts[:, 0]) and np.all(counts[:, 1] <= counts[:, 2])
          and np.array_equal(counts[:, 0, 0], counts[:, 2, 0]), 'Cutoff ordering violated')
    return counts


def describe(values):
    check(values.shape == (REPEATS, 2) and np.isfinite(values).all(), 'Incomplete paired repeats')
    return dict(mean=values.mean(axis=0).tolist(), p05_p95=np.quantile(values, [.05, .95], axis=0).tolist())


def summarize(counts, gt, n):
    rates = counts * np.array([100 / gt, 1 / n])
    results = {}
    for j, policy in enumerate(POLICIES):
        cells = {}
        for v, view in enumerate(VIEWS):
            now = rates[:, j, v]
            diff = now - rates[:, 0, v]
            cells[view] = dict(value=describe(now), delta=describe(diff),
                               over_budget=int(np.sum(counts[:, j, v, 1] > n * op.FP_PER_IMAGE)),
                               recall_up=int(np.sum(diff[:, 0] > 0)), recall_down=int(np.sum(diff[:, 0] < 0)))
        results[policy] = cells
    return results


def process(phase, action, seal):
    reg, jobs, truth, folds, labels, parents = register(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    freeze = op.ap.shift.gs.tf.freeze
    freeze(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(labels), 'paired splits, 30 engines')
        return
    check(action == 'report' or shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 2**20, 'Low disk space')
    images, cats, gt = truth
    positives = {c: sum(not (g.get('ignore') or g.get('iscrowd')) for i in images for g in gt[c, i]) for c in cats}
    size, n = sum(positives.values()), len(images)
    runs, grouped = [], {}
    for a, b, original in zip(jobs[::2], jobs[1::2], parents):
        role, seed, tag, _ = a[0]
        rows = [op.events(job, truth, reg['target']) for job in (a, b)]
        check(b[0] == (role, seed, tag, 'shifted') and a[3] == b[3] and
              original == dict(role=role, seed=seed, precision=tag, engine_sha256=a[3],
                               predictions_sha256=[a[2], b[2]], **op.assess(*rows, folds, positives)),
              'Prior five-fold experiment failed replay')
        counts = replay(rows, labels, original)
        grouped.setdefault((role, tag), []).append(counts)
        runs.append(dict(role=role, seed=seed, precision=tag, engine_sha256=a[3],
                         counts_sha256=hashlib.sha256(counts.astype('<i8').tobytes()).hexdigest(),
                         results=summarize(counts, size, n)))
        print('VERIFIED', phase, role, seed, tag, flush=True)
    check(len(runs) == 30 and len(grouped) == 10 and all(len(a) == 3 for a in grouped.values()), 'Incomplete')
    # Identical denominators across seeds. Sum raw counts before computing rates to preserve exact ties.
    aggregate = {role + '_' + tag: summarize(np.sum(block, axis=0), 3 * size, 3 * n)
                 for (role, tag), block in grouped.items()}
    check(register(phase)[0] == reg, 'Input drift')
    freeze(frozen, reg, 'report')
    freeze(common.ROOT / f'CUT_{phase}.json', dict(reg, inputs_sha256=common.sha256(frozen), gt=size,
                                                  runs=runs, aggregate=aggregate), action)
    print('AUDITED', phase, '30 engines, 100 paired repetitions, 3 policies', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('CUT' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = op.ap.shift.plan(op.ap.PLANS[op.PLANS[PLANS[args.phase]]])[0]
    if args.action == 'plan':
        print('CUT', dataset)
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
        print('FAILED', args.phase, 'CUT', flush=True)
        raise


if __name__ == '__main__':
    main()
