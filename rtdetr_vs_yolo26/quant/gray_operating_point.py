"""P6-0..2. Transfer out-of-fold score cutoffs to paired contrast views."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_paired_ap as ap, paired_int8_errors as errors
from quant.gray_report import check

PLANS = {'p60': 'p56', 'p61': 'p57', 'p62': 'p58'}
N_FOLDS = 5
FOLD_SEED = 600
IOU = .50
FP_PER_IMAGE = 1


def partitions(ids):
    check(len(ids) >= N_FOLDS and ids == sorted(set(ids)), 'Expected distinct sorted validation IDs')
    permutation = np.random.Generator(np.random.PCG64(FOLD_SEED)).permutation(ids)
    return [sorted(x.tolist()) for x in np.array_split(permutation, N_FOLDS)]


def register(phase):
    base = PLANS[phase]
    reg, ids, meta, protocol = ap.registration(base)
    frozen = common.ROOT / 'bootstrap' / f'{base}_inputs.json'
    ap.shift.gs.tf.freeze(frozen, reg, 'report')
    jobs, reports = ap.sources(reg, meta, protocol)
    images, cats, gt, sha = errors.read_gt(common.annotation_path('val'))
    check(sorted(images) == ids and sha == reg['annotations_sha256'], 'Invalid validation set')
    folds = partitions(ids)
    manifest = dict(phase=phase, source_phase=reg['source_phase'], dataset=reg['dataset'], target=reg['target'],
                    images=len(ids), split='val', annotations_sha256=sha, models=reg['models'], seeds=reg['seeds'],
                    source_reports=reports, registration_sha256=common.sha256(frozen), generator='PCG64',
                    fold_seed=FOLD_SEED, fold_sizes=list(map(len, folds)), folds_sha256=ap.digest(folds),
                    iou=IOU, fp_budget_per_image=FP_PER_IMAGE, minimum_score=errors.SCORE_THRESHOLD,
                    max_detections=errors.MAX_DETECTIONS, classes={str(i): cats[i]['name'] for i in sorted(cats)})
    return manifest, jobs, (images, cats, gt), folds


def events(job, truth, target):
    (role, seed, tag, view), path, digest, engine, _ = job
    images, cats, gt = truth
    ap.verify_prediction(ap.read(path), sorted(images), tag, engine, None if view == 'native' else target)
    by_key, info = errors.read_predictions(path, tag, images, cats, engine)
    check(info['file_sha256'] == digest == common.sha256(path), 'Prediction bytes changed')
    rows = {}
    for iid in images:
        outcomes, hits = [], {}
        for cid in cats:
            detections, matched = errors.classify(gt[cid, iid], by_key[cid, iid], IOU)
            outcomes.extend((score, status, cid) for score, status in detections if status != 'ignored')
            hits.update({gid: d['score'] for gid, d in matched.items()})
        check(len(hits) == sum(status == 'tp' for _, status, _ in outcomes), 'Non-unique matches')
        rows[iid] = outcomes, hits
    return rows


def fit(native, held):
    """Only the complement of the held-out image IDs contributes scores or labels."""
    train = sorted(set(native) - set(held))
    check(train and held and len(train) + len(held) == len(native), 'Invalid held-out fold')
    events = [(s, kind) for i in train for s, kind, _ in native[i][0]]
    cap = FP_PER_IMAGE * len(train)
    cutoff = errors.budget_threshold(events, cap)
    fp = sum(kind == 'fp' and errors.active(s, cutoff) for s, kind in events)
    check(fp <= cap, 'Fit exceeded its FP budget')
    return dict(cutoff=cutoff, fit_images=len(train), fit_fp=fp)


def apply(rows, held, cutoff):
    counts = Counter()
    hits = set()
    for i in held:
        events, matched = rows[i]
        counts.update((cid, kind) for score, kind, cid in events if errors.active(score, cutoff))
        hits.update(g for g, score in matched.items() if errors.active(score, cutoff))
    check(len(hits) == sum(n for (_, kind), n in counts.items() if kind == 'tp'), 'Inconsistent TP count')
    return counts, hits


def totals(counts, positives, n):
    per_class = {str(c): dict(gt=positives[c], tp=counts[c, 'tp'], fp=counts[c, 'fp']) for c in sorted(positives)}
    check(all(row['tp'] <= row['gt'] for row in per_class.values()), 'Too many true positives')
    gt, tp, fp = (sum(row[k] for row in per_class.values()) for k in ('gt', 'tp', 'fp'))
    return dict(gt=gt, tp=tp, fp=fp, recall_pp=100 * tp / gt, fp_per_image=fp / n, by_class=per_class)


def assess(native, shifted, folds, positives):
    ordered = [i for part in folds for i in part]
    check(sorted(ordered) == sorted(native) == sorted(shifted) and len(folds) == N_FOLDS, 'Unpaired folds')
    counters = {view: Counter() for view in ap.VIEWS}
    detected = {view: set() for view in ap.VIEWS}
    fits = []
    for held in folds:
        record = fit(native, held)
        for view, stream in zip(ap.VIEWS, (native, shifted)):
            counts, hits = apply(stream, held, record['cutoff'])
            check(not (detected[view] & hits), 'Held-out target was scored twice')
            detected[view].update(hits)
            counters[view].update(counts)
            record[view] = dict(tp=len(hits), fp=sum(v for (_, k), v in counts.items() if k == 'fp'))
        fits.append(record)
    result = {v: totals(counters[v], positives, len(native)) for v in ap.VIEWS}
    before, after = (detected[v] for v in ap.VIEWS)
    result.update(folds=fits, lost=len(before - after), gained=len(after - before), retained=len(before & after))
    check(result['native']['tp'] == len(before) and result['shifted']['tp'] == len(after),
          'Missing validation class')
    return result


def process(phase, action, seal):
    manifest, jobs, truth, folds = register(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    ap.shift.gs.tf.freeze(frozen, manifest, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, manifest['images'], 'images, 30 paired engines, 5 folds')
        return
    check(action == 'report' or shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 2**20, 'Low disk space')
    images, cats, gt = truth
    positives = {c: sum(not (g.get('ignore') or g.get('iscrowd')) for i in images for g in gt[c, i]) for c in cats}
    check(min(positives.values()) > 0, 'Missing validation positives')
    runs = []
    for left, right in zip(jobs[::2], jobs[1::2]):
        role, seed, tag, view = left[0]
        check(view == 'native' and right[0] == (role, seed, tag, 'shifted') and left[3] == right[3],
              'Changed engine or swapped views')
        native, shifted = [events(job, truth, manifest['target']) for job in (left, right)]
        result = assess(native, shifted, folds, positives)
        runs.append(dict(role=role, seed=seed, precision=tag, engine_sha256=left[3],
                         predictions_sha256=[left[2], right[2]], **result))
        print('VERIFIED', phase, role, seed, tag, flush=True)
    check(len(runs) == len({r['engine_sha256'] for r in runs}) == 30, 'Missing engine')
    check(register(phase)[:2] == (manifest, jobs), 'Changed inputs')
    ap.shift.gs.tf.freeze(frozen, manifest, 'report')
    summary = dict(manifest, inputs_sha256=common.sha256(frozen), runs=runs)
    ap.shift.gs.tf.freeze(common.ROOT / f'POINT_{phase}.json', summary, action)
    print('AUDITED', phase, '30 engines, 60 prediction streams, 150 held-out thresholds', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if args.seal and args.action != 'check':
        parser.error('Only check may seal inputs')
    if args.exp != ('POINT' if args.action == 'run' else None):
        parser.error('Use the queue to run all paired comparisons')
    dataset = ap.shift.plan(ap.PLANS[PLANS[args.phase]])[0]
    if args.action == 'plan':
        print('POINT', dataset)
        return
    if args.action != 'run' and (common.DATASET != dataset or 'DETR_SPLIT_MANIFEST' in os.environ):
        env = dict(os.environ, DETR_DATASET=dataset, CUDA_VISIBLE_DEVICES='')
        env.pop('DETR_SPLIT_MANIFEST', None)
        subprocess.run([sys.executable, '-Bu', __file__, *sys.argv[1:]], env=env, check=True)
        return
    check(common.DATASET == dataset and 'DETR_SPLIT_MANIFEST' not in os.environ, 'Wrong dataset')
    try:
        process(args.phase, args.action, args.seal)
    except Exception:
        print('FAILED', args.phase, 'POINT', flush=True)
        raise


if __name__ == '__main__':
    main()
