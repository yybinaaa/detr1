"""P9-3..5. Paired recall at matched false-positive caps before and after input correction."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_band_ap as bap, gray_froc as froc
from quant.gray_report import check, read

band, ap = bap.band, bap.ap
PLANS = {'p93': ('p90', 'p70'), 'p94': ('p91', 'p71'), 'p95': ('p92', 'p72')}
IOUS = band.hit.IOUS


def register(phase):
    plan, reference = PLANS[phase]
    # Only the input registration is shared with P9-0..2. No new AP scores enter this analysis.
    info, tasks, ids, cats, _ = bap.register(plan)
    root = common.ROOT / 'froc'
    old_path = root / f'FROC_{reference}.json'
    old = read(old_path)
    old_reg = read(root / f'{reference}_inputs.json')
    check(all(old[k] == v for k, v in old_reg.items())
          and old['inputs_sha256'] == common.sha256(root / f'{reference}_inputs.json')
          and old['source_reports'] == info['source_reports'] and old['draws_sha256'] == info['draws_sha256']
          and old['budgets'] == list(froc.BUDGETS) and old['iou'] == IOUS[0], 'Unexpected FROC reference')
    runs = {(r['role'], r['seed'], r['precision']): r for r in old['runs']}
    check(len(runs) == len(old['runs']) == 30, 'Missing FROC streams')
    images, categories, gt, sha = band.op.errors.read_gt(common.annotation_path('val'))
    check(ids == sorted(images) and cats == categories and common.sha256(common.annotation_path('val')) == sha,
          'Validation binding changed')
    labels = froc.cut.assignments(ids)[0]
    weights = froc.refit.weights_for(len(ids), labels)
    targets = [sum(band.hit.eligible(g) for c in cats for g in gt[c, i]) for i in ids]
    positives = weights @ np.array(targets, dtype=np.int64)
    caps = np.floor(np.asarray(froc.BUDGETS) * len(ids)).astype(np.int64)
    check(old['caps'] == caps.tolist() and np.all(weights.sum(1) == len(ids))
          and old['gt'] == positives[0] and np.all(positives > 0), 'Changed denominators')
    reg = {k: v for k, v in info.items() if k not in ('phase', 'primary', 'reference', 'reference_sha256')}
    reg.update(phase=phase, reference=reference, reference_sha256=common.sha256(old_path),
               gt=old['gt'], annotations_sha256=sha, budgets=list(froc.BUDGETS), caps=caps.tolist(),
               ious=list(IOUS), primary='B shifted INT8 IoU .75 at 1 FP/image corrected minus original')
    return reg, tasks, ids, cats, gt, weights, positives, caps, runs


def events(rows, ids, cats, gt, overlap):
    """Reapply the historical detection limit globally before matching within each class."""
    images = defaultdict(list)
    for det in rows:
        if det['score'] >= band.op.errors.SCORE_THRESHOLD:
            images[det['image_id']].append(det)
    result = {}
    for iid in ids:
        groups = defaultdict(list)
        for det in sorted(images[iid], key=lambda x: -x['score'])[:band.op.errors.MAX_DETECTIONS]:
            groups[det['category_id']].append(det)
        outcomes = []
        for cid in cats:
            observed, _ = band.op.errors.classify(gt[cid, iid], groups[cid], overlap)
            outcomes.extend((s, kind, cid) for s, kind in observed if kind != 'ignored')
        result[iid] = outcomes, {}
    return result


def evaluate(task, inputs):
    reg, _, ids, cats, gt, weights, positives, caps, runs = inputs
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
    result = np.empty((len(weights), 2, 2, len(caps), 2), dtype=np.int64)
    for k, rows in enumerate((source, corrected)):
        for u, overlap in enumerate(IOUS):
            stream = events(rows, ids, cats, gt, overlap)
            result[:, k, u] = froc.evaluate(stream, weights, positives, caps)
    check(result[0, 0, 0].tolist() == runs[key[:3]]['counts'][view], 'Reference point changed')
    return result


def digest(x):
    return hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()


def summarize(data, weights, positives):
    denom = np.stack((positives, weights.sum(1)), axis=1)
    rates = {}
    for role in band.ROLES:
        for tag in ap.TAGS:
            total = sum(data[role, s, tag] for s in ap.SEEDS)
            # draw, view, before/after, IoU, cap, TP/FP
            delta = (total[:, :, 1] - total[:, :, 0]) * np.array([100, 1])
            rates[role, tag] = delta / (len(ap.SEEDS) * denom[:, None, None, None, :])
        rates[role, 'gap'] = rates[role, 'int8'] - rates[role, 'fp16']
    results = {}
    for role in (*band.ROLES, 'B-F'):
        results[role] = {}
        for tag in (*ap.TAGS, 'gap'):
            delta = rates['B', tag] - rates['F', tag] if role == 'B-F' else rates[role, tag]
            results[role][tag] = {view: [[froc.refit.interval(delta[:, v, u, j]) for j in range(len(froc.BUDGETS))]
                                         for u in range(len(IOUS))] for v, view in enumerate(ap.VIEWS)}
    return results


def process(phase, action, seal):
    inputs = register(phase)
    reg, tasks, _, _, _, weights, positives, _, refs = inputs
    frozen = common.ROOT / f'{phase}_inputs.json'
    froc.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(tasks), 'paired streams', reg['caps'])
        return
    data, runs = {}, []
    for left, right in zip(tasks[::2], tasks[1::2]):
        role, seed, tag, view = left[0][0]
        key = role, seed, tag
        check(view == 'native' and right[0][0] == (*key, 'shifted'), 'Unpaired views')
        counts = np.stack([evaluate(task, inputs) for task in (left, right)], axis=1)
        check(digest(counts[:, :, 0, 0]) == refs[key]['counts_sha256'], 'Reference draws changed')
        data[key] = counts
        runs.append(dict(role=role, seed=seed, precision=tag, engine_sha256=left[0][3],
                         counts_sha256=digest(counts), counts=counts[0].tolist()))
        for v in ap.VIEWS:
            print('VERIFIED', phase, *key, v, flush=True)
    check(len(data) == 12 and register(phase)[:2] == (reg, tasks), 'Input change')
    froc.FREEZE(frozen, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), runs=runs,
                   results=summarize(data, weights, positives))
    if action == 'run':
        check(shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 2**20, 'Low disk space')
    froc.FREEZE(common.ROOT / f'BFROC_{phase}.json', summary, action)
    print('AUDITED', phase, '24 streams, 2 IoUs, 4 caps, 144 paired intervals', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('BFROC' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(ap.PLANS[bap.PLANS[PLANS[args.phase][0]][1]])[0]
    if args.action == 'plan':
        print('BFROC', dataset)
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
        print('FAILED', args.phase, 'BFROC', flush=True)
        raise


if __name__ == '__main__':
    main()
