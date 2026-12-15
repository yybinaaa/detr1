"""P8-6..8. Bound each image's contrast using the native training distribution."""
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
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_hit_transfer as hit
from quant.gray_report import check, read

ap, op = hit.ap, hit.op
PLANS = {'p86': 'p83', 'p87': 'p84', 'p88': 'p85'}
ROLES = 'FB'


def adjust(pixels, band):
    """Mean-preserving continuous gain before rounding and saturation."""
    lo, hi = band
    check(0 < lo <= hi and np.isfinite(hi), 'Invalid training band')
    x = np.asarray(pixels, dtype=np.float64)
    sigma = x.std()
    check(np.isfinite(sigma), 'Non-finite image')
    if sigma == 0 or lo <= sigma <= hi:
        return x.astype(np.uint8), 1.
    gain = float(np.clip(np.clip(sigma, lo, hi) / sigma, .5, 2.))
    y = np.rint((x - x.mean()) * gain + x.mean())
    return y.clip(0, 255).astype(np.uint8), gain


def training_band():
    rows = sorted(read(common.annotation_path('train'))['images'], key=lambda x: x['id'])
    check(rows and len({x['id'] for x in rows}) == len(rows), 'Invalid training images')
    samples = []
    for im in rows:
        path = common.DATA_ROOT / 'images/train' / im['file_name']
        samples.append((im['id'], common.sha256(path), float(ap.shift.grayscale(path, im).std())))
    quantiles = np.quantile([x[2] for x in samples], [.1, .9], method='linear')
    return dict(count=len(rows), digest=ap.digest(samples), band=quantiles.tolist())


def transform(root, info, band):
    raw = ap.shift.grayscale(root / info['file_name'], info)
    pixels, gain = adjust(raw.reshape(info['height'], info['width']), band)
    return pixels, gain, hashlib.sha256(pixels.tobytes()).hexdigest()


def register(phase):
    parent = PLANS[phase]
    base, pairs, truth, weights, positives, labels, _, _, refs = hit.register(parent)
    root = common.ROOT / 'hit'
    frozen = root / f'{parent}_inputs.json'
    hit.froc.FREEZE(frozen, base, 'report')
    summary = root / f'HIT_{parent}.json'
    previous = read(summary)
    check(all(previous[k] == v for k, v in base.items()) and previous['inputs_sha256'] == common.sha256(frozen),
          'Unmatched hit reference')
    train = training_band()
    other, _ = common.sibling_root(base['target'], 'val')
    images = truth[0]
    changes, profile = {}, {}
    for view, folder in zip(ap.VIEWS, (common.DATA_ROOT, other)):
        altered = []
        gains = []
        for iid in sorted(images):
            im = images[iid]
            _, gain, sha = transform(folder / 'images/val', im, train['band'])
            if gain != 1.:
                altered.append([im, sha])
            gains.append(gain)
        changes[view] = (str(folder / 'images/val'), altered)
        profile[view] = dict(raised=sum(g > 1 for g in gains), lowered=sum(g < 1 for g in gains),
                             unchanged=gains.count(1.), changed_sha256=ap.digest(altered))
    reg = {k: base[k] for k in ('dataset', 'target', 'images', 'gt', 'point', 'point_sha256', 'folds_sha256',
                                'seeds', 'draws_sha256', 'draws', 'seed', 'split', 'source_reports')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(summary), train=train, profile=profile,
               models={a: base['models'][a] for a in ROLES}, gain_limits=[.5, 2.], quantiles=[.1, .9],
               primary='B shifted INT8 IoU .75 original FP16 cutoff corrected minus unchanged')
    return reg, changes, pairs, truth, weights, positives, labels, refs, previous


def space():
    check(shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 128 * 2**20, 'Low disk space')
    used = sum(path.stat().st_size for path in (common.ROOT / 'runs').glob('*.gz'))
    check(used + 128 * 2**20 <= 2 * 2**30, 'Cache budget exhausted')


def worker(payload):
    from PIL import Image
    from quant import pipeline
    from quant.evaluate_backend import TensorRTBackend
    engine = Path(payload['engine'])
    check(common.sha256(engine) == payload['sha'], 'Changed engine')
    backend = TensorRTBackend(engine)
    for job in payload['jobs']:
        path = common.ROOT / 'runs' / job['name']
        check(path.parent == common.ROOT / 'runs' and not path.is_symlink(), 'Unexpected output')
        ids, results, timings = [], [], []
        for im, digest in job['images']:
            start = time.perf_counter()
            pixels, _, sha = transform(Path(job['root']), im, payload['band'])
            check(sha == digest, 'Changed transform')
            tensor, meta, (w, h) = pipeline.transform_rtdetr(Image.fromarray(pixels).convert('RGB'))
            predictions = pipeline.postprocess('rtdetr', backend(tensor), meta, w, h, im['id'])
            timings.append((time.perf_counter() - start) * 1000)
            results.extend(predictions)
            ids.append(im['id'])
        packet = dict(ids=ids, results=results, binding=job['binding'], elapsed_ms=timings)
        space()
        with gzip.open(path, 'xt', encoding='utf8', compresslevel=2) as f:
            json.dump(packet, f, allow_nan=False, separators=(',', ':'))


def checked_packet(packet, ids, binding, cats):
    check(packet['ids'] == ids and packet['binding'] == binding, 'Wrong prediction binding')
    times = np.asarray(packet['elapsed_ms'])
    check(times.shape == (len(ids),) and np.isfinite(times).all() and (times > 0).all(), 'Invalid timings')
    by_image = {iid: [] for iid in ids}
    for det in packet['results']:
        iid = det['image_id']
        check(iid in by_image and det['category_id'] in cats
              and op.errors.SCORE_THRESHOLD <= det['score'] <= 1, 'Unknown detection')
        op.errors.check_box(det['bbox'])
        by_image[iid].append(det)
        check(len(by_image[iid]) <= op.errors.MAX_DETECTIONS, 'Excess detections')
    return by_image, float(np.median(times)) if len(times) else None


def substitute(rows, ids, replacements):
    baseline = defaultdict(list)
    for det in rows:
        baseline[det['image_id']].append(det)
    return [d for i in ids for d in (replacements[i] if i in replacements else baseline[i])]


def score(rows, truth, labels, thresholds):
    import unified_eval
    from pycocotools.coco import COCO
    images, cats, gt = truth
    ids = sorted(images)
    ev = unified_eval.run_eval(COCO(str(common.annotation_path('val'))), rows, img_ids=ids)
    by_key = defaultdict(list)
    for d in rows:
        by_key[d['category_id'], d['image_id']].append(d)
    counts = np.zeros((len(ids), 2, 2), dtype=np.int64)
    for j, (iid, fold) in enumerate(zip(ids, labels)):
        for cid in cats:
            for u, overlap in enumerate(hit.IOUS):
                events, _ = op.errors.classify(gt[cid, iid], by_key[cid, iid], overlap)
                for s, kind in events:
                    if kind != 'ignored' and op.errors.active(s, thresholds[fold]):
                        counts[j, u, int(kind == 'fp')] += 1
    return 100 * float(ev.stats[0]), counts


def compare(delta, weights, positives):
    sampled = (weights @ delta.reshape(len(delta), 4)).reshape(len(weights), 2, 2)
    denom = np.stack((positives / 100., weights.sum(1)), axis=1)
    return sampled / denom[:, None, :]


def evaluate(key, inputs, action):
    reg, changes, pairs, truth, weights, positives, labels, refs, previous = inputs
    role, seed, tag = key
    pair = pairs[key]
    quant = pair[0][1].parent
    engine = quant / f'{tag}.engine'
    check(read(quant / 'export.json')['family'] == 'rtdetr' and common.sha256(engine) == pair[0][3],
          'Wrong inference engine')
    jobs = []
    for job in pair:
        view = job[0][-1]
        folder, changed = changes[view]
        name = f"{reg['phase']}_{role}_{seed}_{tag}_{view}.json.gz"
        jobs.append(dict(name=name, root=folder, images=changed, binding=ap.digest([reg, job[0], job[2], job[3]])))
    root = common.ROOT / 'runs'
    check(not root.is_symlink() and all(not (root / j['name']).is_symlink() for j in jobs), 'Linked output')
    pending = [j for j in jobs if not (root / j['name']).exists()]
    if pending and action == 'run':
        space()
        payload = dict(engine=str(engine), sha=pair[0][3], band=reg['train']['band'], jobs=pending)
        subprocess.run([os.environ['QUANT_PYTHON'], '-Bu', __file__, '_infer'],
                       input=json.dumps(payload), text=True, check=True)
    thresholds = [f['cutoff'] for f in refs[role, seed, 'fp16']['folds']]
    run = dict(role=role, seed=seed, precision=tag, engine_sha256=pair[0][3])
    changes_by_view = {}
    for v, (job, request) in enumerate(zip(pair, jobs)):
        view = ap.VIEWS[v]
        ids = sorted(truth[0])
        path = root / request['name']
        sha = common.sha256(path)
        with gzip.open(path, 'rt', encoding='utf8') as f:
            packet = json.load(f)
        changed, time_ms = checked_packet(packet, [im['id'] for im, _ in request['images']],
                                          request['binding'], truth[1])
        prior = read(job[1])
        ap.verify_prediction(prior, ids, tag, job[3], None if v == 0 else reg['target'])
        check(common.sha256(job[1]) == job[2] and common.sha256(path) == sha, 'Prediction bytes changed')
        old_ap, old_counts = score(prior['results'], truth, labels, thresholds)
        check(abs(old_ap - job[4]) < 1e-8, 'Parent AP changed')
        table = np.asarray(previous['tables'][role][ap.SEEDS.index(seed)][0])
        ref = hit.marginals(table[:, v]).sum(1)[:, ap.TAGS.index(tag)]
        check(np.array_equal(old_counts.sum(0), ref), 'Parent hit counts changed')
        new_ap, new_counts = score(substitute(prior['results'], ids, changed), truth, labels, thresholds)
        check(common.sha256(engine) == job[3], 'Engine changed')
        changes_by_view[view] = compare(new_counts - old_counts, weights, positives)
        run[view] = dict(before_ap=old_ap, after_ap=new_ap, delta_ap=new_ap - old_ap,
                         before=old_counts.sum(0).tolist(), after=new_counts.sum(0).tolist(),
                         changed_image_median_ms=time_ms, cache_sha256=sha, source_sha256=job[2])
        print('VERIFIED', reg['phase'], role, seed, tag, view, flush=True)
    return run, changes_by_view


def summarize(data):
    results = {}
    for role in ROLES:
        results[role] = {}
        for view in ap.VIEWS:
            rates = {tag: np.mean([data[role, s, tag][view] for s in ap.SEEDS], axis=0) for tag in ap.TAGS}
            rates['gap_change'] = rates['int8'] - rates['fp16']
            results[role][view] = {k: [hit.refit.interval(x[:, u]) for u in range(2)] for k, x in rates.items()}
    return results


def process(phase, action, seal):
    inputs = register(phase)
    reg = inputs[0]
    frozen = common.ROOT / f'{phase}_inputs.json'
    hit.froc.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, reg['train']['count'], 'train images', reg['train']['band'],
              [x['unchanged'] for x in reg['profile'].values()])
        return
    data, runs = {}, []
    for role in ROLES:
        for seed in ap.SEEDS:
            for tag in ap.TAGS:
                key = role, seed, tag
                run, data[key] = evaluate(key, inputs, action)
                runs.append(run)
    check(len({r['engine_sha256'] for r in runs}) == 12 and register(phase)[0] == reg, 'Inputs changed')
    hit.froc.FREEZE(frozen, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), runs=runs, results=summarize(data))
    if action == 'run':
        space()
    hit.froc.FREEZE(common.ROOT / f'BAND_{phase}.json', summary, action)
    print('AUDITED', phase, '12 engines, 24 views, 2000 fixed-cutoff paired draws', flush=True)


def main():
    if sys.argv[1:] == ['_infer']:
        worker(json.load(sys.stdin))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('BAND' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    parent = hit.PLANS[PLANS[args.phase]]
    point = hit.cut.PLANS[hit.refit.PLANS[hit.froc.PLANS[parent]]]
    dataset = ap.shift.plan(ap.PLANS[op.PLANS[point]])[0]
    if args.action == 'plan':
        print('BAND', dataset)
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
        print('FAILED', args.phase, 'BAND', flush=True)
        raise


if __name__ == '__main__':
    main()
