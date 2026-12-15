"""P9-0..2. Matched COCO AP resampling of the fixed train-band correction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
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
from quant import gray_train_band as band
from quant.gray_report import check, read

ap = band.ap
PLANS = {'p90': ('p86', 'p56'), 'p91': ('p87', 'p57'), 'p92': ('p88', 'p58')}
FREEZE = ap.shift.gs.tf.freeze


def register(phase):
    parent, paired = PLANS[phase]
    base, changes, pairs, truth = band.register(parent)[:4]
    root = common.ROOT / 'band'
    frozen = root / f'{parent}_inputs.json'
    FREEZE(frozen, base, 'report')
    path = root / f'BAND_{parent}.json'
    report = read(path)
    check(all(report[k] == v for k, v in base.items()) and report['inputs_sha256'] == common.sha256(frozen)
          and len(report['runs']) == 12, 'Changed train-band result')
    ref = common.ROOT / 'bootstrap'
    original = read(ref / f'{paired}_inputs.json')
    old_path = ref / f'PAIRED_{paired}.json'
    previous = read(old_path)
    check(all(previous[k] == v for k, v in original.items()) and original['phase'] == paired
          and previous['inputs_sha256'] == common.sha256(ref / f'{paired}_inputs.json')
          and previous['reports'] == base['source_reports'] and len(previous['cache_sha256']) == 60,
          'Changed paired AP reference')
    ids = sorted(truth[0])
    draws = ap.indices(len(ids))
    check(ap.digest(ids) == original['ids_sha256'] and original['draws_sha256'] == base['draws_sha256']
          == hashlib.sha256(draws.astype('<i4').tobytes()).hexdigest(), 'Unpaired image sample')
    reg = {k: base[k] for k in ('dataset', 'target', 'images', 'models', 'seeds', 'split', 'draws_sha256',
                                'draws', 'seed', 'train', 'profile', 'source_reports')}
    reg.update(phase=phase, parent=parent, parent_sha256=common.sha256(path), reference=paired,
               reference_sha256=common.sha256(old_path), ids_sha256=ap.digest(ids), audit_indices=list(ap.AUDIT),
               primary='B INT8 shifted corrected minus original AP50-95', generator='PCG64')
    jobs = []
    for run in report['runs']:
        key = run['role'], run['seed'], run['precision']
        check(key[0] in band.ROLES, 'Unexpected model')
        for view, job in zip(ap.VIEWS, pairs[key]):
            name = '_'.join(map(str, job[0]))
            part = run[view]
            check((*key, view) == job[0] and run['engine_sha256'] == job[3]
                  and part['source_sha256'] == job[2] and abs(part['before_ap'] - job[4]) <= 1e-9,
                  'Source prediction mismatch')
            archive = root / 'runs' / f'{parent}_{name}.json.gz'
            cache = ref / 'runs' / f'{paired}_{name}.npz'
            old_sha = previous['cache_sha256'][name]
            check(not archive.is_symlink() and not cache.is_symlink()
                  and common.sha256(archive) == part['cache_sha256'] and common.sha256(cache) == old_sha,
                  'Changed predictions or AP cache')
            changed = [im['id'] for im, _ in changes[view][1]]
            binding = ap.digest([base, job[0], job[2], job[3]])
            jobs.append((job, archive, binding, changed, part, cache, old_sha))
    check(len(jobs) == len({x[0][0] for x in jobs}) == 24 and len({x[0][3] for x in jobs}) == 12,
          'Missing engine/view')
    return reg, jobs, ids, truth[1], original


def cells_for(rows, ids):
    from pycocotools.coco import COCO
    import unified_eval
    gt = COCO(str(common.annotation_path('val')))
    ev = unified_eval.run_eval(gt, rows, img_ids=ids)
    cells = {c: {x['image_id']: x for x in ev.evalImgs
                 if x is not None and x['category_id'] == c and x['aRng'] == ev.params.areaRng[0]
                 and x['maxDet'] == 100} for c in ev.params.catIds}
    return cells, float(ev.stats[0]) * 100


def validate(cells, ids, direct, expected, values):
    check(abs(direct - expected) <= 1e-9 and abs(ap.stats.sample_ap(cells, ids) * 100 - expected) <= 1e-9,
          'Full-sample AP mismatch')
    draws = ap.indices(len(ids))
    for i in ap.AUDIT:
        check(abs(ap.stats.sample_ap(cells, np.asarray(ids)[draws[i]]) * 100 - values[i]) <= 1e-9,
              'Paired AP replay failed')


def cached(path, signature, cells, ids, action):
    check(not path.is_symlink() and not path.parent.is_symlink(), 'Linked cache output')
    if action == 'run' and not path.exists():
        samples = np.asarray(ids)[ap.indices(len(ids))]
        values = np.array([100 * ap.stats.sample_ap(cells, sample) for sample in samples])
        check(np.isfinite(values).all() and shutil.disk_usage(path.parent).free >= 16 * 2**30 + 2**20,
              'Invalid AP or low space')
        with path.open('xb') as stream:
            np.savez(stream, scores=values, signature=signature, sha256=hashlib.sha256(values.tobytes()).hexdigest())
    return ap.load_scores(path, signature)


def stream(task, reg, ids, cats, original, action):
    job, archive, binding, changed, part, cache, old_sha = task
    key, path, sha, engine, expected = job
    source = read(path)
    ap.verify_prediction(source, ids, key[2], engine, None if key[-1] == 'native' else reg['target'])
    check(common.sha256(path) == sha and common.sha256(cache) == old_sha, 'Original source changed')
    before = ap.load_scores(cache, ap.digest([original, key, sha, engine, expected]))
    cells, point = cells_for(source['results'], ids)
    validate(cells, ids, point, expected, before)
    del cells
    with gzip.open(archive, 'rt', encoding='utf8') as f:
        replacements, timing = band.checked_packet(json.load(f), changed, binding, cats)
    check(common.sha256(archive) == part['cache_sha256'] and timing == part['changed_image_median_ms'],
          'Changed input correction')
    rows = band.substitute(source['results'], ids, replacements)
    cells, point = cells_for(rows, ids)
    name = '_'.join(map(str, key))
    target = common.ROOT / 'runs' / f"{reg['phase']}_{name}.npz"
    signature = ap.digest([reg, key, engine, sha, part['cache_sha256'], old_sha])
    after = cached(target, signature, cells, ids, action)
    validate(cells, ids, point, part['after_ap'], after)
    check(common.sha256(path) == sha, 'Changed predictions')
    return key, np.r_[expected, before], np.r_[point, after], common.sha256(target)


def summarize(scores):
    expected = {(r, s, t, v) for r in band.ROLES for s in ap.SEEDS for t in ap.TAGS for v in ap.VIEWS}
    check(scores.keys() == expected, 'Incomplete paired comparisons')
    series = {}
    for role in band.ROLES:
        for view in ap.VIEWS:
            for tag in ap.TAGS:
                arrays = np.stack([scores[role, s, tag, view] for s in ap.SEEDS])
                check(arrays.shape == (3, 2, ap.DRAWS + 1) and np.isfinite(arrays).all(), 'Bad AP series')
                series[role, view, tag] = arrays
            series[role, view, 'gap'] = series[role, view, 'int8'] - series[role, view, 'fp16']
    results = {}
    for role in (*band.ROLES, 'B-F'):
        results[role] = {}
        for tag in (*ap.TAGS, 'gap'):
            by_view = {}
            gains = {}
            for view in ap.VIEWS:
                x = (series['B', view, tag] - series['F', view, tag] if role == 'B-F'
                     else series[role, view, tag])
                gains[view] = x[:, 1] - x[:, 0]
                by_view[view] = dict(before=ap.estimate(x[:, 0]), after=ap.estimate(x[:, 1]),
                                     gain=ap.estimate(gains[view]))
            by_view['interaction'] = ap.estimate(gains['shifted'] - gains['native'])
            results[role][tag] = by_view
    return results


def process(phase, action, seal):
    reg, tasks, ids, cats, original = register(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(ids), 'images, 24 paired AP streams')
        return
    scores, hashes = {}, {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        work = [pool.submit(stream, task, reg, ids, cats, original, action) for task in tasks]
        for future in work:
            key, before, after, sha = future.result()
            scores[key] = (before, after)
            hashes['_'.join(map(str, key))] = sha
            print('VERIFIED', phase, *key, flush=True)
    check(register(phase) == (reg, tasks, ids, cats, original), 'Changed inputs')
    FREEZE(frozen, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), cache_sha256=hashes, results=summarize(scores))
    FREEZE(common.ROOT / f'BAP_{phase}.json', summary, action)
    print('AUDITED', phase, '24 paired AP streams, 2000 draws, 63 intervals', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('BAP' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(ap.PLANS[PLANS[args.phase][1]])[0]
    if args.action == 'plan':
        print('BAP', dataset)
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
        print('FAILED', args.phase, 'BAP', flush=True)
        raise


if __name__ == '__main__':
    main()
