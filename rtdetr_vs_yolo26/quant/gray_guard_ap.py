"""P11-0..2. Paired AP for the audited mixed-precision stem, using held-out validation images only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_stem_guard as guard, gray_band_ap as bap
from quant.gray_report import check, read

ap = guard.ap
PLANS = {'p110': ('p106', 'p56'), 'p111': ('p107', 'p57'), 'p112': ('p108', 'p58')}
TAGS = ('fp16', 'int8', 'mixed')
PAIRS = {'int8_fp16': ('int8', 'fp16'), 'mixed_fp16': ('mixed', 'fp16'), 'mixed_int8': ('mixed', 'int8')}
ROLES = ('B', 'F')


def upstream_domain(domain, root):
    """Rebuild the producer's paths from its runtime, checking both snapshots independently."""
    layout = common.DATASETS[domain['domain']]
    images = root / layout['root']
    manifest = root.parent / 'source' / 'rtdetr_vs_yolo26' / layout['manifest']
    check(images.samefile(domain['root']) and common.sha256(images / 'annotations' / 'instances_val.json')
          == domain['annotation_sha256'], 'Different producer image domain')
    for path in (manifest, Path(domain['split_manifest'])):
        if domain['split_manifest_sha256'] is None:
            check(not path.exists() and not path.is_symlink(), 'Unexpected split manifest')
        else:
            check(common.sha256(path) == domain['split_manifest_sha256'], 'Producer split manifest changed')
    return dict(domain, root=str(images), split_manifest=str(manifest))


def register(phase):
    """Seal only immutable sources while the upstream GPU chain may still be writing."""
    parent, paired = PLANS[phase]
    inputs = guard.register(parent)
    base, jobs, ids = inputs[:3]
    frozen = common.ROOT / 'guard' / f'{parent}_inputs.json'
    bap.FREEZE(frozen, base, 'report')
    root = common.ROOT / 'bootstrap'
    old = read(root / f'{paired}_inputs.json')
    ref = root / f'PAIRED_{paired}.json'
    summary = read(ref)
    check(all(summary[k] == v for k, v in old.items()) and old['phase'] == paired
          and old['source_phase'] == base['original'] and summary['reports'] == base['source_reports']
          and summary['inputs_sha256'] == common.sha256(root / f'{paired}_inputs.json'),
          'Wrong ordinary paired AP reference')
    check(ap.digest(ids) == old['ids_sha256'] and old['draws_sha256'] == base['draws_sha256']
          == hashlib.sha256(ap.indices(len(ids)).astype('<i4').tobytes()).hexdigest(), 'Draws changed')
    for key, task in jobs.items():
        name = '_'.join(map(str, key))
        check(task[6] == summary['cache_sha256'][name] == common.sha256(task[5]), 'Wrong control cache')
    reg = {k: base[k] for k in ('dataset', 'target', 'images', 'split', 'models', 'seeds', 'draws',
                                'draws_sha256', 'seed', 'tag', 'source_reports')}
    reg.update(phase=phase, parent=parent, parent_inputs_sha256=common.sha256(frozen), reference=paired,
               reference_sha256=common.sha256(ref), generator='PCG64', ids_sha256=old['ids_sha256'],
               audit_indices=list(ap.AUDIT), primary='B shifted mixed minus plain INT8 AP50-95')
    source_domain = upstream_domain(inputs[-1], (common.ROOT / 'guard').resolve(strict=True))
    return reg, base, jobs, ids, source_domain, old


def verify_parent(record, base, reg):
    check(record['inputs_sha256'] == reg['parent_inputs_sha256']
          and all(record[k] == v for k, v in base.items()), 'Changed GPU registration')
    rows = record['runs']
    check([r['role'] + str(r['seed']) for r in rows] == guard.JOBS
          and len({r['engine']['engine_sha256'] for r in rows}) == len(guard.JOBS), 'Incomplete mixed panel')
    return rows


def panel(reg, base, jobs):
    """Verify completed stage and engine receipts before any new bootstrap calculation."""
    root = common.ROOT / 'guard'
    parent = reg['parent']
    path = root / f'GUARD_{parent}.json'
    sha = common.sha256(path)
    rows = verify_parent(read(path), base, reg)
    work = []
    for name, row in zip(guard.JOBS, rows):
        run = root / 'runs' / f'{parent}_{name}'
        bap.FREEZE(run.with_suffix('.json'), row, 'report')
        role, seed = row['role'], row['seed']
        job = jobs[role, seed, 'int8', 'native'][0]
        export, plain, cache, meta = guard.source(job[1].parent, job[3], seed)
        check(meta == base['sources'][name], 'Changed base cache')
        guard.prepare(run, job[1].parent, cache, 'report')
        built, engine = guard.build_guard(run, export, plain, cache, meta, 'report')
        check(engine == row['engine'], 'Wrong mixed engine')
        for view in ap.VIEWS:
            controls = [jobs[role, seed, t, view] for t in ap.TAGS]
            work.append(((role, seed, view), controls, run, export, built, row[view]))
    check(len(work) == 12 and common.sha256(path) == sha, 'Mixed panel changed during validation')
    return sha, work


def control(task, old, ids, expected, target):
    job, _, _, _, _, cache, old_sha = task
    key, path, sha, engine, point = job
    check((expected['ap_pp'], expected['engine_sha256'], expected['predictions_sha256']) == (point, engine, sha)
          and common.sha256(path) == sha and common.sha256(cache) == old_sha, 'Control binding mismatch')
    pred = read(path)
    ap.verify_prediction(pred, ids, key[2], engine, target)
    samples = ap.load_scores(cache, ap.digest([old, key, sha, engine, point]))
    cells, direct = bap.cells_for(pred['results'], ids)
    bap.validate(cells, ids, direct, point, samples)
    return np.r_[point, samples]


def stream(task, reg, binding, ids, domain, old, protocol, action):
    key, controls, run, export, built, receipt = task
    role, seed, view = key
    check([t[0][0] for t in controls] == [(role, seed, t, view) for t in ap.TAGS], 'Crossed views')
    other = domain if view == 'shifted' else None
    data = [control(t, old, ids, receipt[t[0][0][2]], other['domain'] if other else None) for t in controls]
    # Read-only call rechecks prediction tag, fp16_segments, image IDs, software, timing and hashes.
    rows, mixed = guard.inference(run, export, built, other, ids, protocol, 'report')
    check(receipt['mixed'] == dict(mixed, counts=receipt['mixed']['counts']), 'Changed mixed predictions')
    cells, direct = bap.cells_for(rows, ids)
    point = mixed['ap_pp']
    check(abs(direct - point) <= 1e-9 and abs(ap.stats.sample_ap(cells, ids) * 100 - point) <= 1e-9,
          'Mixed full-sample mismatch')
    if action == 'smoke':
        # No mixed result is cached during the preflight.
        draws = ap.indices(len(ids))
        for i in ap.AUDIT:
            score = ap.stats.sample_ap(cells, np.asarray(ids)[draws[i]])
            check(np.isfinite(score) and 0 <= score <= 1 + 1e-12, 'Bad sampled AP')
        return
    signature = ap.digest([reg, binding, key, built['engine_sha256'], mixed['predictions_sha256'], point])
    name = '_'.join(map(str, key))
    path = common.ROOT / 'runs' / f"{reg['phase']}_{name}.npz"
    if action == 'run' and not path.exists():
        guard.space()
    values = bap.cached(path, signature, cells, ids, action)
    bap.validate(cells, ids, direct, point, values)
    return key, np.stack([*data, np.r_[point, values]]), common.sha256(path)


def summarize(data):
    expected = {(a, s, v) for a in ROLES for s in ap.SEEDS for v in ap.VIEWS}
    check(set(data) == expected and ap.TAGS == TAGS[:2], 'Incomplete paired AP')
    samples = {}
    for role in ROLES:
        for view in ap.VIEWS:
            z = np.stack([data[role, s, view] for s in ap.SEEDS])
            check(z.shape == (3, 3, ap.DRAWS + 1) and np.isfinite(z).all()
                  and np.all((z >= 0) & (z <= 100 + 1e-10)), 'Invalid AP series')
            samples[role, view] = z
    for view in ap.VIEWS:
        samples['B-F', view] = samples['B', view] - samples['F', view]
    result = {}
    for role in (*ROLES, 'B-F'):
        contrasts = {}
        for view in ap.VIEWS:
            block = {tag: samples[role, view][:, j] for j, tag in enumerate(TAGS)}
            for name, (a, b) in PAIRS.items():
                block[name] = block[a] - block[b]
            check(np.allclose(block['mixed_fp16'] - block['int8_fp16'], block['mixed_int8'],
                              rtol=0, atol=1e-10), 'Precision contrast error')
            contrasts[view] = block
        contrasts['interaction'] = {k: x - contrasts['native'][k] for k, x in contrasts['shifted'].items()}
        result[role] = {v: {k: ap.estimate(x) for k, x in block.items()} for v, block in contrasts.items()}
    return result


def process(phase, action, seal):
    reg, base, jobs, ids, domain, old = register(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    bap.FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, '6 fixed sources, 24 controls, results bound after handoff')
        return
    if action == 'run':
        guard.space()
    binding, tasks = panel(reg, base, jobs)
    receipt = common.ROOT / f'{phase}_parent.json'
    bap.FREEZE(receipt, dict(phase=reg['parent'], sha256=binding), action)
    scores, hashes = {}, {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(stream, t, reg, binding, ids, domain, old, base['protocol'], action) for t in tasks]
        for future in futures:
            key, values, digest = future.result()
            scores[key] = values
            hashes['_'.join(map(str, key))] = digest
            print('VERIFIED', phase, *key, flush=True)
    check(len(hashes) == 12 and register(phase) == (reg, base, jobs, ids, domain, old)
          and panel(reg, base, jobs)[0] == binding, 'Incomplete or changed inputs')
    bap.FREEZE(frozen, reg, 'report')
    bap.FREEZE(receipt, dict(phase=reg['parent'], sha256=binding), 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), parent_sha256=binding,
                   cache_sha256=hashes, results=summarize(scores))
    if action == 'run':
        guard.space()
    bap.FREEZE(common.ROOT / f'GAP_{phase}.json', summary, action)
    print('AUDITED', phase, '12 mixed and 24 controls, 2000 paired draws, 54 intervals', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or args.exp != ('GAP' if args.action == 'run' else None):
        parser.error('Use check --seal for registration and the queue for run')
    dataset = ap.shift.plan(ap.PLANS[PLANS[args.phase][1]])[0]
    if args.action == 'plan':
        print('GAP', dataset)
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
        print('FAILED', args.phase, 'GAP', flush=True)
        raise


if __name__ == '__main__':
    main()
