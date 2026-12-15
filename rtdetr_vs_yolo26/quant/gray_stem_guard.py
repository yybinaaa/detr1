"""P10-6..8. Keep the three stem convolutions in FP16 using the exact original INT8 cache."""
import argparse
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
from quant import gray_band_coverage as cov, gray_report as audit, precision_segments as segments
from quant.gray_report import check, read

ap, band, shift = cov.ap, cov.band, cov.ap.shift
PLANS = {'p106': ('p103', 'p53'), 'p107': ('p104', 'p54'), 'p108': ('p105', 'p55')}
TAG = segments.artifact_tag('int8', ['stem'])
JOBS = [f'{role}{s}' for s in ap.SEEDS for role in 'BF']
FIELDS = ['same', 'any', 'tp', 'fp']
FREEZE = cov.bap.FREEZE


def space():
    check(shutil.disk_usage(common.ROOT).free >= 16 * 2**30 + 192 * 2**20, 'Low disk space')


def filtered(cache):
    """Independently identify the affected output tensors by ONNX path."""
    lines = cache.splitlines()
    names = [x.rsplit(':', 1)[0].strip() for x in lines[1:] if x.strip()]
    check(len(set(names)) == len(names), 'Repeated calibration tensor')
    expected, kept, dropped = segments.filter_calibration_cache(
        cache, {n for n in names if segments.stage_of(n) == 'stem'})
    check(dropped and 'images' in kept and len(kept) + len(dropped) == len(names),
          'No stem-only scale removal')
    return expected, len(kept), len(dropped)


def source(q, sha, seed):
    export = read(q / 'export.json')
    check(export['family'] == 'rtdetr' and export['seed'] == seed
          and common.sha256(export['onnx']) == export['onnx_sha256'], 'Wrong ONNX source')
    plain, _ = audit.verified_build(q.parent, 'int8', export)
    cache = Path(plain['calibration_cache'])
    check(plain['engine_sha256'] == sha and not plain['fp16_segments']
          and plain['engine_layers_by_stage']['stem']['int8'] > 0
          and plain['artifact_tag'] == 'int8' and plain.get('onnx_variant') is None
          and not plain['calib_domain'] and not plain['scale_override_tag'], 'Unexpected base engine')
    # Some early plain FT builds predate onnx_variant. Require the exact unmodified graph cache key.
    identity = dict(onnx=export['onnx_sha256'], calibration_list=common.sha256(common.calibration_list()),
                    split=plain['split_fingerprint'], family=export['family'], input_size=common.INPUT_SIZE,
                    calibrator='entropy2')
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    check(cache.name == f'int8_calibration_{key}.cache', 'Expected the original unmodified INT8 cache')
    text, kept, dropped = filtered(cache.read_text())
    meta = dict(onnx_sha256=export['onnx_sha256'], export_sha256=common.sha256(q / 'export.json'),
                gate_sha256=common.sha256(q / 'fp32_verification.json'), cache_sha256=common.sha256(cache),
                build_sha256=common.sha256(q / 'int8_build.json'), engine_sha256=sha,
                filtered_sha256=hashlib.sha256(text.encode()).hexdigest(), kept=kept, dropped=dropped)
    return export, plain, cache, meta


def register(phase):
    parent, original = PLANS[phase]
    base, tasks, ids, cats, gt, weights, positives, _ = cov.register(parent)
    root = common.ROOT / 'coverage'
    frozen = root / f'{parent}_inputs.json'
    FREEZE(frozen, base, 'report')
    path = root / f'COV_{parent}.json'
    old = read(path)
    check(all(old[k] == v for k, v in base.items()) and old['inputs_sha256'] == common.sha256(frozen)
          and len(old['runs']) == 24, 'Missing coverage reference')
    controls = {(r['role'], r['seed'], r['precision'], r['view']): r for r in old['runs']}
    jobs = {task[0][0]: task for task in tasks}
    pfile = common.ROOT / 'point' / f"POINT_{base['point']}.json"
    point = read(pfile)
    check(common.sha256(pfile) == base['point_sha256'], 'Changed thresholds')
    cuts = {(r['role'], r['seed']): [f['cutoff'] for f in r['folds']]
            for r in point['runs'] if r['precision'] == 'fp16'}
    folds = band.op.partitions(ids)
    check(ap.digest(folds) == base['folds_sha256'], 'Changed folds')
    labels = {i: f for f, fold in enumerate(folds) for i in fold}
    _, current, other, protocol = shift.manifest(original)
    check(current == ids and other['domain'] == base['target'], 'Wrong validation domain')
    records = {}
    for name in JOBS:
        role, seed = name[0], int(name[1:])
        job = jobs[role, seed, 'int8', 'native'][0]
        _, _, _, records[name] = source(job[1].parent, job[3], seed)
        for view in ap.VIEWS:
            for precision in ap.TAGS:
                key = role, seed, precision, view
                item = jobs[key][0]
                check(common.sha256(item[1]) == item[2] and controls[key]['engine_sha256'] == item[3],
                      'Historical predictions or engine changed')
    reg = {k: base[k] for k in ('dataset', 'target', 'images', 'gt', 'point', 'point_sha256', 'folds_sha256',
                                'draws', 'draws_sha256', 'seed', 'models', 'source_reports', 'seeds', 'split')}
    reg.update(phase=phase, coverage=parent, coverage_sha256=common.sha256(path), original=original,
               sources=records, protocol=protocol, fields=FIELDS, ious=list(cov.IOUS), tag=TAG,
               primary='B shifted uncorrected validation AP50-95 mixed stem minus plain INT8')
    return reg, jobs, ids, cats, gt, weights, positives, controls, cuts, [labels[i] for i in ids], other


def prepare(run, q, cache, action):
    dest = run / 'quant'
    for folder in (run.parent, run, dest):
        check(not folder.is_symlink(), 'Linked output directory')
        if action == 'run':
            folder.mkdir(exist_ok=True)
    for old in (q / 'export.json', q / 'fp32_verification.json', cache):
        link = dest / old.name
        if action == 'run' and not link.exists() and not link.is_symlink():
            link.symlink_to(old)
        check(link.is_symlink() and link.samefile(old), 'Wrong read-only source')
    return dest


def build_guard(run, export, plain, cache, meta, action):
    q = run / 'quant'
    paths = [q / (TAG + tail) for tail in ('.engine', '_build.json', '_layers.json')]
    edited = q / cache.name.replace('int8_', TAG + '_', 1)
    check(not any(x.is_symlink() for x in [*paths, edited])
          and not (q / (TAG + '_rejected.json')).exists(), 'Linked or rejected output')
    if not shift.p1.complete(paths):
        check(action == 'run' and not edited.exists(), 'Missing build or previous incomplete attempt')
        space()
        shift.p1.invoke('engine', export, run, '--precision', 'int8', '--fp16-segments', 'stem',
                        '--require-stem-weights', 'Half')
    gate = audit.require_verified_engine(run, 'int8', TAG)
    built = read(paths[1])
    check(built['fp16_segments'] == ['stem'] and built['required_stem_weights'] == 'Half'
          and built['calibration_cache_reused'] and not built['scale_override_tag'] and built['onnx_variant'] is None
          and built['split_fingerprint'] == gate['split_fingerprint']
          and built['engine_sha256'] != meta['engine_sha256'], 'Incorrect mixed build')
    for key in ('experiment', 'family', 'onnx_sha256', 'calibrator', 'calibration_list_sha256',
                'calibration_images', 'builder_flags', 'tf32', 'profiling_verbosity', 'tensorrt',
                'split_fingerprint', 'calib_domain', 'quantization'):
        check(built[key] == plain[key], 'Changed build protocol: ' + key)
    scales = built['calibration_scales']
    check(Path(scales['base_cache']).samefile(cache)
          and scales['base_cache_sha256'] == common.sha256(cache) == meta['cache_sha256']
          and Path(built['calibration_cache']).samefile(edited)
          and common.sha256(edited) == meta['filtered_sha256']
          and scales['dropped_per_segment'] == {'stem': meta['dropped']}
          and (scales['kept'], scales['dropped']) == (meta['kept'], meta['dropped']), 'Scale audit failed')
    layers = audit.inspect_convolutions(read(paths[2]))
    audit.require_stem_weights(layers, 'Half')
    stage = built['engine_layers_by_stage']
    check(stage['stem']['layers'] > 0 and stage['stem']['int8'] == 0
          and all(stage[x]['int8'] > 0 for x in ('res2', 'res3', 'res4', 'res5')),
          'Expected FP16 stem and INT8 residual stages')
    return built, dict(engine_sha256=built['engine_sha256'], stem_weights=layers['stem_weights'],
                       stages=stage, engine_mib=built['engine_mb'], build_seconds=built['build_seconds'],
                       build_sha256=common.sha256(paths[1]), layers_sha256=common.sha256(paths[2]))


def inference(run, export, built, domain, ids, protocol, action):
    suffix = '_img-' + domain['domain'] if domain else ''
    paths = [run / 'quant' / f'tensorrt_{TAG}{suffix}_{k}.json' for k in shift.OUTPUTS]
    check(not any(p.is_symlink() for p in paths), 'Linked evaluation output')
    if not shift.p1.complete(paths):
        check(action == 'run', 'Missing mixed predictions')
        space()
        extra = ['--image-domain', domain['domain']] if domain else []
        shift.p1.invoke('quant-eval', export, run, '--split', 'val', '--backend', 'tensorrt',
                        '--precision', 'int8', '--fp16-segments', 'stem', *extra)
    metrics, latency, pred = map(read, paths)
    check(Path(metrics['predictions']).samefile(paths[2]) and not pred.get('input_fake_quant')
          and pred['fp16_segments'] == ['stem'] and len(pred['results']) == metrics['detections_in_file'],
          'Wrong mixed prediction record')
    row = audit.verify_evaluation(TAG, built, metrics, latency, pred, ids, domain=domain, split='val')
    env = latency['environment']
    check(latency['execute_only_ms']['warmup'] == 50 and row['timed_runs'] == 300
          and latency['end_to_end_ms']['images'] == len(ids) and built['engine_mb'] == row['engine_mib']
          and env['gpu'] == built['environment']['gpu'] and env['tensorrt'] == built['tensorrt']
          and dict(gpu=env['gpu'], tensorrt=env['tensorrt'], settings=metrics['settings'],
                   device=latency['device'], tf32=built['tf32']) == protocol, 'Incompatible evaluation')
    return pred['results'], dict(row, predictions_sha256=common.sha256(paths[2]),
                                 metrics_sha256=common.sha256(paths[0]), latency_sha256=common.sha256(paths[1]))


def measure(rows, ids, cats, gt, labels, cuts, expected):
    check(all(r['image_id'] in ids and r['category_id'] in cats
              and band.op.errors.SCORE_THRESHOLD <= r['score'] <= 1 for r in rows), 'Invalid detections')
    for det in rows:
        band.op.errors.check_box(det['bbox'])
    point, hits = band.score(rows, (ids, cats, gt), labels, cuts)
    check(abs(point - expected) <= 1e-9, 'COCO AP replay failed')
    matched = cov.measure(rows, ids, cats, gt)[0]
    check(np.all(hits[..., 0] <= matched[..., 0]), 'Inconsistent ceiling')
    return np.concatenate([matched[..., :2], hits], axis=-1)


def evaluate(name, inputs, action):
    reg, jobs, ids, cats, gt, weights, positives, controls, cuts, labels, other = inputs
    role, seed = name[0], int(name[1:])
    first = jobs[role, seed, 'int8', 'native'][0]
    src = first[1].parent
    export, plain, cache, meta = source(src, first[3], seed)
    check(meta == reg['sources'][name], 'Changed base')
    run = common.ROOT / 'runs' / f"{reg['phase']}_{name}"
    prepare(run, src, cache, action)
    built, engine = build_guard(run, export, plain, cache, meta, action)
    result = dict(role=role, seed=seed, engine=engine)
    for view in ap.VIEWS:
        domain = other if view == 'shifted' else None
        mixed, row = inference(run, export, built, domain, ids, reg['protocol'], action)
        values = measure(mixed, ids, cats, gt, labels, cuts[role, seed], row['ap_pp'])
        item = dict(mixed=dict(row, counts=values.sum(0).tolist()))
        for precision in ap.TAGS:
            key = role, seed, precision, view
            job, _, _, _, part, _, _ = jobs[key]
            raw = read(job[1])
            ap.verify_prediction(raw, ids, precision, job[3], None if not domain else domain['domain'])
            before = measure(raw['results'], ids, cats, gt, labels, cuts[role, seed], job[4])
            check(before.sum(0)[:, 2:].tolist() == part['before']
                  and before.sum(0)[:, :2].tolist() == np.array(controls[key]['counts'])[0, :, :2].tolist(),
                  'Changed baseline')
            delta = values - before
            sampled = (weights @ delta.reshape(len(ids), -1)).reshape(len(weights), 2, 4)
            scale = np.column_stack([positives / 100.] * 3 + [weights.sum(1)])
            rates = sampled / scale[:, None, :]
            item[precision] = dict(ap_pp=job[4], engine_sha256=job[3], predictions_sha256=job[2],
                                   counts=before.sum(0).tolist(), mixed_minus_point=rates[0].tolist(),
                                   percentile_95=np.quantile(rates[1:], [.025, .975], axis=0).tolist())
        result[view] = item
    check(meta == source(src, first[3], seed)[3], 'Base model changed while building')
    return result


def process(phase, action, seal, exp):
    inputs = register(phase)
    reg = inputs[0]
    frozen = common.ROOT / f'{phase}_inputs.json'
    FREEZE(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, '6 exports, FP32 gates, base engines, caches, 24 control predictions')
        return
    if action == 'run' and exp != 'AUDIT':
        result = evaluate(exp, inputs, 'run')
        FREEZE(common.ROOT / 'runs' / f'{phase}_{exp}.json', result, 'run')
        print('VERIFIED', phase, exp, '2 views', flush=True)
        return
    runs = []
    for name in JOBS:
        row = evaluate(name, inputs, 'report')
        FREEZE(common.ROOT / 'runs' / f'{phase}_{name}.json', row, 'report')
        runs.append(row)
        print('REPLAY', phase, name, '2 views', flush=True)
    check(len({r['engine']['engine_sha256'] for r in runs}) == 6 and register(phase)[0] == reg,
          'Missing engine or source changes')
    FREEZE(frozen, reg, 'report')
    FREEZE(common.ROOT / f'GUARD_{phase}.json',
           dict(reg, inputs_sha256=common.sha256(frozen), runs=runs), action)
    print('AUDITED', phase, '6 mixed engines, 12 evaluations, 24 control predictions', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp', choices=[*JOBS, 'AUDIT'])
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if (args.seal and args.action != 'check') or bool(args.exp) != (args.action == 'run'):
        parser.error('Only check may seal, and only the queue selects a job')
    dataset = shift.plan(PLANS[args.phase][1])[0]
    if args.action == 'plan':
        for job in [*JOBS, 'AUDIT']:
            print(job, dataset)
        return
    if args.action != 'run' and (common.DATASET != dataset or 'DETR_SPLIT_MANIFEST' in os.environ):
        env = dict(os.environ, DETR_DATASET=dataset, CUDA_VISIBLE_DEVICES='')
        env.pop('DETR_SPLIT_MANIFEST', None)
        subprocess.run([sys.executable, '-Bu', __file__, *sys.argv[1:]], env=env, check=True)
        return
    check(common.DATASET == dataset and 'DETR_SPLIT_MANIFEST' not in os.environ, 'Unexpected dataset')
    try:
        process(args.phase, args.action, args.seal, args.exp)
    except Exception:
        print('FAILED', args.phase, args.exp, flush=True)
        raise


if __name__ == '__main__':
    main()
