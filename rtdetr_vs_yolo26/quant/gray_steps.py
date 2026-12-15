"""P3. Compare two frozen EMA checkpoints on validation with real TensorRT engines."""
import argparse
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_p1 as p1, gray_p2 as p2, gray_transfer as tf
from quant.gray_report import check, read
from quant.fp32_verification import (DEFAULT_TOLERANCE, DEFAULT_CLASS_TOLERANCE,
                                     DEFAULT_RECALL_TOLERANCE, require_verified_fp32)

PAIRS = dict(zip(('p30', 'p31', 'p32'), tf.PAIRS))
MODELS = {**tf.NEU_MODELS, **tf.LW_MODELS}
PRECISIONS = ('fp16', 'int8')
STEPS = (1500, 3000)
MIDPOINT = 'midpoint'
DERIVED = (MIDPOINT, 'crossover')


def validation():
    fingerprint = common.verify_split()
    images = read(common.annotation_path('val'))['images']
    ids = sorted(x['id'] for x in images)
    n = 484 if common.DATASET == 'lohi_weld' else 180
    check(len(ids) == len(set(ids)) == len({x['file_name'] for x in images}) == n, 'Incomplete validation')
    check(fingerprint['instances_val.json'] == common.sha256(common.annotation_path('val')), 'Changed labels')
    return ids, fingerprint


def checkpoints(exp, seed, size):
    name = f'{exp}_s{seed}'
    root = common.ROOT / 'runs'
    end, mid = root / name, common.ROOT / 'mid' / name
    train = tf.training(root, exp, seed)
    steps = read(end / 'qat_steps.json')
    check(set(steps) == {'0', '1500', '3000'} and all(x['val_images'] == size for x in steps.values()),
          f'{name}: wrong training log')
    cfg = read(end / 'config.json')
    check(cfg['comparison']['experiment'] == exp and train == cfg['qat'], f'{name}: config mismatch')
    for file in ('config.json', 'comparison_run.json'):
        check(common.sha256(mid / file) == common.sha256(end / file), f'{name}: {file} changed')
    meta = read(mid / 'comparison_run.json')
    check((meta['experiment']['id'], meta['seed']) == (exp, seed), f'{name}: wrong experiment or seed')
    records = {}
    for step, run in zip(STEPS, (mid, end)):
        expected = steps[str(step)]
        path = run / f'step_{step:06d}.pth'
        check(path.samefile(expected['checkpoint']) and common.sha256(path) == expected['checkpoint_sha256'],
              f'{name}: wrong checkpoint for step {step}')
        records[str(step)] = expected['checkpoint_sha256']
    check(len(set(records.values())) == 2, f'{name}: duplicate checkpoint')
    old = read(end / 'quant/export.json')
    check(old['checkpoint_sha256'] == records['3000'], 'Wrong final export')
    baseline = {t: read(end / f'quant/{t}_build.json')['engine_sha256'] for t in PRECISIONS}
    return dict(seed=seed, training=train, checkpoints=records, original_engines=baseline,
                config_sha256=common.sha256(mid / 'config.json'), log_sha256=common.sha256(end / 'qat_steps.json'))


def snapshot(exp, size, fingerprint):
    return dict(experiment=exp, dataset=common.DATASET, split='val', images=size,
                annotations_sha256=fingerprint['instances_val.json'], images_sha256=fingerprint['images/val'],
                calibration_sha256=common.sha256(common.calibration_list()),
                seeds=[checkpoints(exp, s, size) for s in p1.SEEDS])


def ensure(files, action, stage, info, run, *args):
    if p1.complete(files):
        return True
    if action == 'check':
        return False
    check(action == 'run', f'Missing {files[0]}')
    check(not run.is_symlink() and not any(p.parent.is_symlink() for p in files),
          f'Refusing to write into a linked run: {run}')
    p1.invoke(stage, info, run, *args)
    check(p1.complete(files), f'{stage} did not produce {files[0]}')
    return True


def check_limits(gate, exp, seed, size):
    check((gate['experiment'], gate['seed'], gate['images']) == (exp, seed, size), 'Wrong validation gate')
    for key, limit in [('tolerance', DEFAULT_TOLERANCE), ('class_tolerance', DEFAULT_CLASS_TOLERANCE),
                       ('recall_tolerance', DEFAULT_RECALL_TOLERANCE)]:
        check(0 <= gate[key] <= limit, f'Invalid {key} in FP32 check')


def failed_gate(run, exp, seed, size, checkpoint_sha):
    """Allow one isolated retry of a metric mismatch, never an export or data error."""
    source = run / 'initial_fp32_failure.json'
    if not source.is_symlink() and not source.exists():
        return None
    check(source.is_symlink() and not run.is_symlink(), 'Expected a link to the original failed verification')
    original = source.resolve(strict=True)
    check(original.name == 'fp32_verification.json' and original.parent != (run / 'quant').resolve(),
          'Recheck must use a separate output directory')
    gate = read(original)
    check_limits(gate, exp, seed, size)
    check(gate['status'] == 'failed' and gate['full_validation'] is True
          and gate['error'].startswith('FP32 metric mismatch: ') and gate['split_fingerprint'] == common.verify_split(),
          'Only a full FP32 metric mismatch on this split is eligible')
    bindings = gate['bindings']
    check(set(bindings) == {'onnx', 'checkpoint', 'export', 'annotations', 'reference_metrics',
                            'candidate_metrics', 'reference_predictions', 'candidate_predictions'},
          'Incomplete original verification')
    for name, binding in bindings.items():
        check(common.sha256(binding['path']) == binding['sha256'], f'Original {name} changed')
    check(bindings['checkpoint']['sha256'] == checkpoint_sha, 'Wrong original checkpoint')
    for key, file in [('onnx', 'model.onnx'), ('export', 'export.json')]:
        check((run / 'quant' / file).samefile(bindings[key]['path']), f'Expected the original {file}')
    for side in ('reference', 'candidate'):
        check('tf32' not in read(Path(bindings[side + '_predictions']['path'])), 'Strict verification already tried')
    return common.sha256(original)


def verify_gate(run, exp, seed, size, strict=False):
    gate = require_verified_fp32(run)
    check_limits(gate, exp, seed, size)
    if strict:
        for key, file in [('reference_predictions', 'eval/custom_predictions.json'),
                          ('candidate_predictions', 'quant/onnxruntime_fp32_predictions.json')]:
            path = run / file
            check(path.samefile(gate['bindings'][key]['path']), 'Wrong strict verification binding')
            prediction = read(path)
            check(prediction.get('tf32') is False and prediction.get('batch_size') == 1,
                  'Strict verification needs matched FP32 math and batch one')
    return common.sha256(run / 'quant/fp32_verification.json')


def prepare(run, exp, seed, step, checkpoint_sha, action, size):
    q = run / 'quant'
    check(step in (*STEPS, *DERIVED), 'Unknown validation checkpoint')
    checkpoint = run / (f'{step}.pth' if step in DERIVED else f'step_{step:06d}.pth')
    info = {'experiment': exp, 'seed': seed}
    initial = None
    if step in (1500, *DERIVED):
        if step == 1500:
            initial = failed_gate(run, exp, seed, size, checkpoint_sha)
        strict = ('--strict-fp32',) if initial or step in DERIVED else ()
        reference = ('--batch-size', '1', *strict) if strict else ()
        ev = [run / f'eval/custom_{x}.json' for x in ('metrics', 'predictions')]
        model = [q / 'model.onnx', q / 'export.json']
        ort = [q / f'onnxruntime_fp32_{x}.json' for x in ('metrics', 'predictions', 'latency')]
        ort.append(q / 'fp32_verification.json')
        if not ensure(ev, action, 'evaluate', info, run, '--weights', str(checkpoint), '--split', 'val', *reference):
            return None
        if not ensure(model, action, 'export', info, run, '--weights', str(checkpoint)):
            return None
        if not ensure(ort, action, 'quant-eval', info, run, '--backend', 'onnxruntime',
                      '--precision', 'fp32', '--split', 'val', *strict):
            return None
    export = read(q / 'export.json')
    check((export['experiment'], export['seed'], export['family']) == (exp, seed, 'rtdetr')
          and not export.get('quantization') and export['weights'] == 'EMA'
          and export['checkpoint_sha256'] == checkpoint_sha and checkpoint.samefile(export['checkpoint'])
          and common.sha256(q / 'model.onnx') == export['onnx_sha256'], f'{run.name}: wrong export')
    return export, verify_gate(run, exp, seed, size, strict=bool(initial) or step in DERIVED), initial


def measure(run, export, phase, step, tag, action, ids, prior, protocol):
    q = run / 'quant'
    if step in (1500, *DERIVED):
        build_files = [q / (tag + suffix) for suffix in ('.engine', '_layers.json', '_build.json')]
        check(not (q / f'{tag}_rejected.json').exists(), f'{tag}: rejected engine')
        if not ensure(build_files, action, 'engine', export, run, '--precision', tag,
                      '--require-stem-weights', 'Int8' if tag == 'int8' else 'Half'):
            return None
    build, meta = tf.engine(run, tag, export, phase, 'report')
    if step == 3000:
        check(meta['engine_sha256'] == prior[tag], 'Final engine changed')
    paths = [q / f'tensorrt_{tag}_{k}.json' for k in ('metrics', 'latency', 'predictions')]
    if not ensure(paths, action, 'quant-eval', export, run, '--split', 'val', '--backend', 'tensorrt',
                  '--precision', tag):
        return None
    row, current = p1.evaluation(paths, tag, build, None, ids, split='val')
    check(current == protocol, f'{run.name}: protocol mismatch')
    print('VERIFIED', phase, run.name, step, tag, 'val', len(ids), flush=True)
    return {'engine': meta, **row}

def process(phase, exp, action, seal):
    root = common.ROOT
    check(exp in PAIRS[phase][:2] and common.DATASET == MODELS[exp], 'Wrong experiment or data')
    ids, fp = validation()
    reference = root / 'NEU-KDG18_p1.json'
    check(common.sha256(reference) == p2.P1_SHA['NEU-KDG18'], 'Changed measurement protocol')
    protocol = read(reference)['protocol']
    manifest = snapshot(exp, len(ids), fp)
    frozen = root / f'{exp}_{phase}_inputs.json'
    if not seal:
        tf.freeze(frozen, manifest, 'report')
    runs, failed = [], []
    for row in manifest['seeds']:
        seed = row['seed']
        name = f'{exp}_s{seed}'
        outputs = {}
        for step in (3000, 1500):
            run = root / ('mid' if step == 1500 else 'runs') / name
            try:
                check(action != 'run' or shutil.disk_usage(root).free >= 16 * 2**30, 'Low disk space')
                prepared = prepare(run, exp, seed, step, row['checkpoints'][str(step)], action, len(ids))
                if prepared is None:
                    continue
                export, gate_sha, initial = prepared
                output = {'onnx_sha256': export['onnx_sha256'], 'verification_sha256': gate_sha}
                if initial:
                    output['fp32_recheck'] = dict(initial_failure_sha256=initial, tf32=False, batch_size=1)
                for tag in PRECISIONS:
                    measured = measure(run, export, phase, step, tag, action, ids, row['original_engines'], protocol)
                    if measured is not None:
                        output[tag] = measured
                outputs[str(step)] = output
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError):
                traceback.print_exc()
                failed.append((name, step))
                print('FAILED', phase, name, step, flush=True)
        runs.append(dict(row, results=outputs))
    check(not failed, f'Failed checkpoints: {failed}')
    if action == 'check':
        if seal:
            tf.freeze(frozen, manifest, 'run')
        print('CHECKED', phase, exp, '6 checkpoints and 6 original engines')
        return
    total = sum(tag in cell for r in runs for cell in r['results'].values() for tag in PRECISIONS)
    check(total == 12, 'Incomplete TensorRT validation')
    check(validation() == (ids, fp) and snapshot(exp, len(ids), fp) == manifest, 'Inputs changed during evaluation')
    report = {k: v for k, v in manifest.items() if k != 'seeds'}
    report.update(phase=phase, protocol=protocol, evaluations=total, runs=runs,
                  inputs_sha256=common.sha256(frozen))
    tf.freeze(root / f'{exp}_{phase}.json', report, action)
    print('AUDITED', phase, exp, total, 'val evaluations, 6 new engines, 6 reused', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'report', 'check', 'plan'))
    parser.add_argument('--phase', choices=PAIRS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if args.seal and args.action != 'check':
        parser.error('Only check may seal inputs')
    os.environ.update(AUTOGIT='0', AUTOGIT_PUSH='0')
    experiments = PAIRS[args.phase][:2]
    if args.action == 'plan':
        for exp in experiments:
            print(exp, MODELS[exp])
    elif args.exp:
        process(args.phase, args.exp, args.action, args.seal)
    elif args.action == 'run':
        parser.error('Use run_gray_transfer.sh for the GPU queue')
    else:
        failed = []
        for exp in experiments:
            env = dict(os.environ, DETR_DATASET=MODELS[exp])
            env.pop('DETR_SPLIT_MANIFEST', None)
            cmd = [sys.executable, '-Bu', __file__, args.action, '--phase', args.phase, '--exp', exp]
            if subprocess.call(cmd + (['--seal'] if args.seal else []), env=env):
                failed.append(exp)
        if failed:
            raise SystemExit(f'Failed: {failed}')


if __name__ == '__main__':
    main()
