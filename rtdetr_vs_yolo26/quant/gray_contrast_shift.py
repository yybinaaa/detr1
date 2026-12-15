"""P5-3..5. Paired validation under a contrast change, without rebuilding engines."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_midpoint as gm, gray_steps as gs, gray_p1 as p1
from quant.gray_report import check, read

PLANS = {
    'p53': ('p50', 'p46', 'neu_det'),
    'p54': ('p51', 'p47', 'neu_det_c050'),
    'p55': ('p52', 'p48', 'lohi_weld_c050'),
}
INPUTS = ('export.json', 'fp32_verification.json') + tuple(
    tag + suffix for tag in gs.PRECISIONS for suffix in ('.engine', '_build.json', '_layers.json'))
OUTPUTS = ('metrics', 'latency', 'predictions')


def plan(phase):
    matched, spatial, target = PLANS[phase]
    source, a, b = gm.MATCHED_SPLITS[matched]
    prior, m, r = gm.SPATIAL_SPLITS[spatial]
    check(source == prior, 'Unpaired parent phases')
    ft = gs.PAIRS[source][1]
    # FT is common to every parent. Read it once from M.
    parents = {ft: ('spatial', spatial, m), a: ('matched', matched, a),
               b: ('matched', matched, b), m: ('spatial', spatial, m), r: ('spatial', spatial, r)}
    return gs.MODELS[ft], target, parents


def grayscale(path, info):
    with Image.open(path) as image:
        check(image.size == (info['width'], info['height']), 'Wrong image geometry')
        rgb = np.asarray(image.convert('RGB'))
        check(np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2]),
              'Expected a grayscale pair')
        return rgb[..., 0].astype(np.float64).ravel()


def paired_digest(native, other, images, low_first):
    digest = hashlib.sha256()
    names = {p.relative_to(other).as_posix() for p in other.rglob('*') if p.is_file()}
    check(len(names) == len(images) and names == {im['file_name'] for im in images}, 'Unpaired validation files')
    for im in sorted(images, key=lambda x: x['file_name']):
        name = im['file_name']
        x, y = grayscale(native / name, im), grayscale(other / name, im)
        full, low = (y, x) if low_first else (x, y)
        check(abs(full.mean() - low.mean()) <= 1 and abs(full.std() * .5 - low.std()) <= 1
              and min(full.std(), low.std()) > 0 and np.corrcoef(full, low)[0, 1] > .99,
              f'{name}: unexpected contrast pair')
        digest.update(name.encode() + b'\0' + common.sha256(other / name).encode() + b'\0')
    return digest.hexdigest()


def manifest(phase):
    dataset, target, parents = plan(phase)
    check(common.DATASET == dataset, 'Wrong source dataset')
    ids, fp = gs.validation()
    other, record = common.sibling_root(target, 'val')
    digest = paired_digest(common.DATA_ROOT / 'images/val', other / 'images/val',
                           read(common.annotation_path('val'))['images'], dataset.endswith('_c050'))
    ref = common.ROOT / 'matched/NEU-KDG18_p1.json'
    check(common.sha256(ref) == gs.p2.P1_SHA['NEU-KDG18'], 'Changed measurement protocol')
    base = dict(dataset=dataset, split='val', images=len(ids), annotations_sha256=fp['instances_val.json'],
                images_sha256=fp['images/val'], calibration_sha256=common.sha256(common.calibration_list()))
    inputs, endpoints = {}, None
    for mount, parent, model in dict.fromkeys(parents.values()):
        path = common.ROOT / mount / f'{model}_{parent}_inputs.json'
        data = read(path)
        source, _, kind, part = gm.recipe(parent, model)
        stq, ft, start = gs.PAIRS[source]
        check(kind == 'crossover' and [s['seed'] for s in data['seeds']] == [42, 43, 44], 'Wrong parent seeds')
        stamps = [s['endpoints'] for s in data['seeds']]
        check(all(set(row) == {ft, stq} for row in stamps)
              and (endpoints is None or endpoints == stamps), 'Different endpoints')
        endpoints = stamps
        expected = dict(base, phase=parent, experiment=model, source_phase=source, template=ft, start=start,
                        seeds=data['seeds'], source_inputs_sha256={exp: common.sha256(
                            common.ROOT / mount / f'{exp}_{source}_inputs.json') for exp in (stq, ft)},
                        **gm.provenance(part))
        check(data == expected, f'{model}: changed native inputs')
        inputs[path.name] = common.sha256(path)
    return (dict(base, phase=phase, target=target, shifted_images_sha256=digest, parents=inputs,
                 protocol_sha256=common.sha256(ref)), ids, record, read(ref)['protocol'])


def parent_runs(path, frozen, digest, protocol):
    check(common.sha256(frozen) == digest, 'Changed parent input digest')
    data = read(path)
    rows = data.pop('runs')
    check(data.pop('inputs_sha256') == digest and data.pop('protocol') == protocol
          and data.pop('evaluations') == 18 and data.pop('historical') == 12, 'Wrong parent report')
    data['seeds'] = [{k: v for k, v in row.items() if k != 'results'} for row in rows]
    check(read(frozen) == data, 'Parent results do not match frozen inputs')
    return rows


def bind_inputs(run, source, create):
    q = run / 'quant'
    for directory in (run.parent, run, q):
        check(not directory.is_symlink(), 'Refusing linked output directory')
        if create:
            directory.mkdir(exist_ok=True)
    for name in INPUTS:
        link, old = q / name, source / 'quant' / name
        check(old.is_file(), f'Missing native input {name}')
        if create and not link.exists() and not link.is_symlink():
            link.symlink_to(old)
        check(link.is_symlink() and link.is_file() and link.samefile(old), f'Wrong engine input {name}')
    return q


def shifted(q, action, export, tag, build, record, ids, protocol):
    target = record['domain']
    paths = [q / f'tensorrt_{tag}_img-{target}_{k}.json' for k in OUTPUTS]
    check(not any(p.is_symlink() for p in paths), 'Linked output file')
    if action == 'run' and not p1.complete(paths):
        check(shutil.disk_usage(q).free >= 16 * 2**30 + 64 * 2**20, 'Low disk space')
    gs.ensure(paths, action, 'quant-eval', export, q.parent, '--split', 'val', '--backend',
              'tensorrt', '--precision', tag, '--image-domain', target)
    row, current = p1.evaluation(paths, tag, build, record, ids, split='val')
    check(current == protocol, 'Different shifted evaluation protocol')
    return row


def evaluate(phase, exp, action, inputs, ids, record, protocol):
    mount, parent, model = plan(phase)[2][exp]
    root = common.ROOT / mount
    path, frozen = root / f'{model}_{parent}.json', root / f'{model}_{parent}_inputs.json'
    if action == 'check' and not path.exists() and mount == 'matched':
        # The preceding queue may still be measuring this model.
        print('PENDING', phase, exp, parent, flush=True)
        return []
    parent_sha = common.sha256(path)
    rows = parent_runs(path, frozen, inputs['parents'][frozen.name], protocol)
    ft = gs.PAIRS[gm.recipe(parent, model)[0]][1]
    runs, engines = [], []
    for row in rows:
        seed = row['seed']
        name = f'{exp}_s{seed}'
        source = root / ('runs' if exp == ft else 'crossover') / name
        step = 3000 if exp == ft else 'crossover'
        checkpoint = row['endpoints'][ft]['checkpoints']['3000'] if exp == ft else row['checkpoint_sha256']
        export, gate, _ = gs.prepare(source, ft, seed, step, checkpoint, 'report', len(ids))
        result = dict(onnx_sha256=export['onnx_sha256'], verification_sha256=gate)
        if exp != ft:
            result['fp32_verification_math'] = dict(tf32=False, batch_size=1)
        builds = {}
        for tag in gs.PRECISIONS:
            build, meta = gs.tf.engine(source, tag, export, parent, 'report')
            builds[tag] = build
            files = [source / 'quant' / f'tensorrt_{tag}_{k}.json' for k in OUTPUTS]
            native, current = p1.evaluation(files, tag, build, None, ids, split='val')
            check(current == protocol, 'Different native evaluation protocol')
            engines.append(meta['engine_sha256'])
            result[tag] = dict(engine=meta, **native)
        check(result == row['results'][exp], f'{name}: changed native engine or measurements')
        if action == 'check':
            continue
        q = bind_inputs(common.ROOT / 'runs' / name, source, action == 'run')
        pair = dict(seed=seed, checkpoint_sha256=checkpoint, onnx_sha256=export['onnx_sha256'],
                    verification_sha256=gate)
        for tag in gs.PRECISIONS:
            other = shifted(q, action, export, tag, builds[tag], record, ids, protocol)
            engine = result[tag].pop('engine')
            pair[tag] = dict(engine=engine, native=result[tag], shifted=other)
            print('VERIFIED', phase, name, tag, record['domain'], len(ids), flush=True)
        runs.append(pair)
    check(len(engines) == len(set(engines)) == 6 and common.sha256(path) == parent_sha,
          'Missing, repeated or changed native results')
    if action != 'check':
        check(manifest(phase) == (inputs, ids, record, protocol), 'Validation inputs changed')
        report = dict(inputs, experiment=exp, parent_report=path.name, parent_sha256=parent_sha,
                      protocol=protocol, runs=runs, evaluations=12, historical=6,
                      inputs_sha256=common.sha256(common.ROOT / f'{phase}_inputs.json'))
        gs.tf.freeze(common.ROOT / f'{exp}_{phase}.json', report, action)
        print('AUDITED', phase, exp, '6 paired engines, 6 new validation evaluations', flush=True)
    return engines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', required=True, choices=PLANS)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    phase, action = args.phase, args.action
    dataset, _, parents = plan(phase)
    if args.seal and action != 'check':
        parser.error('Only check may seal inputs')
    if (action == 'run' and args.exp not in parents) or (action != 'run' and args.exp is not None):
        parser.error('Select exactly one model for a queue run, all models for other actions')
    if action == 'plan':
        for exp in parents:
            print(exp, dataset)
        return
    os.environ.update(AUTOGIT='0', AUTOGIT_PUSH='0')
    if action != 'run' and (common.DATASET != dataset or 'DETR_SPLIT_MANIFEST' in os.environ):
        env = dict(os.environ, DETR_DATASET=dataset)
        env.pop('DETR_SPLIT_MANIFEST', None)
        subprocess.run([sys.executable, '-Bu', __file__, *sys.argv[1:]], env=env, check=True)
        return
    check('DETR_SPLIT_MANIFEST' not in os.environ, 'Unexpected split override')
    data = manifest(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    if not args.seal:
        gs.tf.freeze(frozen, data[0], 'report')
    engines = []
    for exp in ([args.exp] if args.exp else parents):
        try:
            engines.extend(evaluate(phase, exp, action, *data))
        except Exception:
            print('FAILED', phase, exp, flush=True)
            raise
    check(len(engines) == len(set(engines)), 'Repeated engine across models')
    if action == 'check':
        if args.seal:
            gs.tf.freeze(frozen, data[0], 'run')
        print('CHECKED', phase, len(engines), 'available native engines of 30')
    elif action == 'report':
        check(len(engines) == 30, 'Incomplete paired comparison')
        print('PAIRED', phase, '30 unique engines, 60 validation measurements')


if __name__ == '__main__':
    main()
