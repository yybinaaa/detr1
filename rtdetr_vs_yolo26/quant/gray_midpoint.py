"""P3-3 to P3-5. One fixed, equal-weight EMA midpoint per paired training seed."""
import argparse
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_steps as gs
from quant.gray_report import check, read

PLANS = {
    'p33': ('p30', 'NEUC050-MID18A'),
    'p34': ('p31', 'NEU-MIDKDG18'),
    'p35': ('p32', 'LW-MIDKDG18'),
}


def midpoint(left, right):
    """Average the plain EMA in float64 then round once. Keep shared counters exactly."""
    import torch
    check(left and left.keys() == right.keys(), 'EMA keys differ')
    output = {}
    for name, x in left.items():
        y = right[name]
        check(x.shape == y.shape and x.dtype == y.dtype, f'{name}: incompatible tensors')
        if x.dtype == torch.float32:
            check(torch.isfinite(x).all() and torch.isfinite(y).all(), f'{name}: non-finite input')
            output[name] = ((x.double() + y.double()) * 0.5).float()
        else:
            check(x.dtype == torch.int64 and torch.equal(x, y), f'{name}: expected identical integer buffers')
            output[name] = x.clone()
    return output


def weights(name, seed, rows, create):
    import torch
    root = common.ROOT
    dest = root / 'midpoint' / f'{name}_s{seed}'
    check(dest.is_dir() and not dest.is_symlink(), 'Expected isolated midpoint directory')
    endpoints = {}
    hashes = {}
    for exp, row in rows.items():
        path = root / 'runs' / f'{exp}_s{seed}' / 'step_003000.pth'
        hashes[exp] = row['checkpoints']['3000']
        check(common.sha256(path) == hashes[exp], 'Endpoint digest mismatch')
        state = torch.load(path, map_location='cpu', weights_only=False)
        check((state['experiment'], state['seed'], state['updates']) == (exp, seed, 3000), 'Endpoint mismatch')
        endpoints[exp] = (state['epoch'], state['ema'])
    (epoch, left), (other_epoch, right) = endpoints.values()
    check(epoch == other_epoch and len(set(hashes.values())) == 2, 'Unpaired endpoints')
    mixed = midpoint(left, right)
    meta = dict(experiment=name, seed=seed, epoch=epoch, endpoints=hashes, stq_fraction=0.5)
    destfile = dest / 'midpoint.pth'
    check(not destfile.is_symlink(), 'Midpoint cannot be an alias')
    if create and not destfile.exists():
        with destfile.open('xb') as f:
            torch.save(dict(meta, ema=mixed), f)
    saved = torch.load(destfile, map_location='cpu', weights_only=True)
    tensors = saved.pop('ema')
    check(saved == meta and tensors.keys() == mixed.keys(), 'Midpoint metadata mismatch')
    for k, v in tensors.items():
        check(v.dtype == mixed[k].dtype and torch.equal(v, mixed[k]), f'{name}: wrong midpoint at {k}')
    return common.sha256(destfile)


def inputs(phase, size, fp, create=False):
    root = common.ROOT
    source, name = PLANS[phase]
    stq, ft, start = gs.PAIRS[source]
    check(common.DATASET == gs.MODELS[stq] == gs.MODELS[ft], 'Wrong validation dataset')
    parents = {}
    snapshot = {}
    for exp in (stq, ft):
        path = root / f'{exp}_{source}_inputs.json'
        snapshot[exp] = gs.snapshot(exp, size, fp)
        gs.tf.freeze(path, snapshot[exp], 'report')
        parents[exp] = common.sha256(path)
    seeds = []
    for a, b in zip(snapshot[stq]['seeds'], snapshot[ft]['seeds']):
        check(a['seed'] == b['seed'] and a['training']['start_sha256'] == b['training']['start_sha256'],
              'Mismatched seed or starting checkpoint')
        seed = a['seed']
        folder = root / 'midpoint' / f'{name}_s{seed}'
        # Only the architecture and data configuration are borrowed from FT.
        template = root / 'mid' / f'{ft}_s{seed}'
        for file in ('config.json', 'comparison_run.json', 'experiment_config'):
            check((folder / file).samefile(template / file), 'Wrong inference template')
        check(not create or shutil.disk_usage(root).free >= 16 * 2**30, 'Low disk space')
        rows = {stq: a, ft: b}
        digest = weights(name, seed, rows, create)
        seeds.append(dict(seed=seed, endpoints=rows, checkpoint_sha256=digest))
    check([x['seed'] for x in seeds] == [42, 43, 44], 'Incomplete seeds')
    return dict(phase=phase, experiment=name, template=ft, start=start, source_phase=source,
                source_inputs_sha256=parents, stq_fraction=0.5, dataset=common.DATASET, split='val',
                images=size, annotations_sha256=fp['instances_val.json'], images_sha256=fp['images/val'],
                calibration_sha256=common.sha256(common.calibration_list()), seeds=seeds)


def evaluate(phase, entry, ids, protocol, action):
    root = common.ROOT
    source, name = PLANS[phase]
    ft = gs.PAIRS[source][1]
    seed = entry['seed']
    data = {}
    for exp, row in entry['endpoints'].items():
        run = root / 'runs' / f'{exp}_s{seed}'
        export, gate, _ = gs.prepare(run, exp, seed, 3000, row['checkpoints']['3000'], 'report', len(ids))
        result = dict(onnx_sha256=export['onnx_sha256'], verification_sha256=gate)
        for tag in gs.PRECISIONS:
            if action == 'check':
                # The preceding queue may still be writing the validation results.
                _, engine = gs.tf.engine(run, tag, export, phase, 'report')
                check(engine['engine_sha256'] == row['original_engines'][tag], 'Changed endpoint engine')
            else:
                result[tag] = gs.measure(run, export, phase, 3000, tag, 'report', ids,
                                         row['original_engines'], protocol)
        data[exp] = result
    run = root / 'midpoint' / f'{name}_s{seed}'
    check(action != 'run' or shutil.disk_usage(root).free >= 16 * 2**30, 'Low disk space')
    prepared = gs.prepare(run, ft, seed, gs.MIDPOINT, entry['checkpoint_sha256'], action, len(ids))
    if prepared is None:
        return None
    export, gate, _ = prepared
    result = dict(onnx_sha256=export['onnx_sha256'], verification_sha256=gate,
                  fp32_verification_math=dict(tf32=False, batch_size=1))
    for tag in gs.PRECISIONS:
        result[tag] = gs.measure(run, export, phase, gs.MIDPOINT, tag, action, ids, None, protocol)
    data[name] = result
    return data


def process(phase, action, seal):
    root = common.ROOT
    name = PLANS[phase][1]
    ids, fp = gs.validation()
    ref = root / 'NEU-KDG18_p1.json'
    check(common.sha256(ref) == gs.p2.P1_SHA['NEU-KDG18'], 'Changed measurement protocol')
    protocol = read(ref)['protocol']
    frozen = root / f'{name}_{phase}_inputs.json'
    manifest = inputs(phase, len(ids), fp, create=seal)
    if not seal:
        gs.tf.freeze(frozen, manifest, 'report')
    runs, failed = [], []
    for row in manifest['seeds']:
        try:
            results = evaluate(phase, row, ids, protocol, action)
            runs.append(dict(row, results=results))
        except (OSError, KeyError, ValueError, subprocess.CalledProcessError):
            traceback.print_exc()
            failed.append(row['seed'])
            print('FAILED', phase, name, row['seed'], flush=True)
    check(not failed, f'Incomplete seeds: {failed}')
    if action == 'check':
        if seal:
            gs.tf.freeze(frozen, manifest, 'run')
        print('CHECKED', phase, name, '3 midpoints, 12 existing engines')
        return
    check(gs.validation() == (ids, fp) and inputs(phase, len(ids), fp) == manifest, 'Inputs changed')
    engines = [r[tag]['engine']['engine_sha256'] for run in runs
               for r in run['results'].values() for tag in gs.PRECISIONS]
    check(len(engines) == len(set(engines)) == 18, 'Missing or repeated engine')
    report = {k: v for k, v in manifest.items() if k != 'seeds'}
    report.update(protocol=protocol, evaluations=18, historical=12, runs=runs,
                  inputs_sha256=common.sha256(frozen))
    gs.tf.freeze(root / f'{name}_{phase}.json', report, action)
    print('AUDITED', phase, name, '18 val evaluations, 6 new, 12 existing', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', required=True, choices=PLANS)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    source, name = PLANS[args.phase]
    dataset = gs.MODELS[gs.PAIRS[source][0]]
    if args.seal and args.action != 'check':
        parser.error('Only the input check may create midpoints')
    if args.action == 'plan':
        print(name, dataset)
        return
    if args.action == 'run' and not args.exp:
        parser.error('Use run_gray_transfer.sh for GPU evaluation')
    os.environ.update(AUTOGIT='0', AUTOGIT_PUSH='0')
    if args.exp is None:
        env = dict(os.environ, DETR_DATASET=dataset)
        env.pop('DETR_SPLIT_MANIFEST', None)
        subprocess.run([sys.executable, '-Bu', __file__, args.action, '--phase', args.phase, '--exp', name]
                       + (['--seal'] if args.seal else []), env=env, check=True)
        return
    check(args.exp == name and common.DATASET == dataset, 'Wrong model or data')
    process(args.phase, args.action, args.seal)


if __name__ == '__main__':
    main()
