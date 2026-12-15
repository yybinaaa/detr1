"""Fixed EMA midpoints and reciprocal stem crossovers on paired validation runs."""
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
CROSSOVERS = {
    'p36': ('p30', 'NEUC050-XSTEM18A', 'NEUC050-XREST18A'),
    'p37': ('p31', 'NEU-XSTEMKDG18', 'NEU-XRESTKDG18'),
    'p38': ('p32', 'LW-XSTEMKDG18', 'LW-XRESTKDG18'),
}
STEM_PREFIX = 'backbone.conv1.'
STEM_KEYS = {f'{STEM_PREFIX}conv1_{i}.{suffix}' for i in range(1, 4)
             for suffix in ('conv.weight', 'norm.weight', 'norm.bias', 'norm.running_mean',
                            'norm.running_var', 'norm.num_batches_tracked')}


def recipe(phase, exp=None):
    if phase in PLANS:
        source, name = PLANS[phase]
        check(exp in (None, name), 'Unexpected midpoint model')
        return source, name, gs.MIDPOINT, None
    source, stem, rest = CROSSOVERS[phase]
    check(exp in (stem, rest), 'A crossover must specify which part comes from STQ')
    return source, exp, 'crossover', 'stem' if exp == stem else 'rest'


def provenance(part):
    if part is None:
        return dict(stq_fraction=0.5)
    check(part in ('stem', 'rest'), 'Unknown STQ partition')
    return dict(stq_partition=part, stem_prefix=STEM_PREFIX, stem_tensors=len(STEM_KEYS))


def combine(left, right, part=None):
    """Left is STQ, right is FT. Copy whole tensors for crossovers, including all buffers."""
    import torch
    check(left and left.keys() == right.keys(), 'EMA keys differ')
    if part is not None:
        check(part in ('stem', 'rest'), 'Unknown STQ partition')
        check({k for k in left if k.startswith(STEM_PREFIX)} == STEM_KEYS, 'Unexpected stem layout')
        for keys in (STEM_KEYS, left.keys() - STEM_KEYS):
            check(any(not torch.equal(left[k], right[k]) for k in keys), 'Identical partition')
    output = {}
    for name, x in left.items():
        y = right[name]
        check(x.shape == y.shape and x.dtype == y.dtype, f'{name}: incompatible tensors')
        if x.dtype == torch.float32:
            check(torch.isfinite(x).all() and torch.isfinite(y).all(), f'{name}: non-finite input')
            if part is None:
                output[name] = ((x.double() + y.double()) * 0.5).float()
            else:
                from_stq = (name in STEM_KEYS) == (part == 'stem')
                output[name] = (x if from_stq else y).clone()
        else:
            check(x.dtype == torch.int64 and torch.equal(x, y), f'{name}: expected identical integer buffers')
            output[name] = x.clone()
    return output


def midpoint(left, right):
    return combine(left, right)


def weights(name, seed, rows, create, part=None):
    import torch
    root = common.ROOT
    kind = gs.MIDPOINT if part is None else 'crossover'
    dest = root / kind / f'{name}_s{seed}'
    check(dest.is_dir() and not dest.is_symlink(), 'Expected isolated model directory')
    endpoints = {}
    hashes = {}
    if part is not None:
        check([row['training']['scope'] for row in rows.values()] == ['stem', 'none'], 'Wrong parent order')
    for exp, row in rows.items():
        path = root / 'runs' / f'{exp}_s{seed}' / 'step_003000.pth'
        hashes[exp] = row['checkpoints']['3000']
        check(common.sha256(path) == hashes[exp], 'Endpoint digest mismatch')
        state = torch.load(path, map_location='cpu', weights_only=False)
        check((state['experiment'], state['seed'], state['updates']) == (exp, seed, 3000), 'Endpoint mismatch')
        endpoints[exp] = (state['epoch'], state['ema'])
    (epoch, left), (other_epoch, right) = endpoints.values()
    check(epoch == other_epoch and len(set(hashes.values())) == 2, 'Unpaired endpoints')
    mixed = combine(left, right, part)
    meta = dict(experiment=name, seed=seed, epoch=epoch, endpoints=hashes, **provenance(part))
    destfile = dest / f'{kind}.pth'
    check(not destfile.is_symlink(), 'Derived checkpoint cannot be an alias')
    if create and not destfile.exists():
        with destfile.open('xb') as f:
            torch.save(dict(meta, ema=mixed), f)
    saved = torch.load(destfile, map_location='cpu', weights_only=True)
    tensors = saved.pop('ema')
    check(saved == meta and tensors.keys() == mixed.keys(), 'Derived checkpoint metadata mismatch')
    for k, v in tensors.items():
        check(v.dtype == mixed[k].dtype and torch.equal(v, mixed[k]), f'{name}: wrong {kind} at {k}')
    return common.sha256(destfile)


def inputs(phase, size, fp, create=False, model=None):
    root = common.ROOT
    source, name, kind, part = recipe(phase, model)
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
        folder = root / kind / f'{name}_s{seed}'
        # Only the architecture and data configuration are borrowed from FT.
        template = root / 'mid' / f'{ft}_s{seed}'
        for file in ('config.json', 'comparison_run.json', 'experiment_config'):
            check((folder / file).samefile(template / file), 'Wrong inference template')
        check(not create or shutil.disk_usage(root).free >= 16 * 2**30, 'Low disk space')
        rows = {stq: a, ft: b}
        digest = weights(name, seed, rows, create, part)
        seeds.append(dict(seed=seed, endpoints=rows, checkpoint_sha256=digest))
    check([x['seed'] for x in seeds] == [42, 43, 44], 'Incomplete seeds')
    return dict(phase=phase, experiment=name, template=ft, start=start, source_phase=source,
                source_inputs_sha256=parents, **provenance(part), dataset=common.DATASET, split='val',
                images=size, annotations_sha256=fp['instances_val.json'], images_sha256=fp['images/val'],
                calibration_sha256=common.sha256(common.calibration_list()), seeds=seeds)


def evaluate(phase, entry, ids, protocol, action, model=None):
    root = common.ROOT
    source, name, kind, _ = recipe(phase, model)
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
    run = root / kind / f'{name}_s{seed}'
    check(action != 'run' or shutil.disk_usage(root).free >= 16 * 2**30, 'Low disk space')
    prepared = gs.prepare(run, ft, seed, kind, entry['checkpoint_sha256'], action, len(ids))
    if prepared is None:
        return None
    export, gate, _ = prepared
    result = dict(onnx_sha256=export['onnx_sha256'], verification_sha256=gate,
                  fp32_verification_math=dict(tf32=False, batch_size=1))
    for tag in gs.PRECISIONS:
        result[tag] = gs.measure(run, export, phase, kind, tag, action, ids, None, protocol)
    data[name] = result
    return data


def process(phase, action, seal, model=None):
    root = common.ROOT
    _, name, kind, _ = recipe(phase, model)
    ids, fp = gs.validation()
    ref = root / 'NEU-KDG18_p1.json'
    check(common.sha256(ref) == gs.p2.P1_SHA['NEU-KDG18'], 'Changed measurement protocol')
    protocol = read(ref)['protocol']
    frozen = root / f'{name}_{phase}_inputs.json'
    manifest = inputs(phase, len(ids), fp, create=seal, model=name)
    if not seal:
        gs.tf.freeze(frozen, manifest, 'report')
    runs, failed = [], []
    for row in manifest['seeds']:
        try:
            results = evaluate(phase, row, ids, protocol, action, name)
            runs.append(dict(row, results=results))
        except (OSError, KeyError, ValueError, subprocess.CalledProcessError):
            traceback.print_exc()
            failed.append(row['seed'])
            print('FAILED', phase, name, row['seed'], flush=True)
    check(not failed, f'Incomplete seeds: {failed}')
    if action == 'check':
        if seal:
            gs.tf.freeze(frozen, manifest, 'run')
        print('CHECKED', phase, name, f'3 {kind} models, 12 existing engines')
        return
    check(gs.validation() == (ids, fp) and inputs(phase, len(ids), fp, model=name) == manifest, 'Inputs changed')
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
    plans = {**PLANS, **CROSSOVERS}
    parser.add_argument('--phase', required=True, choices=plans)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    source, *models = plans[args.phase]
    dataset = gs.MODELS[gs.PAIRS[source][0]]
    if args.seal and args.action != 'check':
        parser.error('Only the input check may create derived weights')
    if args.action == 'plan':
        for name in models:
            print(name, dataset)
        return
    if args.action == 'run' and not args.exp:
        parser.error('Use run_gray_transfer.sh for GPU evaluation')
    os.environ.update(AUTOGIT='0', AUTOGIT_PUSH='0')
    if args.exp is None:
        env = dict(os.environ, DETR_DATASET=dataset)
        env.pop('DETR_SPLIT_MANIFEST', None)
        failed = []
        for name in models:
            cmd = [sys.executable, '-Bu', __file__, args.action, '--phase', args.phase, '--exp', name]
            if subprocess.call(cmd + (['--seal'] if args.seal else []), env=env):
                failed.append(name)
        check(not failed, f'Failed models: {failed}')
        return
    check(args.exp in models and common.DATASET == dataset, 'Wrong model or data')
    process(args.phase, args.action, args.seal, args.exp)


if __name__ == '__main__':
    main()
