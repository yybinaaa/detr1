"""P2-4 to P2-9. Reuse verified engines and complete evaluations. See GRAY_TRANSFER.md."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_p1 as p1, gray_p2 as p2, gray_split
from quant.gray_report import check, read
from quant.precision_audit import inspect_convolutions

C50, C30, H50, CROSS = GRID = ('neu_det_c050', 'neu_det_c030', 'neu_det_haze050', 'neu_det_h050_c030')
LW_GRID = tuple(d.replace('neu_det', 'lohi_weld') for d in GRID)
BC, DC = 'int8_biascorr-backbone', 'int8_gray-split-backbone'
TAGS = ('fp16', 'int8', BC, DC)
# STQ, equal-update FT, starting checkpoint.
NEU_PAIRS = (('NEUC050-STQ18A', 'NEUC050-FT18A', 'NEUC050-R18A'),
             ('NEU-STQKDG18', 'NEU-FTKDG18', 'NEU-KDG18'))
LW_PAIR = ('LW-STQKDG18', 'LW-FTKDG18', 'LW-KDG18')
PAIRS = (*NEU_PAIRS, LW_PAIR)
NEU_MODELS = {e: p1.EXPERIMENTS[start] for stq, ft, start in NEU_PAIRS for e in (stq, ft)}
LW_MODELS = dict.fromkeys(LW_PAIR[:2], 'lohi_weld')
PLANS = {
    'p24': p1.EXPERIMENTS,
    'p25': NEU_MODELS,
    'p26': {'LW-KDG18': 'lohi_weld'},
    'p27': LW_MODELS,
    'p28': {'LW-KDG18': 'lohi_weld'},
    'p29': {**NEU_MODELS, **LW_MODELS},
}


def design(phase, exp):
    native = PLANS[phase][exp]
    if phase == 'p24':
        return GRID, TAGS
    if phase == 'p25':
        return tuple(dict.fromkeys((native, *GRID, 'neu_det_haze075'))), TAGS[:2]
    if phase == 'p27':
        return (native, *LW_GRID, 'lohi_weld_haze075'), TAGS[:2]
    if phase == 'p28':
        return LW_GRID, TAGS
    if phase == 'p29':
        family = common.contrast_family(native)
        return (family, family + '_gray_dark025', family + '_gray_noisy025'), TAGS[:2]
    return (native, 'lohi_weld_c030', 'lohi_weld_haze075', 'lohi_weld_haze050'), TAGS


def reused(phase, exp, domain, tag):
    if phase == 'p24':
        return domain != CROSS and (domain != C50 or exp == 'NEUC050-R18A' or tag in TAGS[:2])
    if phase in ('p25', 'p27', 'p29'):
        return domain == PLANS[phase][exp]
    if phase == 'p28':
        c50, c30, h50, _ = LW_GRID
        return domain in (c30, h50) or (domain == c50 and tag in TAGS[:2])
    # Original LoHi native records predate engine_tag and image_domain. Remeasure on the same engines.
    return tag in TAGS[:2] and domain != PLANS[phase][exp]


def freeze(path, obj, action):
    if path.exists() or path.is_symlink():
        check(read(path) == obj, f'{path.name}: recomputation differs, keeping original')
    elif action == 'run':
        common.save_json(path, obj)
    else:
        check(action == 'check', f'Missing {path.name}')


def grid_stats(roots, images, grid):
    """Verify all four decoded views against the unmodified image, including JPEG rounding."""
    c50, c30, h50, _ = grid
    raw = common.ROOT / common.DATASETS[common.contrast_family(c50)]['root']
    check(common.sha256(raw / 'annotations/instances_test.json') == common.sha256(common.annotation_path('test')),
          'Different grid annotations')
    def moments(folder, name):
        with Image.open(folder / 'images/test' / name) as im:
            x = np.asarray(im.convert('L'), dtype=float)
        return x.mean(), x.std()
    stats = {d: [] for d in grid}
    for im in images:
        name = im['file_name']
        m, s = moments(raw, name)
        for d in grid:
            mean, std = moments(roots[d], name)
            target = m if d in (c50, c30) else .5 * m + 102
            scale = .5 if d in (c50, h50) else .3
            check(abs(mean - target) < 1 and abs(std - scale * s) < 1, f'{d}/{name}: off target')
            stats[d].append([mean, std, abs(mean - target), abs(std - scale * s)])
    return {d: dict(mean=float(a.mean()), mean_std=float(b.mean()),
                    max_mean_error=float(c.max()), max_std_error=float(f.max()))
            for d, rows in stats.items() for a, b, c, f in [np.array(rows).T]}


def inputs(domains):
    common.verify_split()
    images = sorted(read(common.annotation_path('test'))['images'], key=lambda im: im['id'])
    ids = [im['id'] for im in images]
    size = 605 if common.DATASET == 'lohi_weld' else 360
    check(len(ids) == len(set(ids)) == len({im['file_name'] for im in images}) == size, 'Incomplete test split')
    roots, records, hashes = {}, {}, {}
    for d in domains:
        roots[d], records[d] = ((common.DATA_ROOT, None) if d == common.DATASET else common.sibling_root(d, 'test'))
        folder = roots[d] / 'images/test'
        gray_split.require_grayscale(folder / im['file_name'] for im in images)
        digest = hashlib.sha256()
        for im in images:
            name = im['file_name']
            digest.update(name.encode() + b'\0' + common.sha256(folder / name).encode() + b'\0')
        hashes[d] = digest.hexdigest()
    check(len(set(hashes.values())) == len(domains), 'Duplicated image domain')
    grid = LW_GRID if common.DATASET == 'lohi_weld' else GRID
    stats = grid_stats(roots, images, grid) if grid[-1] in domains else {}
    return ids, records, {'test_images_sha256': hashes, 'grid_pixel_stats': stats,
                          'annotations_sha256': common.sha256(common.annotation_path('test'))}


def historical_domain(record, latency):
    """Old runs have absolute paths. Accept another path only for identical roots and frozen metadata."""
    if record is None:
        return None
    old = read(latency)['image_domain']
    check(isinstance(old, dict) and set(old) == set(record), 'Missing historical domain')
    check(Path(old['root']).samefile(record['root']), 'Different historical image root')
    for key in ('domain', 'annotation_sha256', 'split_manifest_sha256'):
        check(old[key] == record[key], f'Historical domain changed: {key}')
    if old['split_manifest_sha256']:
        check(common.sha256(old['split_manifest']) == old['split_manifest_sha256'], 'Changed historical manifest')
    return old


def training(root, exp, seed):
    stq, ft, start = next(pair for pair in PAIRS if exp in pair[:2])
    refs = []
    for model, scope in ((stq, 'stem'), (ft, 'none')):
        run = root / f'{model}_s{seed}'
        cfg = read(run / 'config.json')
        cfg_q = dict(cfg['qat'])
        check(cfg['seed'] == seed and cfg_q.pop('scope') == scope and cfg_q['start'] == start
              and cfg_q['updates'] == 3000 and cfg_q['deploy'] == 'ptq'
              and cfg_q['lr'] == cfg_q['lr_backbone'] == 1e-5, f'{model}: wrong fine-tune')
        export = read(run / 'quant/export.json')
        checkpoint = export['checkpoint_sha256']
        check(read(run / 'qat_steps.json')['3000']['checkpoint_sha256'] == checkpoint
              and common.sha256(export['checkpoint']) == checkpoint, f'{model}: wrong step or checkpoint')
        refs.append(cfg_q)
    check(refs[0] == refs[1] and refs[0]['start_sha256'] == read(
        root / f'{start}_s{seed}/quant/export.json')['checkpoint_sha256'], 'Unpaired starts or schedule')
    return {**refs[0], 'scope': 'stem' if exp == stq else 'none'}


def engine(run, tag, export, phase, action):
    q = run / 'quant'
    if phase == 'p26' and tag == BC:
        if not p1.complete([q / 'biascorr-backbone.json', q / 'biascorr-backbone.onnx']):
            check(not any(q.glob(BC + '*')), 'Missing correction reference for existing build')
            if action == 'check':
                return None
            check(action == 'run', 'Missing bias correction')
            p1.invoke('bias-correction', export, run, '--scope', 'backbone', '--images', '200')
    if phase == 'p26' and tag == DC:
        return p2.prepare(run, export, 'dc', 'backbone', action)
    # Missing reference engines must never silently trigger a replacement.
    mode = action if phase == 'p26' and tag == BC else 'report'
    built = p1.engine(run, tag, export, mode)
    if built is None:
        return None
    build, stem = built
    audit = inspect_convolutions(read(q / f'{tag}_layers.json'))
    first = next(c for c in audit['convolutions'] if c['stem_index'] == 1)['inputs']
    if tag != 'fp16':
        check(first == ['Int8'], f'{tag}: wrong stem input')
    return build, {'engine_sha256': build['engine_sha256'], 'stem_weights': stem, 'first_input': first,
                   'onnx_sha256': (build.get('onnx_variant') or {}).get('sha256', export['onnx_sha256'])}


def evaluate(run, export, phase, tag, build, domain, record, ids, action):
    inherited = reused(phase, export['experiment'], domain, tag)
    paths = p1.eval_paths(run / 'quant', tag, domain if record else None)
    if not p1.complete(paths):
        check(not inherited, f'Missing historical evaluation {paths[0]}')
        if action == 'check':
            return None
        check(action == 'run', f'Missing {paths[0]}')
        options = ['--engine-variant', tag[5:]] if tag.startswith('int8_') else []
        if record:
            options += ['--image-domain', domain]
        p1.invoke('quant-eval', export, run, '--split', 'test', '--backend', 'tensorrt',
                  '--precision', build['precision'], *options)
    if inherited:
        record = historical_domain(record, paths[1])
    return p1.evaluation(paths, tag, build, record, ids)


def p26_reference(path, data, protocol):
    """Bind P2-8 to the complete predecessor before using its engines or measuring another cell."""
    previous = read(path)
    check(previous['phase'] == 'p26' and previous['experiment'] == 'LW-KDG18'
          and previous['images'] == 605 and previous['protocol'] == protocol
          and previous['evaluations'] == 48 and previous['historical'] == 18
          and previous['annotations_sha256'] == data['annotations_sha256']
          and [r['seed'] for r in previous['runs']] == list(p1.SEEDS), 'Wrong P2-6 reference')
    for d in LW_GRID[1:3]:
        check(previous['test_images_sha256'][d] == data['test_images_sha256'][d], f'{d}: different P2-6 images')
    for run in previous['runs']:
        check(set(run['engines']) == set(TAGS) and set(run['results']) == set(design('p26', 'LW-KDG18')[0])
              and all(set(rows) == set(TAGS) for rows in run['results'].values()), 'Incomplete P2-6 reference')
    return previous


def process(phase, exp, action, seal=False):
    root = common.ROOT / 'runs'
    check(common.DATASET == PLANS[phase][exp], 'Wrong dataset')
    domains, tags = design(phase, exp)
    ids, records, data = inputs(domains)
    freeze(root.parent / f'{exp}_{phase}_inputs.json', data, action)
    control = exp if phase == 'p24' else 'NEU-KDG18'
    path = root.parent / f'{control}_p1.json'
    check(common.sha256(path) == p2.P1_SHA[control], 'P1 reference changed')
    ref = read(path)
    prior_report = None
    if phase == 'p24':
        prior_report = ref
        for d in set(domains) & set(ref['test_images_sha256']):
            check(data['test_images_sha256'][d] == ref['test_images_sha256'][d], f'{d}: different P1 images')
    elif phase == 'p28':
        previous = root.parent / 'LW-KDG18_p26.json'
        p26_sha = common.sha256(previous)
        prior_report = p26_reference(previous, data, ref['protocol'])
        freeze(root.parent / 'p28_reference.json', {'p26_sha256': p26_sha}, action)
    runs, count, old = [], 0, 0
    for index, seed in enumerate(p1.SEEDS):
        run = root / f'{exp}_s{seed}'
        export = read(run / 'quant/export.json')
        check((export['experiment'], export['seed'], export['family']) == (exp, seed, 'rtdetr')
              and not export.get('quantization'), 'Wrong plain export')
        train = training(root, exp, seed) if phase in ('p25', 'p27', 'p29') else None
        engines, results = {}, {d: {} for d in domains}
        prior = prior_report['runs'][index] if prior_report else None
        if prior:
            check(prior['seed'] == seed and prior['base_onnx_sha256'] == export['onnx_sha256'], 'Different model')
            if phase == 'p28':
                check(prior['checkpoint_sha256'] == export['checkpoint_sha256'], 'Different P2-6 checkpoint')
        for tag in tags:
            ready = engine(run, tag, export, phase, action)
            if ready is None:
                continue
            build, meta = ready
            if prior:
                check(meta['engine_sha256'] == prior['engines'][tag]['engine_sha256'], 'Different reference engine')
            engines[tag] = meta
            for d in domains:
                measured = evaluate(run, export, phase, tag, build, d, records[d], ids, action)
                if measured is None:
                    continue
                row, protocol = measured
                check(protocol == ref['protocol'], f'{run.name}/{tag}: not the frozen protocol')
                if prior and d in prior['results']:
                    original = dict(prior['results'][d][tag])
                    if phase == 'p28':
                        check(original.pop('historical') == reused('p26', exp, d, tag), 'Wrong P2-6 provenance')
                    check(row == original, f'{run.name}/{d}/{tag}: reference mismatch')
                source = reused(phase, exp, d, tag)
                results[d][tag] = dict(row, historical=source)
                count += 1
                old += int(source)
                print('VERIFIED', phase, run.name, tag, d, 'historical' if source else 'new', count, flush=True)
        runs.append(dict(seed=seed, base_onnx_sha256=export['onnx_sha256'], checkpoint_sha256=export['checkpoint_sha256'],
                         engines=engines, results=results, training=train))
    if action == 'check':
        if seal:
            freeze(root.parent / f'{exp}_{phase}_inputs.json', data, 'run')
        print('CHECKED', phase, exp, count, 'evaluations, including', old, 'historical')
        return
    check(count == len(p1.SEEDS) * len(tags) * len(domains), 'Incomplete evaluation matrix')
    check(inputs(domains)[2] == data, 'Inputs changed during run')
    report = dict(phase=phase, experiment=exp, images=len(ids), runs=runs, protocol=ref['protocol'],
                  reference_sha256=p2.P1_SHA[control], historical=old, evaluations=count, **data)
    if phase == 'p28':
        check(common.sha256(previous) == p26_sha, 'P2-6 report changed')
        report['p26_sha256'] = p26_sha
    freeze(root.parent / f'{exp}_{phase}.json', report, action)
    print('AUDITED', phase, exp, count, 'tests,', old, 'historical,', count - old, 'new', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'report', 'check', 'plan'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true', help='Freeze validated image hashes at preflight')
    args = parser.parse_args()
    if args.seal and args.action != 'check':
        parser.error('--seal requires check')
    os.environ.update(AUTOGIT='0', AUTOGIT_PUSH='0')
    if args.action == 'plan':
        for exp, dataset in PLANS[args.phase].items():
            print(exp, dataset)
        return
    if args.exp:
        process(args.phase, args.exp, args.action, args.seal)
        return
    if args.action == 'run':
        parser.error('Use run_gray_transfer.sh for the GPU queue')
    failures = []
    for exp, dataset in PLANS[args.phase].items():
        env = dict(os.environ, DETR_DATASET=dataset)
        env.pop('DETR_SPLIT_MANIFEST', None)
        cmd = [sys.executable, '-Bu', __file__, args.action, '--phase', args.phase, '--exp', exp]
        if subprocess.call(cmd + (['--seal'] if args.seal else []), env=env):
            failures.append(exp)
    if failures:
        raise SystemExit(f'Failed: {failures}')


if __name__ == '__main__':
    main()
