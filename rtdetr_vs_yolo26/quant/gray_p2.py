"""P2 TensorRT queue. Each phase is resumable and paired against the frozen P1 reports."""
import argparse
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_p1 as p1, gray_split as gray, precision_segments
from quant.gray_report import check, read, verified_build
from quant.precision_audit import inspect_convolutions

PHASES = {
    'p20': [('integer', 'backbone'), ('equal', 'backbone'), ('integer', 'stem'), ('equal', 'stem')],
    'p21': [('cov', 'backbone')],
    'p22': [('joint', 'backbone')],
    'p23': [('dc', 'first'), ('dc', 'poststem')],
}
COUNTS = {'stem': 3, 'backbone': 23, 'first': 1, 'poststem': 20}
P1_SHA = {
    'NEU-KDG18': '7d88072a956ad25d54fbfaa884c358a22195e1c99316ab4b2e242e1a9b0dc3c2',
    'NEUC050-R18A': '0c3852d3fe0d20a00c7e87074b7fb7147766c3ff0d32187ec622b383b924c65d',
}


def baseline(root, exp, hashes):
    path = root.parent / f'{exp}_p1.json'
    check(common.sha256(path) == P1_SHA[exp], f'{exp}: changed P1 report')
    ref = read(path)
    check(ref['experiment'] == exp and ref['images'] == 360 and ref['test_images_sha256'] == hashes
          and [row['seed'] for row in ref['runs']] == list(p1.SEEDS), f'{exp}: changed seed or image set')
    return ref


def audit_variant(q, export, mode, scope):
    name = gray.variant_tag(mode, scope)
    info = read(q / f'{name}.json')
    check(info['tag'] == name and info['dataset'] == common.DATASET and info['allocation'] == mode
          and info['experiment'] == export['experiment'] and info['seed'] == export['seed']
          and info['base_onnx_sha256'] == export['onnx_sha256']
          and info['onnx_variant_sha256'] == common.sha256(q / f'{name}.onnx'), f'{name}: wrong ONNX')
    correction = info['bias_correction']
    reference = q / f'biascorr-{gray.reference_scope(scope)}.json'
    check(correction['scope'] == scope and correction['mean_images'] == 200
          and len(correction['deltas']) == COUNTS[scope]
          and correction['reference_sha256'] == common.sha256(reference), f'{name}: wrong correction')
    conv = info['first_conv']
    check((conv['conv'] in correction['deltas']) == (scope != 'poststem'), f'{name}: wrong first layer')
    search = conv.get('search')
    check(bool(search) == (mode in gray.SEARCH_TAGS), f'{name}: wrong search method')
    if search:
        check(search['images'] == 200 and search['patches_per_image'] == 1024 and search['seed'] == 0
              and search['calibration_list_sha256'] == common.sha256(common.calibration_list()),
              f'{name}: changed calibration data')
    if mode == 'joint':
        base = read(q / 'int8_build.json')
        check(search['cache_sha256'] == common.sha256(base['calibration_cache'])
              and search['folded_shift'] == correction['deltas'][conv['conv']], f'{name}: stale input correction')
    return info


def prepare(run, export, mode, scope, action):
    q = run / 'quant'
    variant = gray.variant_tag(mode, scope)
    tag = 'int8_' + variant
    onnx = [q / (variant + ext) for ext in ('.onnx', '.json')]
    built = [q / (tag + ext) for ext in ('.engine', '_build.json', '_layers.json')]
    ready = p1.complete(built)
    if not p1.complete(onnx):
        check(not ready, f'{tag}: missing ONNX for existing engine')
        if action == 'check':
            return None
        check(action == 'run', f'Missing {onnx[0]}')
        p1.invoke('gray-split', export, run, '--allocation', mode, '--bias-scope', scope, '--bias-reference',
                  str(q / f'biascorr-{gray.reference_scope(scope)}.json'))
    info = audit_variant(q, export, mode, scope)
    if not ready:
        if action == 'check':
            return None
        check(action == 'run', f'Missing {built[0]}')
        check(not (q / f'{tag}_rejected.json').exists(), f'{tag}: previously rejected stem')
        p1.invoke('engine', export, run, '--precision', 'int8', '--onnx-variant', variant,
                  '--require-stem-weights', 'Int8')
    build, stem = verified_build(run, tag, export)
    check(build['builder_flags'] == ['FP16', 'INT8'] and not build.get('calib_domain')
          and not build.get('fp16_segments') and not build.get('scale_override_tag')
          and build['onnx_variant']['sha256'] == info['onnx_variant_sha256'], f'{tag}: wrong build')
    audit = inspect_convolutions(read(built[2]))
    first = next(c for c in audit['convolutions'] if c['stem_index'] == 1)
    check(first['inputs'] == ['Int8'], f'{tag}: wrong stem input precision')
    meta = {'engine_sha256': build['engine_sha256'], 'onnx_sha256': info['onnx_variant_sha256'],
            'stem_weights': stem, 'first_input': first['inputs'], 'mode': mode, 'scope': scope,
            'reference_sha256': info['bias_correction']['reference_sha256']}
    if mode == 'joint':
        search = info['first_conv']['search']
        scales = precision_segments.read_calibration_scales(Path(build['calibration_cache']).read_text())
        check(scales[search['input_name']] == search['input_scale'], f'{tag}: input scale changed after build')
        meta['input_scale'] = search['input_scale']
    return build, meta


def summarize(runs, ref, domain, phase):
    check([r['seed'] for r in runs] == list(p1.SEEDS), 'Incomplete or unordered seeds')
    rows = [{**b['results'][domain], **a['results'][domain]} for a, b in zip(runs, ref['runs'])]
    means, pairs = {}, []
    for mode, scope in PHASES[phase]:
        tag = 'int8_' + gray.variant_tag(mode, scope)
        means[tag] = {k: statistics.mean(r[tag][k] for r in rows)
                      for k in ('ap_pp', 'execute_median_ms', 'engine_mib')}
        means[tag]['loss_vs_fp16_pp'] = statistics.mean(r['fp16']['ap_pp'] - r[tag]['ap_pp'] for r in rows)
        controls = ['int8_gray-split', 'int8_gray-split-bc', 'int8_gray-split-backbone']
        if phase == 'p20':
            controls += ['int8_biascorr-' + scope, 'int8_' + gray.variant_tag(mode)]
            if mode == 'integer':
                controls.append('int8_' + gray.variant_tag('equal', scope))
        for base in controls:
            delta = [r[tag]['ap_pp'] - r[base]['ap_pp'] for r in rows]
            pairs.append({'base': base, 'candidate': tag, 'paired_deltas_pp': delta,
                          'mean_delta_pp': statistics.mean(delta), 'wins': sum(x > 0 for x in delta)})
    return {'means': means, 'comparisons': pairs}


def process(root, exp, phase, action):
    check(common.DATASET == p1.EXPERIMENTS[exp], 'Wrong active dataset')
    ids, hashes, records = p1.inputs()
    ref = baseline(root, exp, hashes)
    runs, count = [], 0
    for index, seed in enumerate(p1.SEEDS):
        run = root / f'{exp}_s{seed}'
        q = run / 'quant'
        export = read(q / 'export.json')
        check((export['experiment'], export['seed']) == (exp, seed)
              and export['onnx_sha256'] == ref['runs'][index]['base_onnx_sha256'], f'{run.name}: wrong export')
        engines, results = {}, {name: {} for name in hashes}
        batch = PHASES[phase]
        offset = index % len(batch)
        for mode, scope in batch[offset:] + batch[:offset]:
            if action == 'run':
                check(shutil.disk_usage(root).free >= 16 * 2**30, 'Less than 16 GiB available')
            variant = gray.variant_tag(mode, scope)
            tag = 'int8_' + variant
            item = prepare(run, export, mode, scope, action)
            if not item:
                continue
            build, engines[tag] = item
            for domain, record in records.items():
                paths = p1.eval_paths(q, tag, domain)
                if not p1.complete(paths):
                    if action == 'check':
                        continue
                    check(action == 'run', f'Missing {paths[0]}')
                    options = ['--image-domain', domain] if domain else []
                    p1.invoke('quant-eval', export, run, '--split', 'test', '--backend', 'tensorrt',
                              '--precision', 'int8', '--engine-variant', variant, *options)
                row, protocol = p1.evaluation(paths, tag, build, record, ids)
                check(protocol == ref['protocol'], f'{run.name}: protocol differs from P1')
                results[domain or common.DATASET][tag] = row
                count += 1
                print('VERIFIED', phase, run.name, tag, domain or common.DATASET, count, flush=True)
        runs.append({'seed': seed, 'base_onnx_sha256': export['onnx_sha256'], 'engines': engines, 'results': results})
    print('AUDITED', phase, exp, sum(len(r['engines']) for r in runs), 'engines,', count, 'tests', flush=True)
    if action == 'check':
        return
    check(count == len(p1.SEEDS) * len(p1.DOMAINS) * len(PHASES[phase]), 'Missing P2 evaluations')
    check(p1.inputs()[1] == hashes, 'Test images changed')
    report = {'experiment': exp, 'phase': phase, 'images': len(ids), 'test_images_sha256': hashes,
              'p1_sha256': P1_SHA[exp], 'protocol': ref['protocol'], 'runs': runs,
              'domains': {n: summarize(runs, ref, n, phase) for n in hashes}}
    out = root.parent / f'{exp}_{phase}.json'
    if out.exists():
        check(read(out) == report, f'{out.name}: recomputation differs, retaining original')
    else:
        common.save_json(out, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('run', 'report', 'check'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--phase', choices=PHASES, required=True)
    p.add_argument('--exp', choices=p1.EXPERIMENTS)
    args = p.parse_args()
    os.environ.update(AUTOGIT='0', AUTOGIT_PUSH='0')
    if args.exp:
        process(args.root.resolve(), args.exp, args.phase, args.action)
        return
    # A failure in one recipe must not suppress independent measurements in the other.
    failed = []
    for exp, dataset in p1.EXPERIMENTS.items():
        env = dict(os.environ, DETR_DATASET=dataset)
        env.pop('DETR_SPLIT_MANIFEST', None)
        code = subprocess.call([sys.executable, '-Bu', __file__, args.action, '--root', str(args.root),
                                '--phase', args.phase, '--exp', exp], env=env)
        if code:
            failed.append((exp, code))
    if failed:
        raise SystemExit(f'{args.phase}: incomplete recipes {failed}')


if __name__ == '__main__':
    main()
