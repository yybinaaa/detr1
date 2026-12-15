"""Run, resume or independently audit the paired P1 TensorRT tests. See GRAY_P1.md."""
import argparse
import hashlib
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant.gray_report import check, read, verified_build, verify_evaluation

EXPERIMENTS = {'NEU-KDG18': 'neu_det', 'NEUC050-R18A': 'neu_det_c050'}
SEEDS = (42, 43, 44)
DOMAINS = (None, 'neu_det_c030', 'neu_det_haze075', 'neu_det_haze050')
TAGS = ('fp16', 'int8', 'int8_biascorr-stem', 'int8_biascorr-backbone', 'int8_gray-equal',
        'int8_gray-integer', 'int8_gray-split', 'int8_gray-split-bc', 'int8_gray-split-backbone')
NEW = {'int8_biascorr-backbone', 'int8_gray-equal', 'int8_gray-integer', 'int8_gray-split-backbone'}
PAIRS = (
    ('int8_biascorr-backbone', 'int8_gray-split-backbone'),
    ('int8_gray-split-bc', 'int8_gray-split-backbone'),
    ('int8_biascorr-stem', 'int8_gray-split-bc'),
    ('int8', 'int8_gray-split-backbone'),
    ('int8', 'int8_gray-equal'),
    ('int8_gray-equal', 'int8_gray-integer'),
    ('int8_gray-integer', 'int8_gray-split'),
)


def inputs():
    common.verify_split()
    images = sorted(read(common.annotation_path('test'))['images'], key=lambda im: im['id'])
    ids = [im['id'] for im in images]
    check(len(ids) == len(set(ids)) == 360, 'Expected the complete NEU test split')
    hashes, records = {}, {}
    for domain in DOMAINS:
        root, records[domain] = common.sibling_root(domain, 'test') if domain else (common.DATA_ROOT, None)
        digest = hashlib.sha256()
        for im in images:
            name = im['file_name']
            digest.update(name.encode() + b'\0' + common.sha256(root / 'images/test' / name).encode() + b'\0')
        hashes[domain or common.DATASET] = digest.hexdigest()
    return ids, hashes, records


def complete(paths):
    present = [p for p in paths if p.exists() or p.is_symlink()]
    if not present:
        return False
    check(len(present) == len(paths) and all(p.is_file() and p.stat().st_size for p in paths),
          f'Incomplete artifacts near {present[0]}. Inspect before resuming.')
    return True


def eval_paths(q, tag, domain):
    stem = f'test_tensorrt_{tag}' + (f'_img-{domain}' if domain else '')
    return tuple(q / f'{stem}_{kind}.json' for kind in ('metrics', 'latency', 'predictions'))


def invoke(stage, export, run, *args):
    print('START', run.name, stage, *args, flush=True)
    subprocess.run(['bash', str(common.HERE / 'run.sh'), stage, export['experiment'],
                    '--seed', str(export['seed']), '--run', str(run), *args], check=True)


def verify_variant(build, q):
    variant = build.get('onnx_variant')
    if not variant:
        return
    tag = variant['tag']
    info = read(Path(variant['record']))
    check(info['tag'] == tag and info['dataset'] == common.DATASET
          and info['base_onnx_sha256'] == build['onnx_sha256']
          and info['onnx_variant_sha256'] == variant['sha256'], f'{tag}: wrong variant record')
    if tag.startswith('gray-'):
        # P0 had only DC allocation, with an optional stem correction.
        allocation = {'gray-equal': 'equal', 'gray-integer': 'integer'}.get(tag, 'dc')
        check(info.get('allocation', 'dc') == allocation, f'{tag}: wrong allocation')
        correction = info['bias_correction']
        scope = {'gray-split-bc': 'stem', 'gray-split-backbone': 'backbone'}.get(tag)
        check(bool(correction) == bool(scope), f'{tag}: unexpected bias correction')
        if scope:
            # The backbone comparator may still be awaiting its build in the rotated order.
            reference = (q / 'biascorr-backbone.json' if scope == 'backbone' else
                         read(q / 'int8_biascorr-stem_build.json')['onnx_variant']['record'])
            check(correction.get('scope', 'stem') == scope and correction['mean_images'] == 200
                  and common.sha256(reference) == correction['reference_sha256']
                  and len(correction['deltas']) == (23 if scope == 'backbone' else 3),
                  f'{tag}: wrong bias correction scope')
    else:
        if tag == 'biascorr-backbone':
            check(common.sha256(q / 'biascorr-backbone.json') == common.sha256(variant['record']),
                  f'{tag}: different correction reference')
        check(tag == 'biascorr-' + info['scope'] and info['mean_images'] == 200
              and info['calibration_list_sha256'] == build['calibration_list_sha256'],
              f'{tag}: wrong bias reference')


def engine(run, tag, export, mode):
    q = run / 'quant'
    files = [q / (tag + tail) for tail in ('.engine', '_build.json', '_layers.json')]
    if not complete(files):
        check(tag in NEW, f'Missing reference engine {files[0]}')
        if mode == 'check':
            return None
        check(mode == 'run', f'Missing {files[0]}')
        check(not (q / f'{tag}_rejected.json').exists(), f'{tag}: previously rejected stem')
        invoke('engine', export, run, '--precision', 'int8', '--onnx-variant', tag[5:],
               '--require-stem-weights', 'Int8')
    precision = 'fp16' if tag == 'fp16' else 'int8'
    build, stem = verified_build(run, tag, export, precision)
    verify_variant(build, q)
    flags = ['FP16'] if precision == 'fp16' else ['FP16', 'INT8']
    check(build['builder_flags'] == flags and not build.get('calib_domain') and not build.get('fp16_segments')
          and not build.get('scale_override_tag') and bool(build.get('onnx_variant')) == (tag != precision),
          f'{tag}: unexpected build options')
    return build, stem


def evaluation(paths, tag, build, record, ids, *, split='test'):
    metrics, latency, predictions = map(read, paths)
    check(Path(metrics['predictions']).resolve() == paths[2].resolve()
          and len(predictions['results']) == metrics['detections_in_file']
          and not predictions.get('input_fake_quant') and not predictions.get('fp16_segments'),
          f'{tag}: wrong prediction file or variant')
    row = verify_evaluation(tag, build, metrics, latency, predictions, ids,
                            precision=build['precision'], domain=record, split=split)
    check(latency['execute_only_ms']['warmup'] == 50 and row['timed_runs'] == 300
          and row['engine_mib'] == build['engine_mb'] and latency['end_to_end_ms']['images'] == len(ids),
          f'{tag}: unexpected latency protocol')
    env = latency['environment']
    check(env['tensorrt'] == build['tensorrt'] and env['gpu'] == build['environment']['gpu'],
          f'{tag}: different build and evaluation hardware or runtime')
    protocol = {'gpu': env['gpu'], 'tensorrt': env['tensorrt'], 'settings': metrics['settings'],
                'device': latency['device'], 'tf32': build['tf32']}
    return {**row, 'metrics_sha256': common.sha256(paths[0]), 'latency_sha256': common.sha256(paths[1]),
            'predictions_sha256': common.sha256(paths[2])}, protocol


def summarize(runs, domain):
    check([run['seed'] for run in runs] == list(SEEDS), 'Incomplete or unordered seed pairs')
    rows = [run['results'][domain] for run in runs]
    means = {tag: {k: statistics.mean(r[tag][k] for r in rows)
                   for k in ('ap_pp', 'execute_median_ms', 'engine_mib')} for tag in TAGS}
    for tag in TAGS:
        means[tag]['loss_vs_fp16_pp'] = means['fp16']['ap_pp'] - means[tag]['ap_pp']
    pairs = []
    for base, candidate in PAIRS:
        deltas = [r[candidate]['ap_pp'] - r[base]['ap_pp'] for r in rows]
        pairs.append({'base': base, 'candidate': candidate, 'paired_deltas_pp': deltas,
                      'mean_delta_pp': statistics.mean(deltas), 'wins': sum(d > 0 for d in deltas)})
    return {'means': means, 'comparisons': pairs}


def process(root, exp, mode):
    check(common.DATASET == EXPERIMENTS[exp], f'{exp}: wrong dataset')
    ids, hashes, records = inputs()
    manifest = root.parent / f'{exp}_inputs.json'
    if manifest.exists() or mode == 'report':
        check(read(manifest) == hashes, f'{exp}: test images changed')
    elif mode == 'run':
        common.save_json(manifest, hashes)
    runs, protocol, count = [], None, 0
    for seed in SEEDS:
        run = root / f'{exp}_s{seed}'
        q = run / 'quant'
        export = read(q / 'export.json')
        check((export['experiment'], export['seed']) == (exp, seed), f'{run}: wrong export')
        engines, results = {}, {name: {} for name in hashes}
        # Move each group of three engines to a different time slot for each seed.
        offset = 3 * SEEDS.index(seed)
        for tag in TAGS[offset:] + TAGS[:offset]:
            built = engine(run, tag, export, mode)
            if built is None:
                continue
            build, stem = built
            engines[tag] = {'engine_sha256': build['engine_sha256'], 'stem_weights': stem}
            for domain, record in records.items():
                paths = eval_paths(q, tag, domain)
                if not complete(paths):
                    if mode == 'check':
                        continue
                    check(mode == 'run', f'Missing {paths[0]}')
                    options = ['--engine-variant', tag[5:]] if tag.startswith('int8_') else []
                    if domain:
                        options += ['--image-domain', domain]
                    invoke('quant-eval', export, run, '--split', 'test', '--backend', 'tensorrt',
                           '--precision', build['precision'], *options)
                row, current = evaluation(paths, tag, build, record, ids)
                protocol = protocol or current
                check(protocol == current, f'{run.name} {tag}: test protocol changed')
                results[domain or common.DATASET][tag] = row
                count += 1
                print('VERIFIED', run.name, tag, domain or common.DATASET, count, flush=True)
        runs.append({'seed': seed, 'base_onnx_sha256': export['onnx_sha256'], 'engines': engines, 'results': results})
    print('AUDITED', exp, sum(len(run['engines']) for run in runs), 'engines,', count, 'tests', flush=True)
    if mode == 'check':
        return
    check(inputs()[1] == hashes, f'{exp}: test images changed during evaluation')
    report = {'experiment': exp, 'images': len(ids), 'test_images_sha256': hashes, 'protocol': protocol,
              'runs': runs, 'domains': {name: summarize(runs, name) for name in hashes}}
    common.save_json(root.parent / f'{exp}_p1.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'report', 'check'))
    parser.add_argument('--root', type=Path, required=True, help='Isolated parent directory of <experiment>_s<seed>')
    parser.add_argument('--exp', choices=EXPERIMENTS)
    args = parser.parse_args()
    os.environ.update(AUTOGIT='0', AUTOGIT_PUSH='0')
    if args.exp:
        process(args.root.resolve(), args.exp, args.mode)
        return
    # common binds the dataset and its frozen split at import time.
    for exp, dataset in EXPERIMENTS.items():
        env = dict(os.environ, DETR_DATASET=dataset)
        env.pop('DETR_SPLIT_MANIFEST', None)
        subprocess.run([sys.executable, '-Bu', __file__, args.mode, '--root', str(args.root), '--exp', exp],
                       env=env, check=True)


if __name__ == '__main__':
    main()
