"""Audit the paired grayscale PTQ experiment from server artifacts. Never read labels to tune a model."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant.fp32_verification import require_verified_engine
from quant.precision_audit import inspect_convolutions, require_stem_weights

TAGS = ('int8', 'int8_biascorr-stem', 'int8_gray-split', 'int8_gray-split-bc')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_evaluation(tag, build, metrics, latency, predictions, ids, *, precision='int8', domain=None, split='test'):
    check(split in ('test', 'val'), 'Expected a held-out split')
    for record in (latency, predictions):
        check(record['engine_sha256'] == build['engine_sha256'] and record['engine_tag'] == tag,
              f'{tag}: evaluation belongs to a different engine')
        check(record['backend'] == 'tensorrt' and record['precision'] == precision
              and record['split'] == split and record['preprocess'] == 'default'
              and record['image_domain'] == domain, f'{tag}: unexpected {split} protocol')
    check(predictions['ids'] == ids and metrics['images'] == len(ids), f'{tag}: incomplete {split} split')
    check(metrics['annotations_sha256'] == build['split_fingerprint'][f'instances_{split}.json']
          and metrics['split_fingerprint'] == build['split_fingerprint'], f'{tag}: {split} annotations changed')
    check(0 <= metrics['ap50_95'] <= 1 and metrics['ap50_95'] == metrics['metrics'][0], f'{tag}: invalid AP')
    timing = latency['execute_only_ms']
    samples = timing['samples_ms']
    check(len(samples) == timing['runs'] > 0 and all(math.isfinite(x) and x > 0 for x in samples),
          f'{tag}: invalid latency samples')
    return {'ap_pp': 100 * metrics['ap50_95'], 'execute_median_ms': statistics.median(samples),
            'engine_mib': latency['engine_mb'], 'timed_runs': len(samples)}


def verified_build(run, tag, export, precision='int8'):
    q = run / 'quant'
    experiment = export['experiment']
    verified = require_verified_engine(run, precision, tag)
    build = read(q / f'{tag}_build.json')
    check(build['experiment'] == experiment and build['onnx_sha256'] == export['onnx_sha256']
          and build['split_fingerprint'] == verified['split_fingerprint'], f'{tag}: export or split mismatch')
    if precision == 'int8':
        check(build['calibration_list_sha256'] == common.sha256(common.calibration_list())
              and build['calibration_images'] == 500 and build['calibrator'] == 'IInt8EntropyCalibrator2',
              f'{tag}: calibration protocol mismatch')
    layers = inspect_convolutions(read(q / f'{tag}_layers.json'))
    require_stem_weights(layers, 'Int8' if precision == 'int8' else 'Half')
    if tag != precision:
        variant = build['onnx_variant']
        check(tag == 'int8_' + variant['tag'] and common.sha256(variant['onnx']) == variant['sha256'],
              f'{tag}: variant hash mismatch')
    return build, layers['stem_weights']


def collect_run(root, experiment, seed, ids):
    run = root / f'{experiment}_s{seed}'
    q = run / 'quant'
    export = read(q / 'export.json')
    check((export['experiment'], export['seed']) == (experiment, seed), f'{run.name}: wrong export')
    rows = {}
    protocol = None
    for tag in TAGS:
        build, stem = verified_build(run, tag, export)
        prefix = q / f'test_tensorrt_{tag}'

        def path(suffix):
            return prefix.with_name(prefix.name + '_' + suffix + '.json')

        metrics, latency, predictions = (read(path(key)) for key in ('metrics', 'latency', 'predictions'))
        check(Path(metrics['predictions']).resolve() == path('predictions').resolve(),
              f'{tag}: wrong predictions file')
        row = verify_evaluation(tag, build, metrics, latency, predictions, ids)
        current = (build['tensorrt'], build['builder_flags'], metrics['settings'],
                   latency['execute_only_ms']['warmup'], row['timed_runs'])
        if protocol is None:
            protocol = current
        check(protocol == current, f'{tag}: protocol differs from baseline')
        rows[tag] = {**row, 'stem_weights': stem, 'engine_sha256': build['engine_sha256'],
                     'metrics_sha256': common.sha256(path('metrics')), 'latency_sha256': common.sha256(path('latency'))}
    return {'seed': seed, 'experiment': experiment, 'images': len(ids), 'tensorrt': protocol[0],
            'base_onnx_sha256': export['onnx_sha256'], 'results': rows}


def summarize(runs):
    check(len(runs) == len({r['seed'] for r in runs}) > 0, 'Need distinct seeds')
    check(len({(r['experiment'], r['tensorrt'], r['images']) for r in runs}) == 1, 'Incompatible runs')
    means = {tag: {key: statistics.mean(r['results'][tag][key] for r in runs)
                   for key in ('ap_pp', 'execute_median_ms', 'engine_mib')} for tag in TAGS}
    comparisons = []
    for base, candidate in ((TAGS[0], TAGS[2]), (TAGS[1], TAGS[3]), (TAGS[0], TAGS[3])):
        deltas = [r['results'][candidate]['ap_pp'] - r['results'][base]['ap_pp'] for r in runs]
        comparisons.append({'base': base, 'candidate': candidate, 'paired_deltas_pp': deltas,
                            'mean_delta_pp': statistics.mean(deltas), 'wins': sum(x > 0 for x in deltas)})
    return {'runs': runs, 'means': means, 'comparisons': comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp', required=True)
    parser.add_argument('--root', type=Path, required=True, help='Parent directory of <experiment>_s<seed>')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    common.experiment(args.exp)
    ids = sorted(image['id'] for image in read(common.annotation_path('test'))['images'])
    report = summarize([collect_run(args.root, args.exp, seed, ids) for seed in args.seeds])
    common.save_json(args.out, report)
    print(args.exp, json.dumps(report['comparisons']))


if __name__ == '__main__':
    main()
