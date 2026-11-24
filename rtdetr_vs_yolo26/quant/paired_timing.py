"""Time alternating validated engines: same-model FP16/INT8 or PA18 candidate/B0 INT8."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import pipeline
from quant.evaluate_backend import TensorRTBackend
from quant.fp32_verification import require_verified_engine
from quant.stage_timing import timed_pass


def measured_engine(run, precision, annotation_sha, ids):
    """Bind measurements to the model and the full default-precision accuracy report."""
    gate = require_verified_engine(run, precision)
    qdir = run / 'quant'
    engine = qdir / f'{precision}.engine'
    digest = common.sha256(engine)
    stem = f'tensorrt_{precision}'
    metric_path = qdir / f'{stem}_metrics.json'
    pred_path = qdir / f'{stem}_predictions.json'
    metrics = json.loads(metric_path.read_text())
    pred = json.loads(pred_path.read_text())
    ap = metrics['ap50_95']
    if (not math.isfinite(ap) or not 0 <= ap <= 1
            or metrics['images'] != len(ids) or metrics['annotations_sha256'] != annotation_sha
            or Path(metrics['predictions']).resolve() != pred_path.resolve()
            or len(pred['ids']) != len(ids) or set(pred['ids']) != set(ids)
            or pred.get('engine_sha256') != digest or pred.get('precision') != precision
            or pred.get('backend') != 'tensorrt' or pred.get('preprocess') != pipeline.DEFAULT_VARIANT):
        raise ValueError(f'{run}: accuracy report and {precision} engine do not match')
    return {'engine': str(engine), 'sha256': digest, 'ap50_95': metrics['ap50_95'],
            'metrics_sha256': common.sha256(metric_path), 'predictions_sha256': common.sha256(pred_path),
            'checkpoint_sha256': gate['bindings']['checkpoint']['sha256'],
            'onnx_sha256': gate['bindings']['onnx']['sha256'],
            'experiment': gate['experiment'], 'seed': gate['seed']}


def run_round(backend, images, first_tensor, cycles, executions):
    backend.prepare_input(first_tensor)
    compute = []
    for _ in range(executions):
        start = time.perf_counter()
        backend.execute_only()  # synchronizes the stream before returning
        compute.append(1000 * (time.perf_counter() - start))
    end_to_end = []
    for _ in range(cycles):
        end_to_end.extend(timed_pass(backend, 'rtdetr', images)['total'])
    return {'execute_ms': compute, 'end_to_end_ms': end_to_end}


def summarize(rounds, arms=('fp16', 'int8')):
    result = {}
    for field in ('execute_ms', 'end_to_end_ms'):
        pooled = {}
        per_round = {}
        for precision in arms:
            series = [np.asarray(r['samples'][precision][field], dtype=float) for r in rounds]
            samples = np.concatenate(series)
            if not np.all(np.isfinite(samples)) or np.any(samples <= 0):
                raise ValueError(f'invalid timing samples: {field}')
            pooled[precision] = {'p50': float(np.median(samples)),
                                 'p95': float(np.quantile(samples, .95)), 'count': len(samples)}
            per_round[precision] = [float(np.quantile(s, .95)) for s in series]
        reference, candidate = arms
        ratio = pooled[candidate]['p95'] / pooled[reference]['p95']
        result[field] = {'pooled': pooled, 'p95_by_round': per_round,
                         f'{candidate}_over_{reference}_p95': ratio}
        if reference == 'baseline':
            result[field]['candidate_delta_percent'] = 100 * (ratio - 1)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    reference = p.add_mutually_exclusive_group(required=True)
    reference.add_argument('--fp16-run', type=Path)
    reference.add_argument('--baseline-int8-run', type=Path,
                           help='PA18-B0 s42; alternate its INT8 engine with the candidate INT8 engine')
    p.add_argument('--int8-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='new directory outside both runs')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--rounds', type=int, default=4, help='even number, to balance AB/BA order')
    p.add_argument('--cycles', type=int, default=1, help='full validation passes per engine per round')
    p.add_argument('--executions', type=int, default=1000, help='preloaded, synchronized calls per round')
    p.add_argument('--warmup', type=int, default=50)
    a = p.parse_args()
    if a.rounds < 2 or a.rounds % 2 or min(a.cycles, a.executions, a.warmup) < 1:
        p.error('use an even number of rounds >= 2 and positive cycles, executions and warmup')
    output = a.output.resolve()
    cross_model = a.baseline_int8_run is not None
    runs = ({'baseline': a.baseline_int8_run.resolve(), 'candidate': a.int8_run.resolve()}
            if cross_model else {'fp16': a.fp16_run.resolve(), 'int8': a.int8_run.resolve()})
    if output.exists() or any(output.is_relative_to(run) for run in runs.values()):
        p.error('output must be a new directory outside both inputs')
    annotation = common.annotation_path('val')
    images = sorted(json.loads(annotation.read_text())['images'], key=lambda im: im['id'])
    ids = [im['id'] for im in images]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('validation needs distinct, nonempty image IDs')
    annotation_sha = common.sha256(annotation)
    bindings = {key: measured_engine(run, 'int8' if cross_model else key, annotation_sha, ids)
                for key, run in runs.items()}
    if cross_model:
        base, candidate = bindings.values()
        if (base['experiment'] != 'PA18-B0' or candidate['experiment'] == base['experiment']
                or 'pa18' not in common.experiment(candidate['experiment'])
                or base['seed'] != 42 or candidate['seed'] != 42):
            raise ValueError('Expected the PA18-B0 baseline and a different registered PA18 arm, both seed 42')
        for role, run in runs.items():
            build = json.loads((run / 'quant/int8_build.json').read_text())
            recipe = {k: build[k] for k in ('calibrator', 'calibration_list_sha256', 'calibration_images',
                                            'tensorrt', 'builder_flags', 'tf32', 'profiling_verbosity')}
            if (recipe['calibrator'] != 'IInt8EntropyCalibrator2' or recipe['calibration_images'] != 500
                    or recipe['calibration_list_sha256'] != '815b333621611519a157d5ac4e6ec47c00c5c561a878b42247fd52cea0183f39'):
                raise ValueError(f'{role} does not use the frozen PA18 calibration recipe')
            bindings[role]['recipe'] = recipe
        if base['recipe'] != candidate['recipe']:
            raise ValueError('PA18 INT8 builds must use the same recipe and TensorRT version')
    else:
        for key in ('checkpoint_sha256', 'onnx_sha256', 'experiment', 'seed'):
            if bindings['fp16'][key] != bindings['int8'][key]:
                raise ValueError(f'FP16/INT8 must share {key}')
    output.mkdir(parents=True, exist_ok=False)
    engines = {key: TensorRTBackend(row['engine'], a.device) for key, row in bindings.items()}
    first, _, _ = pipeline.preprocess_rtdetr(common.DATA_ROOT / 'images/val' / images[0]['file_name'])
    for backend in engines.values():
        for _ in range(a.warmup):
            backend(first)
        timed_pass(backend, 'rtdetr', images)  # discard first pass; warm the filesystem/page cache
    rounds = []
    for n in range(a.rounds):
        order = list(runs) if n % 2 == 0 else list(reversed(runs))
        samples = {key: run_round(engines[key], images, first, a.cycles, a.executions) for key in order}
        rounds.append({'round': n + 1, 'order': order, 'samples': samples})
        print('PTQ_TIMING_ROUND', n + 1, *order, flush=True)
    result = {'engines': bindings, 'annotations_sha256': annotation_sha, 'image_ids': ids,
              'device': a.device, 'environment': common.environment_record(), 'batch': 1,
              'concurrency': 1, 'preprocess': pipeline.DEFAULT_VARIANT, 'warmup': a.warmup,
              'cycles_per_round': a.cycles, 'executions_per_round': a.executions,
              'scope': 'execute: preloaded input plus stream sync; end-to-end: cached file read through COCO records, no application queue',
              'timing': summarize(rounds, tuple(runs)), 'rounds': rounds}
    common.save_json(output / 'paired_timing.json', result)
    print('PTQ_TIMING_DONE', output, flush=True)


if __name__ == '__main__':
    main()
