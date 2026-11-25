#!/usr/bin/env python
"""Per-stage end-to-end timing on the validation set.

Splits the accuracy-pass time of evaluate_backend.py into disk read, decode, preprocess
(resize/letterbox + normalisation), inference (H2D + execution + D2H) and postprocess,
with the same backends, engines and pre/post-processing. The first pass over the images
warms the page cache and is reported separately; later passes are the measurement.
Writes quant/stage_timing_<backend>_<precision>.json in the run directory; --preprocess (RT-DETR, TensorRT
only) times a deployment variant of quant/pipeline.py and adds a _pre-<variant> suffix.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import pipeline  # noqa: E402
from quant.evaluate_backend import OnnxRuntimeBackend, TensorRTBackend  # noqa: E402
from quant.fp32_verification import require_verified_engine  # noqa: E402

STAGES = ['read', 'decode', 'preprocess', 'inference', 'postprocess']


def summary(values):
    v = np.asarray(values, dtype=np.float64)
    return {'mean': float(v.mean()), 'median': float(np.median(v)), 'p95': float(np.quantile(v, 0.95)),
            'min': float(v.min()), 'max': float(v.max()), 'n': int(v.size)}


def timed_pass(backend, family, images, variant=pipeline.DEFAULT_VARIANT, *, image_root=None, detections=None):
    decode, transform, _ = pipeline.steps(family, variant)
    image_root = common.DATA_ROOT / 'images/val' if image_root is None else Path(image_root)
    times = {stage: [] for stage in STAGES + ['total']}
    for info in images:
        t0 = time.perf_counter()
        with open(image_root / info['file_name'], 'rb') as handle:
            data = handle.read()
        t1 = time.perf_counter()
        decoded = decode(data)
        t2 = time.perf_counter()
        x, meta, (w, h) = transform(decoded)
        if (w, h) != (info['width'], info['height']):
            raise ValueError(f"{info['file_name']} decodes to {(w, h)}, COCO says {(info['width'], info['height'])}")
        t3 = time.perf_counter()
        outputs = backend(x)  # returns host arrays: H2D + execution + D2H finished
        t4 = time.perf_counter()
        result = pipeline.postprocess(family, outputs, meta, w, h, info['id'])
        t5 = time.perf_counter()
        if detections is not None:
            detections.extend(result)
        for stage, (a, b) in zip(STAGES, [(t0, t1), (t1, t2), (t2, t3), (t3, t4), (t4, t5)]):
            times[stage].append((b - a) * 1000)
        times['total'].append((t5 - t0) * 1000)
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--backend', choices=['onnxruntime', 'tensorrt'], required=True)
    p.add_argument('--precision', choices=['fp32', 'fp16', 'int8'], default='fp32')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--passes', type=int, default=2, help='passes over the images; the first only warms the page cache')
    p.add_argument('--warmup', type=int, default=50, help='inference calls on the first image before timing')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--preprocess', choices=pipeline.VARIANTS, default=pipeline.DEFAULT_VARIANT,
                   help='RT-DETR deployment preprocessing (TensorRT only); default: the training transform')
    a = p.parse_args()
    if a.passes < 2:
        p.error('--passes must be at least 2 (one warm-up pass plus measurement)')
    common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    family = export['family']
    if a.backend == 'tensorrt':
        require_verified_engine(run, a.precision)
        engine_path = qdir / f'{a.precision}.engine'
        backend = TensorRTBackend(engine_path, a.device)
    else:
        if a.precision != 'fp32':
            p.error('ONNX Runtime uses the FP32 export')
        if a.preprocess != pipeline.DEFAULT_VARIANT:
            p.error('--preprocess is TensorRT only')
        engine_path = Path(export['onnx'])
        backend = OnnxRuntimeBackend(engine_path, a.device)
    gt = json.loads(common.annotation_path('val').read_text())
    images = sorted(gt['images'], key=lambda x: x['id'])[:a.limit or None]
    try:
        _, _, preprocess = pipeline.steps(family, a.preprocess)
    except ValueError as error:
        p.error(str(error))
    first_x, _, _ = preprocess(common.DATA_ROOT / 'images/val' / images[0]['file_name'])
    for _ in range(a.warmup):
        backend(first_x)
    passes = [timed_pass(backend, family, images, a.preprocess) for _ in range(a.passes)]
    measured = {stage: [v for times in passes[1:] for v in times[stage]] for stage in STAGES + ['total']}
    total_mean = float(np.mean(measured['total']))
    report = {
        'run': str(run), 'experiment': export.get('experiment'), 'family': family,
        'backend': a.backend, 'precision': a.precision, 'preprocess': a.preprocess, 'device': a.device,
        'engine': str(engine_path), 'engine_sha256': common.sha256(engine_path),
        'images': len(images), 'passes': a.passes, 'warmup_calls': a.warmup,
        'stages_ms': {stage: summary(measured[stage]) for stage in STAGES + ['total']},
        'stage_share_of_mean_total': {stage: float(np.mean(measured[stage])) / total_mean for stage in STAGES},
        'first_pass_ms': {stage: summary(passes[0][stage]) for stage in STAGES + ['total']},
        'definitions': {
            'read': 'open + read of the encoded file (page cache warm after the first pass)',
            'decode': 'PIL (RT-DETR) or OpenCV (YOLO) decode of the bytes, as in quant/pipeline.py; a --preprocess '
                      'variant uses its own decode (PIL draft or OpenCV, optionally at half resolution)',
            'preprocess': 'resize/letterbox, channel order and [0, 1] scaling to the 1280 input',
            'inference': 'host input -> H2D + execution + D2H host outputs, synchronised',
            'postprocess': 'score filter, top-300, canvas-to-original boxes, COCO records',
        },
        'note': 'Single process, batch 1, sequential stages; not a pipelined throughput measurement.',
        'cpu_count': os.cpu_count(),
        'environment': common.environment_record(),
    }
    out = qdir / f'stage_timing_{a.backend}_{a.precision}{pipeline.variant_tag(a.preprocess)}.json'
    common.save_json(out, report)
    print('STAGE_TIMING', out, json.dumps({s: round(report['stages_ms'][s]['mean'], 3) for s in STAGES + ['total']}))


if __name__ == '__main__':
    main()
