#!/usr/bin/env python
"""Activation statistics of the early backbone against the INT8 calibration scales, and stem scale overrides (#185).

    python quant/stem_activations.py --exp NEU-KDG18 --seed 42

Runs the run's verified ONNX file in ONNX Runtime (FP32) on the same calibration images, preprocessed the same way,
as the plain INT8 engine's IInt8EntropyCalibrator2 cache. For the network input and every tensor produced by an ONNX
node of the requested backbone stages (quant/precision_segments.py), and present in that cache, it records:

    entropy_amax   127 x the cached INT8 scale
    max, p99, p99.9, p99.99, p99.999 of |x|   (max exact; percentiles from a fixed-seed sample per image)
    clip_fraction  share of elements with |x| > entropy_amax (exact counts)
    zero_fraction  share of exact zeros (exact counts)

With --override-factors (#192) it also writes narrower ones, amax = factor x entropy_amax (tag stemcal-f070 for 0.7).
It then writes one scale-override file per --override-percentiles value for the --override-stages tensors (default:
the input and the stem): {"tag": "stemcal-p9999", "amax": {tensor: amax}}. Build each with
`build_engine.py --precision int8 --scale-override FILE`; everything else keeps the entropy scales. Nothing here
changes the plain INT8 cache.

Output: <run>/quant/stem_stats/ (statistics.json, override_<tag>.json).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import pipeline  # noqa: E402
from quant import precision_segments  # noqa: E402
from quant.build_engine import calibration_cache_key, calibration_images  # noqa: E402
from quant.fp32_verification import require_verified_fp32  # noqa: E402

PERCENTILES = (99.0, 99.9, 99.99, 99.999)


def override_tag(percentile):
    return 'stemcal-max' if percentile >= 100 else 'stemcal-p' + f'{percentile:g}'.replace('.', '')


def factor_tag(factor):
    """#192: amax = factor x the entropy amax, e.g. 0.7 -> stemcal-f070."""
    return f'stemcal-f{round(factor * 100):03d}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--stages', nargs='+', default=['stem', 'res2', 'res3'], choices=precision_segments.STAGES)
    p.add_argument('--override-stages', nargs='+', default=['stem'], choices=precision_segments.STAGES)
    p.add_argument('--no-input', action='store_true', help='leave the network input out of the overrides')
    p.add_argument('--override-percentiles', nargs='+', type=float, default=[99.99, 99.999, 100.0],
                   help='100 = the observed maximum')
    p.add_argument('--override-factors', nargs='*', type=float, default=[],
                   help='#192: also write overrides with amax = factor x entropy amax (e.g. 0.85 0.7 0.5: narrower)')
    p.add_argument('--samples-per-image', type=int, default=5000)
    p.add_argument('--calib-list', default=str(common.calibration_list()))
    p.add_argument('--device', default='cuda')
    p.add_argument('--output-dir')
    a = p.parse_args()
    if not set(a.override_stages) <= set(a.stages):
        p.error('--override-stages must be a subset of --stages')
    if any(not 0 < f < 1 for f in a.override_factors):
        p.error('--override-factors must be in (0, 1): narrower than the entropy range')
    if any(not 0 < q <= 100 for q in a.override_percentiles):
        p.error('--override-percentiles must be in (0, 100]')

    import onnx
    import onnxruntime as ort

    fingerprint = common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    if export['family'] != 'rtdetr':
        raise SystemExit('stem statistics are defined for RT-DETR (PResNet) exports')
    if common.explicit_qat(common.experiment(export['experiment'])):
        raise SystemExit('a QAT export carries its own Q/DQ scales; there is no calibration cache to compare')
    verification = require_verified_fp32(run, export['onnx'])
    cache_key = calibration_cache_key(export, a.calib_list, fingerprint, 'entropy2')
    base_cache = qdir / f'int8_calibration_{cache_key}.cache'
    if not base_cache.exists():
        raise SystemExit(f'{base_cache} is missing: build the plain INT8 engine first')
    scales = precision_segments.read_calibration_scales(base_cache.read_text())

    model = onnx.load(export['onnx'])
    graph = model.graph
    initializers = {t.name for t in graph.initializer}
    image_inputs = [i.name for i in graph.input if i.name not in initializers]
    if len(image_inputs) != 1:
        raise SystemExit(f'expected one network input, found {image_inputs}')
    input_name = image_inputs[0]
    stage_of_tensor, not_cached = {}, []
    for node in graph.node:
        stage = precision_segments.stage_of(node.name)
        if stage in a.stages:
            for out in node.output:
                if not out:
                    continue
                if out in scales:
                    stage_of_tensor[out] = stage
                else:
                    not_cached.append(out)
    if input_name in scales:
        stage_of_tensor[input_name] = 'input'
    missing = [s for s in a.stages if s not in set(stage_of_tensor.values())]
    if missing:
        raise SystemExit(f'no cached tensor matched stage(s) {missing}')

    inferred = onnx.shape_inference.infer_shapes(model)
    known = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.output)}
    existing = {o.name for o in graph.output}
    for name in stage_of_tensor:
        if name == input_name or name in existing:
            continue
        graph.output.append(known.get(name) or onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    providers = (['CUDAExecutionProvider', 'CPUExecutionProvider'] if a.device.startswith('cuda')
                 else ['CPUExecutionProvider'])
    session = ort.InferenceSession(model.SerializeToString(), providers=providers)
    fetch = [n for n in stage_of_tensor if n != input_name]

    images = calibration_images(a.calib_list)
    rng = np.random.default_rng(185)
    stats = {n: {'max': 0.0, 'elements': 0, 'clipped': 0, 'zeros': 0, 'sum': 0.0, 'sum_sq': 0.0, 'samples': []}
             for n in stage_of_tensor}
    for k, path in enumerate(images, 1):
        x, _, _ = pipeline.PREPROCESS['rtdetr'](path)
        values = dict(zip(fetch, session.run(fetch, {input_name: x})))
        values[input_name] = x
        for name, row in stats.items():
            v = np.abs(np.asarray(values[name], dtype=np.float32)).ravel()
            amax = scales[name] * 127.0
            row['max'] = max(row['max'], float(v.max()))
            row['elements'] += v.size
            row['clipped'] += int((v > amax).sum())
            row['zeros'] += int((v == 0).sum())
            row['sum'] += float(v.sum(dtype=np.float64))
            row['sum_sq'] += float(np.square(v, dtype=np.float64).sum())
            take = min(a.samples_per_image, v.size)
            row['samples'].append(v[rng.choice(v.size, size=take, replace=False)] if take < v.size else v.copy())
        if k % 50 == 0:
            print('STATS', k, len(images), flush=True)

    out_dir = common.resolve(a.output_dir) if a.output_dir else qdir / 'stem_stats'
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, row in stats.items():
        sample = np.concatenate(row['samples'])
        pct = {f'p{q:g}': float(np.percentile(sample, q)) for q in PERCENTILES}
        mean = row['sum'] / row['elements']
        amax = scales[name] * 127.0
        tensors[name] = {'stage': stage_of_tensor[name], 'entropy_amax': amax, 'max': row['max'], **pct,
                         'mean_abs': mean, 'rms': float(np.sqrt(row['sum_sq'] / row['elements'])),
                         'clip_fraction': row['clipped'] / row['elements'],
                         'zero_fraction': row['zeros'] / row['elements'],
                         'max_over_entropy_amax': row['max'] / amax,
                         'p99.99_over_entropy_amax': pct['p99.99'] / amax,
                         'elements': row['elements'], 'sampled': int(sample.size)}

    chosen = [n for n, s in stage_of_tensor.items()
              if s in a.override_stages or (s == 'input' and not a.no_input)]
    overrides = []
    for q in a.override_percentiles:
        key = 'max' if q >= 100 else f'p{q:g}'
        if key not in tensors[chosen[0]]:
            sample_q = {n: float(np.percentile(np.concatenate(stats[n]['samples']), q)) for n in chosen}
        else:
            sample_q = {n: tensors[n][key] for n in chosen}
        tag = override_tag(q)
        amax = {n: v for n, v in sample_q.items() if v > 0}
        dropped = sorted(set(chosen) - set(amax))
        record = {'tag': tag, 'percentile': q, 'stages': a.override_stages, 'include_input': not a.no_input,
                  'amax': amax, 'not_overridden_zero_amax': dropped, 'base_cache': str(base_cache),
                  'base_cache_sha256': common.sha256(base_cache)}
        target = out_dir / f'override_{tag}.json'
        common.save_json(target, record)
        overrides.append({'tag': tag, 'file': str(target), 'tensors': len(amax)})

    for f in a.override_factors:
        tag = factor_tag(f)
        amax = {n: f * tensors[n]['entropy_amax'] for n in chosen if tensors[n]['entropy_amax'] > 0}
        record = {'tag': tag, 'factor': f, 'stages': a.override_stages, 'include_input': not a.no_input,
                  'amax': amax, 'not_overridden_zero_amax': sorted(set(chosen) - set(amax)),
                  'base_cache': str(base_cache), 'base_cache_sha256': common.sha256(base_cache)}
        target = out_dir / f'override_{tag}.json'
        common.save_json(target, record)
        overrides.append({'tag': tag, 'file': str(target), 'tensors': len(amax)})

    by_stage = {}
    for name, t in tensors.items():
        g = by_stage.setdefault(t['stage'], {'tensors': 0, 'clip_fraction_max': 0.0, 'max_over_entropy_amax_max': 0.0})
        g['tensors'] += 1
        g['clip_fraction_max'] = max(g['clip_fraction_max'], t['clip_fraction'])
        g['max_over_entropy_amax_max'] = max(g['max_over_entropy_amax_max'], t['max_over_entropy_amax'])
    report = {'experiment': export['experiment'], 'dataset': common.DATASET, 'run': str(run),
              'onnx_sha256': export['onnx_sha256'], 'calibration_list': a.calib_list,
              'calibration_list_sha256': common.sha256(a.calib_list), 'calibration_images': len(images),
              'base_cache': str(base_cache), 'base_cache_sha256': common.sha256(base_cache),
              'input_size': pipeline.SIZE, 'stages': a.stages, 'samples_per_image': a.samples_per_image,
              'providers': session.get_providers(), 'by_stage': by_stage, 'tensors': tensors,
              'uncached_stage_tensors': sorted(not_cached), 'overrides': overrides,
              'split_fingerprint': fingerprint, 'fp32_verification': verification,
              'environment': common.environment_record()}
    common.save_json(out_dir / 'statistics.json', report)
    print('STEM_STATS', json.dumps({'experiment': export['experiment'], 'by_stage': by_stage,
                                    'overrides': overrides}), flush=True)


if __name__ == '__main__':
    main()
