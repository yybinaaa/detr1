#!/usr/bin/env python
"""How hard are a run's stem weights to round to INT8? Label-free, CPU only (#191).

    python quant/stem_weight_stats.py --exp NEU-R18A --seed 42

Reads the three stem convolutions of the run's verified FP32 export, folds a following BatchNormalization into
each (TensorRT rounds the folded weights) and rounds them as quant/stem_fakequant.py does: INT8, symmetric, one
scale per output channel. For each convolution and for the three together it reports

    sqnr_db       10 log10(sum w^2 / sum (w - q(w))^2) of the folded weights
    crest_mean    mean over output channels of max|w| / rms(w): a high crest wastes INT8 levels on a few large weights
    crest_max     its largest channel value
    absmax_ratio  max over channels of max|w| divided by the median channel's max|w| (channel imbalance)

Per-channel rounding error does not change when a channel is scaled, so a stronger BatchNormalization gain alone
does not lower sqnr_db; only the shape of each channel's weights does.

Output: <run>/quant/stem_weights.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import precision_segments  # noqa: E402
from quant.fp32_verification import require_verified_fp32  # noqa: E402


def folded_stem_weights(model):
    """[(conv name, folded weight array)] for the stem convolutions, in graph order."""
    from onnx import numpy_helper
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    consumers = {}
    for node in g.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    convs = [n for n in g.node if precision_segments.stage_of(n.name) == 'stem' and n.op_type == 'Conv']
    if len(convs) != 3:
        raise SystemExit(f'expected 3 stem Conv nodes, found {len(convs)}')
    out = []
    for conv in convs:
        w = numpy_helper.to_array(inits[conv.input[1]]).astype(np.float64)
        bn = [c for c in consumers.get(conv.output[0], []) if c.op_type == 'BatchNormalization']
        if bn:
            gamma, _, _, var = (numpy_helper.to_array(inits[n]).astype(np.float64) for n in bn[0].input[1:5])
            eps = next((a.f for a in bn[0].attribute if a.name == 'epsilon'), 1e-5)
            w = w * (gamma / np.sqrt(var + eps)).reshape(-1, 1, 1, 1)
        out.append((conv.name, w))
    return out


def weight_stats(w):
    """Statistics of one folded weight tensor [out, in, kh, kw] under per-output-channel symmetric INT8."""
    w = np.asarray(w, np.float64)
    q = precision_segments.fake_quant_weight(w.astype(np.float32)).astype(np.float64)
    flat = w.reshape(w.shape[0], -1)
    absmax = np.abs(flat).max(axis=1)
    rms = np.sqrt((flat ** 2).mean(axis=1))
    live = rms > 0
    crest = absmax[live] / rms[live]
    signal, noise = float(np.sum(w ** 2)), float(np.sum((w - q) ** 2))
    median = float(np.median(absmax[live])) if live.any() else 0.0
    return {'signal': signal, 'noise': noise,
            'sqnr_db': float('inf') if noise == 0 else 10.0 * np.log10(signal / noise),
            'crest_mean': float(crest.mean()) if crest.size else None,
            'crest_max': float(crest.max()) if crest.size else None,
            'absmax_ratio': float(absmax.max() / median) if median > 0 else None,
            'channels': int(w.shape[0]), 'dead_channels': int((~live).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    a = p.parse_args()
    import onnx

    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    if export['family'] != 'rtdetr':
        raise SystemExit('defined for RT-DETR (PResNet) exports')
    verification = require_verified_fp32(run, export['onnx'])
    convs = folded_stem_weights(onnx.load(export['onnx']))
    per_conv = {name: weight_stats(w) for name, w in convs}
    signal = sum(v['signal'] for v in per_conv.values())
    noise = sum(v['noise'] for v in per_conv.values())
    report = {'experiment': export['experiment'], 'dataset': common.DATASET, 'run': str(run),
              'onnx_sha256': export['onnx_sha256'], 'convs': per_conv,
              'stem_sqnr_db': float('inf') if noise == 0 else 10.0 * np.log10(signal / noise),
              'stem_crest_mean': float(np.mean([v['crest_mean'] for v in per_conv.values()])),
              'fp32_verification': verification, 'environment': common.environment_record()}
    common.save_json(qdir / 'stem_weights.json', report)
    print('STEM_WEIGHTS', json.dumps({'experiment': export['experiment'], 'stem_sqnr_db': report['stem_sqnr_db'],
                                      'stem_crest_mean': report['stem_crest_mean']}), flush=True)


if __name__ == '__main__':
    main()
