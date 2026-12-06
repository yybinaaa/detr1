#!/usr/bin/env python
"""Cross-layer equalization of the stem (DFQ, Nagel et al. 2019), the known training-free baseline (#195).

    python quant/stem_cle.py --exp NEU-R18A --seed 42 [--bias-correction]

Data-free quantization (docs/papers/quantization/04) has two parts: cross-layer equalization (CLE) and bias
correction. #193 tested the bias correction alone (bias_correction.py). This script adds CLE on the stem, so the
full DFQ recipe can be set against the per-image normalization of #194:

    conv1_1 -> ReLU -> conv1_2 -> ReLU -> conv1_3 -> ReLU -> MaxPool     (BatchNormalization folded first)

For each pair (conv1_1, conv1_2) and (conv1_2, conv1_3), channel i of the first convolution's output is divided by
s_i = sqrt(r1_i / r2_i) and the matching input channel of the second is multiplied by s_i (r1_i: largest |weight| of
output channel i of the first, r2_i: of input channel i of the second), so both reach sqrt(r1_i r2_i). ReLU commutes
with a positive scale and zero padding stays zero, so the stem output is unchanged in floating point; the pass is
repeated --iterations times. TensorRT rounds weights per output channel, so CLE mainly changes the per-tensor
activation ranges of the two inner ReLU outputs.

--bias-correction then applies the static bias correction of bias_correction.py to the equalized graph (CLE + bias
correction = DFQ).

Writes <run>/quant/stemcle[b].onnx (not archived) and <run>/quant/stemcle[b].json, which binds it to the export
(build_engine.py --onnx-variant stemcle[b]) and holds the floating-point equivalence check of the stem output (ONNX
Runtime, base vs rewrite, before the bias correction; nothing is written if it fails).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import bias_correction, stem_normalize  # noqa: E402
from quant.fp32_verification import require_verified_fp32  # noqa: E402


def tag_of(bc):
    return 'stemcle' + ('b' if bc else '')


def fold_stem(model):
    """A copy of the model with the stem's BatchNormalization folded into its convolutions (each conv then has its
    own weight and bias initializers). Returns (model, [(conv, relu)])."""
    from onnx import numpy_helper
    m = copy.deepcopy(model)
    g = m.graph
    chain, _ = stem_normalize.stem_chain(m)
    inits = {t.name: t for t in g.initializer}
    out = []
    for conv, bn, relu in chain:
        w = numpy_helper.to_array(inits[conv.input[1]]).astype(np.float64)
        b = (numpy_helper.to_array(inits[conv.input[2]]).astype(np.float64) if len(conv.input) > 2 and conv.input[2]
             else np.zeros(w.shape[0]))
        if bn is not None:
            gamma, beta, mean, var = (numpy_helper.to_array(inits[n]).astype(np.float64) for n in bn.input[1:5])
            eps = next((a.f for a in bn.attribute if a.name == 'epsilon'), 1e-5)
            k = gamma / np.sqrt(var + eps)
            w, b = w * k.reshape(-1, 1, 1, 1), (b - mean) * k + beta
            del conv.output[:]
            conv.output.append(bn.output[0])
            g.node.remove(bn)
        wname, bname = f'{conv.name}__cle_w', f'{conv.name}__cle_b'
        g.initializer.extend([numpy_helper.from_array(w.astype(np.float32), wname),
                              numpy_helper.from_array(b.astype(np.float32), bname)])
        x = conv.input[0]
        del conv.input[:]
        conv.input.extend([x, wname, bname])
        out.append((conv, relu))
    return m, out


def equalize(weights, biases, iterations):
    """CLE over consecutive (W, b) pairs (float64 arrays, OIHW); returns new lists and per-pair scale records."""
    weights, biases = [w.copy() for w in weights], [b.copy() for b in biases]
    for _ in range(iterations):
        for j in range(len(weights) - 1):
            w1, w2 = weights[j], weights[j + 1]
            r1 = np.abs(w1).reshape(w1.shape[0], -1).max(axis=1)
            r2 = np.abs(w2).transpose(1, 0, 2, 3).reshape(w2.shape[1], -1).max(axis=1)
            s = np.where((r1 > 0) & (r2 > 0), np.sqrt(r1 / np.where(r2 > 0, r2, 1.0)), 1.0)
            weights[j] = w1 / s.reshape(-1, 1, 1, 1)
            biases[j] = biases[j] / s
            weights[j + 1] = w2 * s.reshape(1, -1, 1, 1)
    return weights, biases


def channel_ranges(weights):
    """Per output channel max |w| of each convolution: summary of how unequal the channels are."""
    rows = []
    for w in weights:
        r = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
        rows.append({'min': float(r.min()), 'max': float(r.max()), 'max_over_min': float(r.max() / max(r.min(), 1e-12))})
    return rows


def rewrite(model, iterations=20):
    """The equalized stem graph (new model) and range summaries before and after."""
    from onnx import numpy_helper
    m, convs = fold_stem(model)
    inits = {t.name: t for t in m.graph.initializer}
    weights = [numpy_helper.to_array(inits[c.input[1]]).astype(np.float64) for c, _ in convs]
    biases = [numpy_helper.to_array(inits[c.input[2]]).astype(np.float64) for c, _ in convs]
    before = channel_ranges(weights)
    weights, biases = equalize(weights, biases, iterations)
    for (conv, _), w, b in zip(convs, weights, biases):
        inits[conv.input[1]].CopyFrom(numpy_helper.from_array(w.astype(np.float32), conv.input[1]))
        inits[conv.input[2]].CopyFrom(numpy_helper.from_array(b.astype(np.float32), conv.input[2]))
    return m, {'before': before, 'after': channel_ranges(weights), 'iterations': iterations}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--bias-correction', action='store_true')
    p.add_argument('--iterations', type=int, default=20)
    p.add_argument('--images', type=int, default=200, help='calibration images for E[x] of the bias correction')
    p.add_argument('--check-images', type=int, default=20)
    p.add_argument('--tolerance', type=float, default=1e-4)
    p.add_argument('--calib-list', default=str(common.calibration_list()))
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    import onnx
    from quant.build_engine import calibration_images

    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    if export['family'] != 'rtdetr' or common.explicit_qat(common.experiment(export['experiment'])):
        raise SystemExit('defined for calibrated RT-DETR (PResNet) exports')
    verification = require_verified_fp32(run, export['onnx'])
    providers = (['CUDAExecutionProvider', 'CPUExecutionProvider'] if a.device.startswith('cuda')
                 else ['CPUExecutionProvider'])
    images = calibration_images(a.calib_list)
    base = onnx.load(export['onnx'])
    model, ranges = rewrite(base, a.iterations)
    onnx.checker.check_model(model)
    worst = stem_normalize.equivalence(base, model, images[:a.check_images], providers)
    if worst['max_rel'] > a.tolerance:
        raise SystemExit(f'the rewrite is not equivalent in FP32: {worst}; nothing written')
    deltas = None
    if a.bias_correction:
        convs = bias_correction.scope_convs(model, 'stem')
        means, _ = bias_correction.input_means(model, convs, images[:a.images], providers)
        fixes = bias_correction.corrections(model, convs, means)
        bias_correction.apply_deltas(model, {conv.name: delta for conv, _, delta, _ in fixes})
        deltas = {conv.name: [float(d) for d in delta] for conv, _, delta, _ in fixes}
    tag = tag_of(a.bias_correction)
    path = qdir / f'{tag}.onnx'
    onnx.save(model, str(path))
    report = {'experiment': export['experiment'], 'dataset': common.DATASET, 'run': str(run), 'tag': tag,
              'bias_correction': a.bias_correction, 'channel_ranges': ranges, 'onnx': str(path),
              'onnx_variant_sha256': common.sha256(path), 'base_onnx_sha256': export['onnx_sha256'],
              'equivalence': worst, 'equivalence_images': a.check_images, 'tolerance': a.tolerance,
              'bias_deltas': deltas, 'calibration_list': a.calib_list,
              'calibration_list_sha256': common.sha256(a.calib_list), 'mean_images': a.images,
              'fp32_verification': verification, 'environment': common.environment_record()}
    common.save_json(qdir / f'{tag}.json', report)
    print('STEM_CLE', json.dumps({'experiment': export['experiment'], 'tag': tag, 'equivalence_max_rel': worst['max_rel'],
                                  'max_over_min_before': [r['max_over_min'] for r in ranges['before']],
                                  'max_over_min_after': [r['max_over_min'] for r in ranges['after']]}), flush=True)


if __name__ == '__main__':
    main()
