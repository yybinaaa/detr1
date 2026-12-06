#!/usr/bin/env python
"""Empirical bias correction of INT8 weight rounding for the stem (or the whole backbone) of a run (#193).

    python quant/bias_correction.py --exp NEU-KDG18 --seed 42 [--scope stem|backbone] [--images 200]

Rounding a convolution's weights W (BatchNormalization folded in, per output channel, symmetric INT8, as TensorRT
does) to W~ shifts the mean of its output by eps E[x], eps = W~ - W, x the convolution's input (Nagel et al. 2019,
docs/papers/quantization/04; Banner et al. 2019, 05; Nagel et al. 2021, 08 section 3.4). Subtracting that shift
from the bias costs nothing at inference. Few weights per output channel make the shift large; the first stem
convolution has 27 (3x3x3), and on a low-contrast image the mean E[x] is large next to the variations that carry the
signal, so the shift weighs more (#189, #191).

E[x] per input channel: the mean over channel positions and the first --images calibration images of the FP32
export, read through ReduceMean outputs added to the graph. The correction for output channel c is
delta_c = sum_{i,h,w} eps[c,i,h,w] E[x_i] (border positions, where zero padding cuts the window, are ignored).
It is subtracted from the following BatchNormalization's beta, or from the convolution's bias.

Output: <run>/quant/biascorr-<scope>.onnx (FP32 weights unchanged, only biases moved; not archived) and
<run>/quant/biascorr-<scope>.json. Deploy: build_engine.py --precision int8 --onnx-variant biascorr-<scope>
(TensorRT rounds the same weights the same way, so the correction matches) -> evaluate_backend.py --engine-variant
biascorr-<scope>. quant/stem_fakequant.py --modes wb wab applies the same correction to its fake-quantized graphs.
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
from quant.fp32_verification import require_verified_fp32  # noqa: E402

SCOPES = ('stem', 'backbone')


def in_scope(name, scope):
    return (precision_segments.stage_of(name) == 'stem' if scope == 'stem'
            else precision_segments.segment_of(name) == 'backbone')


def scope_convs(model, scope):
    convs = [n for n in model.graph.node if n.op_type == 'Conv' and in_scope(n.name, scope)]
    if scope == 'stem' and len(convs) != 3:
        raise SystemExit(f'expected 3 stem Conv nodes, found {len(convs)}')
    if not convs:
        raise SystemExit(f'no Conv node in scope {scope}')
    return convs


def _attr(node, name, default):
    return next((a.i for a in node.attribute if a.name == name), default)


def fold_scale(model, conv):
    """(BatchNormalization node or None, per-output-channel folding factor k = gamma / sqrt(var + eps))."""
    from onnx import numpy_helper
    inits = {t.name: t for t in model.graph.initializer}
    bns = [n for n in model.graph.node if n.op_type == 'BatchNormalization' and n.input[0] == conv.output[0]]
    out_channels = numpy_helper.to_array(inits[conv.input[1]]).shape[0]
    if not bns:
        return None, np.ones(out_channels)
    gamma, _, _, var = (numpy_helper.to_array(inits[n]).astype(np.float64) for n in bns[0].input[1:5])
    eps = next((a.f for a in bns[0].attribute if a.name == 'epsilon'), 1e-5)
    return bns[0], gamma / np.sqrt(var + eps)


def weight_error(w, k, bits=8):
    """eps of the folded weights: TensorRT's per-channel INT8 rounding of w*k minus w*k (float64). bits < 8: the
    simulated lower-precision rounding of #195."""
    folded = np.asarray(w, np.float64) * np.asarray(k, np.float64).reshape(-1, 1, 1, 1)
    return precision_segments.fake_quant_weight(folded, bits=bits) - folded


def output_shift(eps, mean):
    """delta_c = sum over input channel and kernel of eps[c, i, h, w] * E[x_i] (groups = 1)."""
    eps = np.asarray(eps, np.float64)
    mean = np.asarray(mean, np.float64)
    if eps.shape[1] != mean.shape[0]:
        raise ValueError(f'weight has {eps.shape[1]} input channels, the mean {mean.shape[0]}')
    return np.einsum('cihw,i->c', eps, mean)


def with_input_means(model, convs):
    """A copy of the model that also outputs the per-channel mean of every given convolution's input."""
    import copy
    from onnx import helper, TensorProto
    m = copy.deepcopy(model)
    names = {}
    opset = next((o.version for o in m.opset_import if o.domain in ('', 'ai.onnx')), 13)
    for conv in convs:
        if _attr(conv, 'group', 1) != 1:
            raise SystemExit(f'{conv.name} is a grouped convolution; not supported')
        x = conv.input[0]
        if x in names:
            continue
        out = f'{x}__biascorr_mean'
        if opset >= 18:
            axes = f'{out}__axes'
            m.graph.initializer.append(helper.make_tensor(axes, TensorProto.INT64, [3], [0, 2, 3]))
            m.graph.node.append(helper.make_node('ReduceMean', [x, axes], [out], keepdims=0))
        else:
            m.graph.node.append(helper.make_node('ReduceMean', [x], [out], axes=[0, 2, 3], keepdims=0))
        # Reducing N, H and W leaves one dimension for the input channels.
        m.graph.output.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [None]))
        names[x] = out
    return m, names


def input_means(model, convs, images, providers):
    """{conv input tensor: per-channel mean over positions and images} on the FP32 model."""
    import onnxruntime as ort
    m, names = with_input_means(model, convs)
    session = ort.InferenceSession(m.SerializeToString(), providers=providers)
    inits = {t.name for t in model.graph.initializer}
    input_name = next(i.name for i in model.graph.input if i.name not in inits)
    fetch = list(names.values())
    sums = {k: None for k in names}
    for n, path in enumerate(images, 1):
        x, _, _ = pipeline.PREPROCESS['rtdetr'](path)
        values = session.run(fetch, {input_name: x})
        for key, value in zip(names, values):
            v = np.asarray(value, np.float64)
            sums[key] = v if sums[key] is None else sums[key] + v
        if n % 50 == 0:
            print('BIASCORR_MEANS', n, len(images), flush=True)
    return {k: v / len(images) for k, v in sums.items()}, session.get_providers()


def corrections(model, convs, means, bits=8):
    """[(conv, bn or None, delta, eps)] for the given convolutions (weights rounded to `bits`)."""
    from onnx import numpy_helper
    inits = {t.name: t for t in model.graph.initializer}
    out = []
    for conv in convs:
        w = numpy_helper.to_array(inits[conv.input[1]]).astype(np.float64)
        bn, k = fold_scale(model, conv)
        eps = weight_error(w, k, bits)
        out.append((conv, bn, output_shift(eps, means[conv.input[0]]), eps))
    return out


def apply_deltas(model, deltas):
    """Subtract deltas {conv node name: delta} from each convolution's following BatchNormalization beta (or its
    bias, added if absent), in place; returns the model."""
    from onnx import numpy_helper
    inits = {t.name: t for t in model.graph.initializer}
    users = {}
    for node in model.graph.node:
        for name in node.input:
            users[name] = users.get(name, 0) + 1
    convs = {n.name: n for n in model.graph.node if n.op_type == 'Conv'}
    missing = sorted(set(deltas) - set(convs))
    if missing:
        raise SystemExit(f'no Conv node named {missing[:3]}')
    for conv_name, delta in deltas.items():
        conv = convs[conv_name]
        bn, _ = fold_scale(model, conv)
        if bn is not None:
            name = bn.input[2]
        elif len(conv.input) > 2 and conv.input[2]:
            name = conv.input[2]
        else:
            name = f'{conv.name}__biascorr_bias'
            model.graph.initializer.append(numpy_helper.from_array(np.zeros(len(delta), np.float32), name))
            conv.input.append(name)
            inits[name] = model.graph.initializer[-1]
            users[name] = 1
        if users.get(name, 0) != 1:
            raise SystemExit(f'{name} is shared by {users.get(name)} nodes; refusing to move it')
        value = numpy_helper.to_array(inits[name]).astype(np.float64) - np.asarray(delta, np.float64)
        inits[name].CopyFrom(numpy_helper.from_array(value.astype(np.float32), name))
    return model


def stem_deltas(model, images, providers, bits=8):
    """{stem conv name: delta} on the FP32 model, E[x] from the given images."""
    convs = scope_convs(model, 'stem')
    means, _ = input_means(model, convs, images, providers)
    return {conv.name: delta for conv, _, delta, _ in corrections(model, convs, means, bits)}


def summary(fixes, model):
    from onnx import numpy_helper
    inits = {t.name: t for t in model.graph.initializer}
    rows = []
    for conv, bn, delta, eps in fixes:
        w = numpy_helper.to_array(inits[conv.input[1]]).astype(np.float64)
        _, k = fold_scale(model, conv)
        folded = w * k.reshape(-1, 1, 1, 1)
        rows.append({'conv': conv.name, 'target': (bn.input[2] if bn is not None else 'conv bias'),
                     'weights_per_channel': int(np.prod(w.shape[1:])),
                     'delta_abs_mean': float(np.abs(delta).mean()), 'delta_abs_max': float(np.abs(delta).max()),
                     'weight_sqnr_db': float(10 * np.log10(np.sum(folded ** 2) / max(np.sum(eps ** 2), 1e-300))),
                     'delta': [float(d) for d in delta]})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--scope', choices=SCOPES, default='stem')
    p.add_argument('--images', type=int, default=200, help='first N calibration images for E[x]')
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
    base = onnx.load(export['onnx'])
    convs = scope_convs(base, a.scope)
    providers = (['CUDAExecutionProvider', 'CPUExecutionProvider'] if a.device.startswith('cuda')
                 else ['CPUExecutionProvider'])
    images = calibration_images(a.calib_list)[:a.images]
    means, used = input_means(base, convs, images, providers)
    fixes = corrections(base, convs, means)
    tag = f'biascorr-{a.scope}'
    model = apply_deltas(base, {conv.name: delta for conv, _, delta, _ in fixes})
    onnx.checker.check_model(model)
    path = qdir / f'{tag}.onnx'
    onnx.save(model, str(path))
    report = {'experiment': export['experiment'], 'dataset': common.DATASET, 'run': str(run), 'scope': a.scope,
              'tag': tag, 'onnx': str(path), 'onnx_variant_sha256': common.sha256(path),
              'base_onnx_sha256': export['onnx_sha256'], 'calibration_list': a.calib_list,
              'calibration_list_sha256': common.sha256(a.calib_list), 'mean_images': len(images),
              'input_means': {k: [float(x) for x in v] for k, v in means.items()},
              'convs': summary(fixes, onnx.load(export['onnx'])), 'providers': used,
              'fp32_verification': verification, 'environment': common.environment_record()}
    common.save_json(qdir / f'{tag}.json', report)
    print('BIAS_CORRECTION', json.dumps({'experiment': export['experiment'], 'scope': a.scope, 'convs': len(fixes),
                                         'delta_abs_mean': [r['delta_abs_mean'] for r in report['convs'][:3]]}),
          flush=True)


if __name__ == '__main__':
    main()
