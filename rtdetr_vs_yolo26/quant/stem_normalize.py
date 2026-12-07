#!/usr/bin/env python
"""Per-image contrast normalization of the stem, exact in floating point (#194).

    python quant/stem_normalize.py --exp NEU-KDG18 --seed 42 --mean image --scale image --bias-correction

#191 and #193 found that the INT8 loss of the stem follows the contrast of the image being processed: rounding the
first convolution's weights adds eps * mu to its output (mu the image mean), which weighs more when the variations
that carry the signal are small. A static correction (bias_correction.py) removes it only for the calibration
images' average mean. This rewrite removes it for every image:

    x~ = (Pad(x) - mu) / sigma                      mu, sigma: this image's mean and standard deviation (scalars)
    conv1_1: y1 = sigma * (W1 * x~) + mu * S1 + b1  S1 = sum of W1 per output channel; Pad first, so the zero border
                                                    of x becomes -mu/sigma in x~ and the identity holds everywhere
    ReLU is positively homogeneous and max pooling commutes with a positive scale, so the stem runs on
        z_k = W_k * a_{k-1}~ + c_k,  a_k~ = ReLU(z_k),  c_1 = (mu * S1 + b1) / sigma,  c_k = b_k / sigma (k = 2, 3)
    and its output is sigma * MaxPool(a_3~), the original stem output.

The convolutions keep their FP32 weights; TensorRT rounds them as before and quantizes x~, a_1~, a_2~, whose ranges no
longer move with the image's contrast. The image mean reaches conv1_1 only through mu * S1, computed with the FP32
weights, so eps * mu is gone. --bias-correction also subtracts the static bias correction of the three convolutions
measured in the normalized domain (E[x~], E[a~] from calibration images), where it no longer depends on contrast.

--mean / --scale select each part for ablations (#194): image (per image), static (calibration-set average, the
same for every image: a static shift as in Outlier Suppression+), none. With --mean none, sigma is the image RMS.

Writes <run>/quant/stemnorm-<m><s>[b].onnx (m, s in n/s/i; b with --bias-correction; not archived) and the record
<run>/quant/stemnorm-<m><s>[b].json, which binds it to the export (build_engine.py --onnx-variant) and holds the
floating-point equivalence check of the stem output before the bias correction (ONNX Runtime, base vs rewrite).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import bias_correction, pipeline  # noqa: E402
from quant.fp32_verification import require_verified_fp32  # noqa: E402

MODES = ('none', 'static', 'image')
LETTER = {'none': 'n', 'static': 's', 'image': 'i'}
EPS = 1e-4  # floor on sigma, in input units ([0, 1] pixels)


def tag_of(mean, scale, bc):
    return f'stemnorm-{LETTER[mean]}{LETTER[scale]}' + ('b' if bc else '')


def _attr(node, name, default=None):
    from onnx import helper
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def _set_attr(node, name, value):
    from onnx import helper
    for i, a in enumerate(node.attribute):
        if a.name == name:
            del node.attribute[i]
            break
    node.attribute.append(helper.make_attribute(name, value))


def stem_chain(model):
    """[(conv, bn or None, relu)] for the three stem convolutions, and the max pool after the third ReLU."""
    convs = bias_correction.scope_convs(model, 'stem')
    users = {}
    for node in model.graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)

    def only(tensor, op):
        nodes = users.get(tensor, [])
        if len(nodes) != 1 or nodes[0].op_type != op:
            raise SystemExit(f'{tensor}: expected one {op} consumer, found {[n.op_type for n in nodes]}')
        return nodes[0]

    chain = []
    for conv in convs:
        if (_attr(conv, 'group', 1) != 1 or any(d != 1 for d in _attr(conv, 'dilations', [1, 1]))
                or _attr(conv, 'auto_pad', b'NOTSET') not in (b'NOTSET', 'NOTSET')):
            raise SystemExit(f'{conv.name}: grouped, dilated or auto-padded convolution not supported')
        nxt = users.get(conv.output[0], [])
        bn = nxt[0] if len(nxt) == 1 and nxt[0].op_type == 'BatchNormalization' else None
        relu = only((bn or conv).output[0], 'Relu')
        chain.append((conv, bn, relu))
    for (_, _, relu), (conv, _, _) in zip(chain, chain[1:]):
        if conv.input[0] != relu.output[0]:
            raise SystemExit(f'{conv.name} does not read the previous stem ReLU')
    pool = only(chain[-1][2].output[0], 'MaxPool')
    return chain, pool


def topo_sort(graph):
    known = {i.name for i in graph.input} | {t.name for t in graph.initializer} | {''}
    pending, ordered = list(graph.node), []
    while pending:
        ready = [n for n in pending if all(i in known for i in n.input)]
        if not ready:
            raise SystemExit(f'graph has a cycle or a missing tensor near {pending[0].name}')
        for n in ready:
            ordered.append(n)
            known.update(n.output)
        pending = [n for n in pending if n not in ready]
    del graph.node[:]
    graph.node.extend(ordered)


def rewrite(model, mean, scale, consts):
    """The normalized-stem graph (a new model). consts: {'mu': float, 'sigma': float} for static modes. The bias
    correction placeholders d1..d3 (zeros) are returned by name, to be filled in by apply_bias_correction()."""
    from onnx import helper, numpy_helper, TensorProto
    if mean not in MODES or scale not in MODES:
        raise ValueError('mean and scale are none, static or image')
    m = copy.deepcopy(model)
    g = m.graph
    chain, pool = stem_chain(m)
    inits = {t.name: t for t in g.initializer}
    opset = next((o.version for o in m.opset_import if o.domain in ('', 'ai.onnx')), 13)
    new = []

    def const(name, value, dtype=np.float32):
        arr = np.asarray(value, dtype=dtype)
        g.initializer.append(numpy_helper.from_array(arr, name))
        return name

    def node(op, inputs, out, **kw):
        new.append(helper.make_node(op, inputs, [out], name=out, **kw))
        return out

    def reduce_all(x, out):
        if opset >= 18:
            axes = const(f'{out}__axes', [0, 1, 2, 3], dtype=np.int64)
            return node('ReduceMean', [x, axes], out, keepdims=1)
        return node('ReduceMean', [x], out, axes=[0, 1, 2, 3], keepdims=1)

    # Fold BN and collect folded weights / biases.
    convs, biases, weights = [], [], []
    for conv, bn, relu in chain:
        w = numpy_helper.to_array(inits[conv.input[1]]).astype(np.float64)
        b = (numpy_helper.to_array(inits[conv.input[2]]).astype(np.float64) if len(conv.input) > 2 and conv.input[2]
             else np.zeros(w.shape[0]))
        if bn is not None:
            gamma, beta, bmean, var = (numpy_helper.to_array(inits[n]).astype(np.float64) for n in bn.input[1:5])
            k = gamma / np.sqrt(var + _attr(bn, 'epsilon', 1e-5))
            w, b = w * k.reshape(-1, 1, 1, 1), (b - bmean) * k + beta
            out = bn.output[0]
            g.node.remove(bn)
        else:
            out = conv.output[0]
        wname = const(f'{conv.name}__stemnorm_w', w)
        raw = f'{out}__stemnorm_raw'
        x_in = conv.input[0]
        del conv.input[:]
        conv.input.extend([x_in, wname])
        del conv.output[:]
        conv.output.append(raw)
        convs.append((conv, raw, out))
        biases.append(b)
        weights.append(w)

    # Input statistics.
    conv1 = convs[0][0]
    x = conv1.input[0]
    if mean == 'image' or scale == 'image':
        mu_img = reduce_all(x, 'stemnorm__mu_img')
        sq = node('Mul', [x, x], 'stemnorm__x2')
        ex2 = reduce_all(sq, 'stemnorm__ex2')
    if mean == 'image':
        mu = mu_img
    elif mean == 'static':
        mu = const('stemnorm__mu', np.full((1, 1, 1, 1), consts['mu']))
    else:
        mu = None
    if scale == 'image':
        if mean == 'none':
            var = ex2  # RMS
        else:
            var = node('Sub', [ex2, node('Mul', [mu_img, mu_img], 'stemnorm__mu2')], 'stemnorm__var')
        floor = const('stemnorm__eps2', np.full((1, 1, 1, 1), EPS ** 2))
        sigma = node('Sqrt', [node('Max', [var, floor], 'stemnorm__var_floor')], 'stemnorm__sigma')
    elif scale == 'static':
        sigma = const('stemnorm__sigma', np.full((1, 1, 1, 1), consts['sigma']))
    else:
        sigma = const('stemnorm__sigma', np.ones((1, 1, 1, 1)))

    # Explicit zero padding, then x~ = (Pad(x) - mu) / sigma, conv1_1 without padding.
    pads = list(_attr(conv1, 'pads', [0, 0, 0, 0]))
    half = len(pads) // 2
    pad_vec = const('stemnorm__pads', [0, 0] + pads[:half] + [0, 0] + pads[half:], dtype=np.int64)
    if opset >= 11:
        xp = node('Pad', [x, pad_vec], 'stemnorm__x_pad', mode='constant')
    else:
        xp = node('Pad', [x], 'stemnorm__x_pad', mode='constant', pads=[0, 0] + pads[:half] + [0, 0] + pads[half:])
    _set_attr(conv1, 'pads', [0] * len(pads))
    centered = node('Sub', [xp, mu], 'stemnorm__x_centered') if mu is not None else xp
    xn = node('Div', [centered, sigma], 'stemnorm__x_norm')
    del conv1.input[0]
    conv1.input.insert(0, xn)

    # Per-image biases c_k and the bias-correction placeholders d_k.
    placeholders = []
    for i, ((conv, raw, out), b, w) in enumerate(zip(convs, biases, weights), 1):
        bc = const(f'stemnorm__b{i}', b.reshape(1, -1, 1, 1))
        if i == 1 and mu is not None:
            s1 = const('stemnorm__s1', w.sum(axis=(1, 2, 3)).reshape(1, -1, 1, 1))
            bc = node('Add', [node('Mul', [mu, s1], 'stemnorm__mu_s1'), bc], 'stemnorm__b1_shift')
        ck = node('Div', [bc, sigma], f'stemnorm__c{i}')
        dk = const(f'stemnorm__d{i}', np.zeros((1, len(b), 1, 1)))
        placeholders.append(dk)
        ck = node('Sub', [ck, dk], f'stemnorm__c{i}_corrected')
        node('Add', [raw, ck], out)

    # Stem output back to the original scale.
    pooled = pool.output[0]
    normed = f'{pooled}__stemnorm'
    del pool.output[:]
    pool.output.append(normed)
    node('Mul', [normed, sigma], pooled)

    g.node.extend(new)
    topo_sort(g)
    return m, placeholders


def apply_bias_correction(model, placeholders, images, providers):
    """Fill d1..d3 with eps * E[input] of the three stem convolutions, measured on the normalized graph."""
    from onnx import numpy_helper
    convs = bias_correction.scope_convs(model, 'stem')
    means, _ = bias_correction.input_means(model, convs, images, providers)
    fixes = bias_correction.corrections(model, convs, means)
    inits = {t.name: t for t in model.graph.initializer}
    deltas = {}
    for (conv, _, delta, _), name in zip(fixes, placeholders):
        inits[name].CopyFrom(numpy_helper.from_array(np.asarray(delta, np.float32).reshape(1, -1, 1, 1), name))
        deltas[conv.name] = [float(d) for d in delta]
    return deltas


def static_constants(images, mean):
    """Calibration-set averages of the per-image mean and of the per-image std (RMS when mean is none)."""
    mus, sigmas = [], []
    for path in images:
        x, _, _ = pipeline.PREPROCESS['rtdetr'](path)
        x = np.asarray(x, np.float64)
        mus.append(x.mean())
        sigmas.append(np.sqrt((x ** 2).mean()) if mean == 'none' else x.std())
    return {'mu': float(np.mean(mus)), 'sigma': float(np.mean(sigmas)), 'images': len(images)}


def stem_output(model):
    return stem_chain(model)[1].output[0]


def _fp32_check_session(model, providers):
    import onnxruntime as ort

    options = ort.SessionOptions()
    # ORT 1.18 can return incorrect stem activations after reusing the
    # memory pattern across same-shaped images with different statistics.
    options.enable_mem_pattern = False
    return ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=providers)


def equivalence(base, variant, images, providers):
    """Max |difference| of the stem output (MaxPool) between the base and the rewritten graph, absolute and
    relative to the base's largest value (FP32, ONNX Runtime). The rest of the network is untouched."""
    from onnx import helper, TensorProto
    name_out = stem_output(base)
    models = []
    for m in (base, variant):
        m = copy.deepcopy(m)
        m.graph.output.append(helper.make_tensor_value_info(name_out, TensorProto.FLOAT, None))
        models.append(_fp32_check_session(m, providers))
    inits = {t.name for t in base.graph.initializer}
    name_in = next(i.name for i in base.graph.input if i.name not in inits)
    worst_abs, worst_rel = 0.0, 0.0
    for path in images:
        x, _, _ = pipeline.PREPROCESS['rtdetr'](path)
        ra, rb = (np.asarray(s.run([name_out], {name_in: x})[0], np.float64) for s in models)
        d = float(np.max(np.abs(ra - rb)))
        worst_abs = max(worst_abs, d)
        worst_rel = max(worst_rel, d / max(float(np.max(np.abs(ra))), 1e-12))
    return {'tensor': name_out, 'max_abs': worst_abs, 'max_rel': worst_rel}


def stage_errors(base, variant, images, providers):
    """#196 diagnosis: where a rewrite stops matching. For each stem convolution, its pre-activation (after BN) and
    its ReLU output in the base graph against the same tensor of the rewrite times sigma (the rewrite runs in the
    normalized domain; every one of these tensors is exactly sigma times smaller there)."""
    from onnx import helper, TensorProto
    chain, _ = stem_chain(base)
    names = []
    for i, (conv, bn, relu) in enumerate(chain, 1):
        names += [(f'conv1_{i}_pre', (bn or conv).output[0]), (f'conv1_{i}_relu', relu.output[0])]
    bm, vm = copy.deepcopy(base), copy.deepcopy(variant)
    vm.graph.node.append(helper.make_node('Identity', ['stemnorm__sigma'], ['stemnorm__sigma_diag'],
                                          name='stemnorm__sigma_diag'))
    for m, extra in ((bm, []), (vm, ['stemnorm__sigma_diag'])):
        for _, t in names:
            m.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
        for t in extra:
            m.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
    sb = _fp32_check_session(bm, providers)
    sv = _fp32_check_session(vm, providers)
    inits = {t.name for t in base.graph.initializer}
    name_in = next(i.name for i in base.graph.input if i.name not in inits)
    worst = {label: {'max_abs': 0.0, 'max_rel': 0.0} for label, _ in names}
    sigmas = []
    for path in images:
        x, _, _ = pipeline.PREPROCESS['rtdetr'](path)
        rb = sb.run([t for _, t in names], {name_in: x})
        rv = sv.run([t for _, t in names] + ['stemnorm__sigma_diag'], {name_in: x})
        sigma = float(np.asarray(rv[-1]).reshape(-1)[0])
        sigmas.append(sigma)
        for (label, _), b, v in zip(names, rb, rv[:-1]):
            b, v = np.asarray(b, np.float64), np.asarray(v, np.float64) * sigma
            d = float(np.max(np.abs(b - v)))
            worst[label]['max_abs'] = max(worst[label]['max_abs'], d)
            worst[label]['max_rel'] = max(worst[label]['max_rel'], d / max(float(np.max(np.abs(b))), 1e-12))
    return {'stages': worst, 'sigma_min': min(sigmas), 'sigma_max': max(sigmas), 'images': len(images),
            'providers': sv.get_providers()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--mean', choices=MODES, default='image')
    p.add_argument('--scale', choices=MODES, default='image')
    p.add_argument('--bias-correction', action='store_true')
    p.add_argument('--images', type=int, default=200, help='calibration images for static constants and E[.]')
    p.add_argument('--check-images', type=int, default=20, help='images for the FP32 equivalence check')
    p.add_argument('--tolerance', type=float, default=1e-4,
                   help='max |stem output difference| / max |stem output| allowed in the check')
    p.add_argument('--diagnose', action='store_true',
                   help='#196: also write <tag>_diagnosis.json, the per-stage match of the rewrite (stage_errors), '
                   'whether or not the equivalence check passes')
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
    consts = static_constants(images[:a.images], a.mean) if 'static' in (a.mean, a.scale) else None
    model, placeholders = rewrite(base, a.mean, a.scale, consts)
    onnx.checker.check_model(model)
    worst = equivalence(base, model, images[:a.check_images], providers)
    if a.diagnose:
        diag = {'equivalence': worst, **stage_errors(base, model, images[:a.check_images], providers),
                'mean': a.mean, 'scale': a.scale, 'environment': common.environment_record()}
        common.save_json(qdir / f'{tag_of(a.mean, a.scale, a.bias_correction)}_diagnosis.json', diag)
        print('STEM_NORMALIZE_DIAGNOSIS', json.dumps({k: round(v['max_rel'], 6) for k, v in diag['stages'].items()}),
              flush=True)
    if worst['max_rel'] > a.tolerance:
        raise SystemExit(f'the rewrite is not equivalent in FP32: {worst}; nothing written')
    deltas = apply_bias_correction(model, placeholders, images[:a.images], providers) if a.bias_correction else None
    tag = tag_of(a.mean, a.scale, a.bias_correction)
    path = qdir / f'{tag}.onnx'
    onnx.save(model, str(path))
    report = {'experiment': export['experiment'], 'dataset': common.DATASET, 'run': str(run), 'tag': tag,
              'mean': a.mean, 'scale': a.scale, 'bias_correction': a.bias_correction, 'static_constants': consts,
              'onnx': str(path), 'onnx_variant_sha256': common.sha256(path), 'base_onnx_sha256': export['onnx_sha256'],
              'equivalence': worst, 'equivalence_images': a.check_images, 'tolerance': a.tolerance,
              'bias_deltas': deltas, 'calibration_list': a.calib_list,
              'calibration_list_sha256': common.sha256(a.calib_list), 'mean_images': a.images,
              'fp32_verification': verification, 'environment': common.environment_record()}
    common.save_json(qdir / f'{tag}.json', report)
    print('STEM_NORMALIZE', json.dumps({'experiment': export['experiment'], 'tag': tag,
                                        'equivalence_max_rel': worst['max_rel']}), flush=True)


if __name__ == '__main__':
    main()
